"""
Critic Agent — review bản nháp của Board.

Hai tầng như Board: luật sinh "issue hint" trước, LLM review sau. Critic CHỈ
review; không được ra final_risk_level, không được viết recommendation cuối,
không được tự đề xuất can thiệp.

Bảng kiểm viết lại cho ngữ cảnh ADHD. Bốn kiểm tra mới so với MacDys, đều xuất
phát từ thứ đo được trên chính bộ dữ liệu này:
  - data_quality: có phiên mất tới 54% mẫu đồng tử, và 2 phiên mất hẳn trục y gaze
  - small_sample: phát hiện theo điều kiện chỉ dựa trên <=40 trial
  - evidence_consistency: SHAP không ổn định giữa các fold thì không được dùng làm lập luận
  - agreement: kênh gaze yếu (AUC 0,66) không được lấn át kênh mạnh
"""

from __future__ import annotations

import os
from typing import List, Optional

from .claim_check import STRONG_MIN_Z, VI, board_sentences, check_board_text
from .llm import LLMClient
from .schemas import BoardReport, CriticIssue, CriticReport, SpecialistReport
from .specialist import seq_reason

DIAGNOSTIC_WORDS = [
    "chẩn đoán", "bị adhd", "mắc adhd", "mắc bệnh", "kết luận trẻ bị",
    "diagnose", "diagnosis", "has adhd",
]

SYSTEM_PROMPT = """You are the Critic Agent in a decision-support system for ADHD screening. Your job is to REVIEW the Board Agent's draft.

ROLE BOUNDARIES — never cross them:
- You do NOT make the final decision. Do not output a final_risk_level.
- You do NOT write the recommendation for the clinician.
- You do NOT propose interventions yourself.
- Your job is to point out where the Board reasons wrongly, overstates, or omits something — and what the Board must fix.

REVIEW CRITERIA:
1. Diagnostic language: does the Board overstate into a diagnosis? This is a BLOCKING error.
2. Evidence consistency: does the Board's reasoning match the specialists' scores and evidence?
3. Weak evidence: does the Board rely on low shap_stability or small n_trials evidence without a caveat?
4. Data quality: does the Board trust a channel with low data_quality?
5. Disagreement: does the Board ignore conflict between channels?
6. Interventions: is each suggestion tied to SPECIFIC evidence of this case, or is it generic advice?
7. Uncertainty: does the Board state the sample-size limitation (50 children)?
8. Evidence wording: does each sentence about a feature match the DIRECTION (HIGHER / LOWER / NORMAL) and the size of z
   reported by the Specialist? Strong words ("marked", "strong", "substantial") are allowed only when |z| >= 1.5.
   A feature with |z| < 0.5 must not be described as abnormal. Such errors only need a WORDING fix.
9. Score attribution: if a channel's risk is a mean of a feature model and a pupil-sequence network, the Board must not
   claim the listed features explain the network's part (issue_type evidence_consistency, a WORDING fix). Saying which
   part of the turn the network relies on is allowed only for the parts listed ("relies on ..."); a reason for it (pupil
   level / curve shape) only if the Specialist line gives one, and only as what fits the model, not as a cause.

Return JSON. Write in English, concisely."""

USER_TEMPLATE = """## The Board's draft
{board}

## Original specialist reports (for cross-checking)
{specialists}

## Issues found by the rule-based checker
{hints}

## Your task
Return JSON:
  "verdict": "pass" or "revise"
  "issues": [{{"issue_type","severity","message","evidence","required_board_action"}}]
      issue_type is one of: calibration, agreement, confidence, evidence_consistency, safety, data_quality, small_sample, intervention
      severity is one of: minor, major, blocking
  "overall_comment": string

If any issue has severity "blocking" or "major", the verdict must be "revise"."""


def coverage_issues(board: BoardReport, reports: List[SpecialistReport]) -> List[CriticIssue]:
    """MASADHD_FULL_EVIDENCE=1: mọi bằng chứng mạnh (board.strong_evidence) phải có mặt trong converging hoặc
    conflicting. Thiếu -> major (buộc revise), nhưng KHÔNG phải lý do đổi nhãn: chỉ bổ sung cho đủ."""
    import re
    from .board import FULL_EVIDENCE, strong_evidence
    if not FULL_EVIDENCE:
        return []
    listed = " ".join([*board.converging_evidence, *board.conflicting_evidence])
    missing = [(f, z, d) for f, _, z, d in strong_evidence(reports)
               if not re.search(re.escape(f) + r"(?![a-z0-9_])", listed)]
    if not missing:
        return []
    return [CriticIssue(
        issue_type="evidence_consistency", severity="major",
        message=f"{len(missing)} strong-evidence feature(s) from the checklist are missing from converging/conflicting "
                f"evidence.",
        evidence=", ".join(f"{f} (z={z:+.2f}, points to {'HIGHER' if d > 0 else 'LOWER'} risk)" for f, z, d in missing[:8]),
        required_board_action="Add each missing feature as its own item: converging_evidence if it supports your risk "
                              "level, otherwise conflicting_evidence. This is NOT a reason to change the risk level.",
    )]


def reasoning_direction_issues(board: BoardReport, reports: List[SpecialistReport]) -> List[CriticIssue]:
    """Suy luận ↔ chiều ADHD (chỉ khi Specialist có gắn `points_to`, tức MASADHD_ADHD_DIRECTION=1).

    Chiều Board suy ra đọc theo MỆNH ĐỀ (agents/reasoning.py): câu nói rõ "points to lower risk" thì theo câu,
    không thì theo mục (converging = ủng hộ kết luận cuối, conflicting = ngược kết luận cuối). Hai trường
    hợp, tác động lên kết luận KHÁC nhau nên tách riêng:
      against  — Board dùng đặc trưng làm bằng chứng CHO kết luận, nhưng độ lệch của trẻ chỉ về phía ngược lại
                 -> major: kết luận mất một chỗ dựa, phải cân nhắc lại (được đổi nhãn nếu bằng chứng còn lại
                 thật sự nghiêng về phía kia)
      misfiled — Board coi là bằng chứng NGƯỢC kết luận, nhưng thật ra đặc trưng ỦNG HỘ kết luận
                 -> minor: chỉ chuyển mục / sửa câu; KHÔNG phải lý do đổi nhãn (bản trước gộp chung với
                 'against' và báo major, Board hiểu thành "kết luận sai" và lật nhãn 2 trẻ Ctrl)"""
    import re
    from .reasoning import clause_of, risk_dir
    points = {}
    for r in reports:
        for x in r.top_evidence:
            if x.points_to:
                points[x.feature] = x
        for x in r.localized_findings:
            if x.points_to:
                points.setdefault(x.metric, x)
    if not points:
        return []
    final = 1 if board.final_risk_level == "high_risk" else -1
    level = board.final_risk_level
    against, misfiled, unclear = [], [], []
    for side, sentences in (("converging", board.converging_evidence), ("conflicting", board.conflicting_evidence)):
        for sent in sentences:
            for f, x in points.items():
                if not re.search(re.escape(f) + r"(?![a-z0-9_])", sent):
                    continue
                said = risk_dir(side, clause_of(sent, f), level)
                truth = {"higher_risk": 1, "lower_risk": -1}.get(x.points_to)
                if truth is None:
                    unclear.append(f"{f} (listed as {side})")
                elif said is None or said == truth:
                    continue
                elif truth == final:
                    misfiled.append(f"{f}: its ADHD pattern (training AUC={x.adhd_auc:.2f}) points to "
                                    f"{'HIGHER' if truth > 0 else 'LOWER'} risk, i.e. it SUPPORTS {level}")
                else:
                    against.append(f"{f}: used as support for {level}, but its ADHD pattern (training "
                                   f"AUC={x.adhd_auc:.2f}) points to {'HIGHER' if truth > 0 else 'LOWER'} risk")
    issues = []
    if against:
        issues.append(CriticIssue(
            issue_type="evidence_consistency", severity="major",
            message=f"{len(against)} feature(s) are used as support for the {level} conclusion, but this child's "
                    f"deviation on them points the OTHER way according to the ADHD pattern in the training data.",
            evidence=" | ".join(against[:4]),
            required_board_action="Move these features to conflicting_evidence and re-weigh. Change the risk level "
                                  "ONLY if the remaining evidence clearly favours the other side, and name that "
                                  "evidence in the rationale.",
        ))
    if misfiled:
        issues.append(CriticIssue(
            issue_type="evidence_consistency", severity="minor",
            message=f"{len(misfiled)} feature(s) are described as pointing against the {level} conclusion, but they "
                    f"actually SUPPORT it according to the ADHD pattern in the training data.",
            evidence=" | ".join(misfiled[:4]),
            required_board_action=f"Move these features to converging_evidence or reword them as supporting {level}. "
                                  "This is NOT a reason to change the risk level.",
        ))
    if unclear:
        issues.append(CriticIssue(
            issue_type="evidence_consistency", severity="minor",
            message=f"{len(unclear)} feature(s) with no reliable ADHD direction are used as risk evidence.",
            evidence=", ".join(unclear[:5]),
            required_board_action="Do not build the risk argument on these features; mention them only as "
                                  "uninformative.",
        ))
    return issues


def rule_based_checks(board: BoardReport, reports: List[SpecialistReport],
                      decision_signal: Optional[dict] = None) -> List[CriticIssue]:
    """Sinh gợi ý vấn đề trước khi gọi LLM. Đây là phần không phụ thuộc model."""
    issues: List[CriticIssue] = []
    text = " ".join([
        board.integrated_rationale, board.recommendation, board.uncertainty_note,
        *board.converging_evidence,
        *(s.suggested_action + " " + s.reason for s in board.intervention_suggestions),
    ]).lower()

    for word in DIAGNOSTIC_WORDS:
        if word in text:
            issues.append(CriticIssue(
                issue_type="safety", severity="blocking",
                message=f"The report uses diagnostic language: '{word}'.",
                evidence=f"Found '{word}' in the Board's text.",
                required_board_action="Rewrite as screening support; do not assert a diagnosis.",
            ))
            break

    if board.overall_confidence < 0.35:
        issues.append(CriticIssue(
            issue_type="confidence", severity="major",
            message=f"Overall confidence is low ({board.overall_confidence:.2f}).",
            evidence="The Board still gives a definite risk level.",
            required_board_action="State that the conclusion is tentative and more data is needed.",
        ))

    labels = {r.predicted_label for r in reports}
    if len(labels) > 1 and not board.conflicting_evidence:
        names = ", ".join(f"{r.agent_name}={r.predicted_label}" for r in reports)
        issues.append(CriticIssue(
            issue_type="agreement", severity="major",
            message="The three channels disagree but the Board lists no conflict.",
            evidence=names,
            required_board_action="Add conflicting_evidence and explain how the disagreement is handled.",
        ))

    weak = [r.agent_name for r in reports if r.data_quality < 0.5]
    if weak:
        issues.append(CriticIssue(
            issue_type="data_quality", severity="major" if len(weak) > 1 else "minor",
            message=f"Channels with low data quality: {', '.join(weak)}.",
            evidence="; ".join(f"{r.agent_name} data_quality={r.data_quality:.2f}" for r in reports),
            required_board_action="Down-weight these channels in the reasoning and say so in uncertainty_note.",
        ))

    unstable = [e.feature for r in reports for e in r.top_evidence if e.shap_stability < 0.5]
    if unstable:
        issues.append(CriticIssue(
            issue_type="evidence_consistency", severity="minor",
            message="Some SHAP evidence is unstable across folds.",
            evidence=", ".join(unstable[:5]),
            required_board_action="Use these features only with a caveat; do not build the main argument on them.",
        ))

    thin = [f for r in reports for f in r.localized_findings if f.n_trials < 30]
    if thin:
        issues.append(CriticIssue(
            issue_type="small_sample", severity="minor",
            message=f"{len(thin)} localized findings are based on fewer than 30 trials.",
            evidence="; ".join(f"{f.metric} n={f.n_trials}" for f in thin[:4]),
            required_board_action="State the low reliability of these condition-specific findings.",
        ))

    if board.final_risk_level == "high_risk" and not board.intervention_suggestions:
        issues.append(CriticIssue(
            issue_type="intervention", severity="major",
            message="High-risk conclusion without any next-step suggestion.",
            evidence="intervention_suggestions is empty.",
            required_board_action="Add an in-depth assessment suggestion tied to this case's evidence.",
        ))

    # câu của Board so với chiều / độ lớn z mà Specialist đã đưa (agents/claim_check.py)
    found = check_board_text(board_sentences(board), reports)
    what = {"direction": "contradict the direction reported by the Specialist",
            "normal": "describe as abnormal a feature the Specialist reports within the normal range",
            "strength": f"use strong wording although |z| < {STRONG_MIN_Z:g}",
            "language": "are not written in English",
            "reference": "name the wrong reference group (z is always versus the CONTROL group)"}
    for kind in ("direction", "normal", "strength", "language", "reference"):
        hits = [h for h in found if h["kind"] == kind]
        if not hits:
            continue
        issues.append(CriticIssue(
            issue_type="evidence_consistency", severity="major",
            message=f"{len(hits)} sentence(s) {what[kind]}.",
            evidence=" | ".join((f"{h['feature']}: Specialist reports {VI.get(h['deviation'], h['deviation'])}, "
                                 f"z={h['z']:+.2f} — " if h["feature"] else "") + f"«{h['sentence'][:120]}»"
                                for h in hits[:4]),
            required_board_action="Fix the WORDING only, to match the Specialist's direction and |z| (this is not a "
                                  "reason to change the conclusion): |z|<0.5 = within normal; 0.5-1 = slightly; 1-1.5 = "
                                  "higher/lower; only |z|>=1.5 may be called 'marked'. Do not group features of different "
                                  "direction. Write in English; z is always versus the control group.",
        ))

    issues.extend(reasoning_direction_issues(board, reports))
    from .decision_check import ARCH4, counting_issue
    if ARCH4:
        issues.extend(counting_issue(board))
    if decision_signal is not None:   # MASADHD_CRITIC_DECISION=1: kiểm quyết định bằng tín hiệu độc lập (decision_check)
        from .board import rule_based_baseline
        from .decision_check import decision_issues
        issues.extend(decision_issues(board, reports, rule_based_baseline(reports)["final_risk_level"],
                                      decision_signal.get("neighbours"), decision_signal.get("stability", {})))

    if ("50" not in board.uncertainty_note and "cỡ mẫu" not in board.uncertainty_note.lower()
            and "sample size" not in board.uncertainty_note.lower()):
        issues.append(CriticIssue(
            issue_type="calibration", severity="minor",
            message="The training sample-size limitation is not mentioned.",
            evidence="The model is trained on 50 children; confidence intervals are very wide.",
            required_board_action="Add the sample-size limitation to uncertainty_note.",
        ))
    return issues


def _format_board(board: BoardReport) -> str:
    return (
        f"final_risk_level: {board.final_risk_level}\n"
        f"overall_confidence: {board.overall_confidence}\n"
        f"agreement_level: {board.agreement_level}\n"
        f"integrated_rationale: {board.integrated_rationale}\n"
        f"converging_evidence: {board.converging_evidence}\n"
        f"conflicting_evidence: {board.conflicting_evidence}\n"
        f"intervention_suggestions: "
        f"{[s.model_dump() for s in board.intervention_suggestions]}\n"
        f"uncertainty_note: {board.uncertainty_note}\n"
        f"recommendation: {board.recommendation}"
    )


def _format_specialists(reports: List[SpecialistReport]) -> str:
    """Critic cần thấy CHIỀU và z của từng đặc trưng — bản cũ chỉ đưa tên, nên Critic không thể
    phát hiện Board nói ngược chiều hay phóng đại."""
    dev = {"higher": "higher than controls", "lower": "lower than controls", "within_normal": "within normal", "unknown": "?"}
    lines = []
    for r in reports:
        pt = {"higher_risk": ", ADHD-like → higher risk", "lower_risk": ", not ADHD-like → lower risk",
              "unclear": ", no ADHD direction"}
        ev = [f"{e.feature} ({dev[e.data_deviation]}, z={e.contrast:+.2f}{pt.get(e.points_to, '')})"
              if e.contrast is not None else e.feature for e in r.top_evidence]
        loc = [f"{f.metric} ({dev[f.data_deviation]}, z={f.contrast:+.2f}{pt.get(f.points_to, '')})"
               for f in r.localized_findings]
        comp = (f" [= mean of feature model {r.feature_model_score:.2f} (explained by top) and pupil-sequence "
                f"network {r.seq_net_score:.2f} (no feature evidence"
                + ("; relies on " + ", ".join(f"{p.phase} {100 * p.share:.0f}% ({seq_reason(p)})" for p in r.seq_net_phases)
                   if r.seq_net_phases else "") + ")]" if r.seq_net_score is not None else "")
        lines.append(f"{r.agent_name}: risk={r.risk_score:.2f}{comp} conf={r.confidence:.2f} "
                     f"quality={r.data_quality:.2f} label={r.predicted_label} | "
                     f"top={ev} | localized={loc}")
    return "\n".join(lines)


def run_critic(board: BoardReport, reports: List[SpecialistReport],
               llm: Optional[LLMClient] = None, decision_signal: Optional[dict] = None) -> CriticReport:
    hints = rule_based_checks(board, reports, decision_signal)

    if llm is None or not llm.available:
        blocking = any(i.severity in ("blocking", "major") for i in hints)
        return CriticReport(
            verdict="revise" if blocking else "pass",
            issues=hints,
            overall_comment="Rule-only review (LLM unavailable).",
        )

    hint_text = "\n".join(
        f"- [{i.severity}/{i.issue_type}] {i.message} | evidence: {i.evidence}" for i in hints
    ) or "The rule-based checker found no issues."

    parsed = llm.complete_json(SYSTEM_PROMPT, USER_TEMPLATE.format(
        board=_format_board(board),
        specialists=_format_specialists(reports),
        hints=hint_text,
    ))
    if parsed is None:
        blocking = any(i.severity in ("blocking", "major") for i in hints)
        return CriticReport(verdict="revise" if blocking else "pass", issues=hints,
                            overall_comment="LLM did not respond; using rule-based checks.")

    issues: List[CriticIssue] = []
    valid_types = {"calibration", "agreement", "confidence", "evidence_consistency",
                   "safety", "data_quality", "small_sample", "intervention"}
    for item in parsed.get("issues", [])[:8]:
        itype = str(item.get("issue_type", "")).lower()
        sev = str(item.get("severity", "minor")).lower()
        if itype not in valid_types:
            itype = "evidence_consistency"
        if sev not in ("minor", "major", "blocking"):
            sev = "minor"
        issues.append(CriticIssue(
            issue_type=itype, severity=sev,
            message=str(item.get("message", ""))[:500],
            evidence=str(item.get("evidence", ""))[:500],
            required_board_action=str(item.get("required_board_action", ""))[:500],
        ))

    # gộp cả vấn đề do luật phát hiện mà LLM bỏ sót
    seen = {(i.issue_type, i.message[:50]) for i in issues}
    for i in hints:
        if (i.issue_type, i.message[:50]) not in seen:
            issues.append(i)

    verdict = str(parsed.get("verdict", "pass")).lower()
    if any(i.severity in ("blocking", "major") for i in issues):
        verdict = "revise"  # luật thắng LLM ở đây

    return CriticReport(
        verdict="revise" if verdict == "revise" else "pass",
        issues=issues,
        overall_comment=str(parsed.get("overall_comment", ""))[:1000],
    )


def feedback_text(critic: CriticReport) -> str:
    return "\n".join(
        f"- [{i.severity}] {i.message} -> {i.required_board_action}" for i in critic.issues
    )
