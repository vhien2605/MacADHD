"""
Assessment Board Agent — hợp nhất ba kênh bằng chứng.

Kiến trúc hai tầng giữ từ MacDys: LUẬT TRƯỚC, LLM SAU. Board tính mức nguy cơ,
độ đồng thuận và độ tin cậy bằng luật; LLM chỉ được diễn giải, không được tự
bịa điểm số. Đây là ràng buộc quan trọng nhất của thiết kế.

Tầng hợp nhất gồm đúng hai bước, cả hai đều lấy từ tài liệu và KHÔNG có hằng
số nào đặt tay:

1. CHUẨN HOÁ ĐIỂM trước khi gộp. Ba kênh có thang xác suất khác hẳn nhau
   (Oculomotor hiếm khi vượt 0,6 trong khi Behavioral trải gần hết [0,1]), nên
   cộng thẳng ba xác suất là cộng ba thước đo khác đơn vị. Mỗi specialist quy
   điểm của mình thành PHÂN VỊ trong nhóm tham chiếu — phân bố điểm out-of-fold
   của tập huấn luyện, lưu kèm model.

   Căn cứ, tách theo đúng thứ mỗi nguồn chống lưng:

   a) PHÉP BIẾN ĐỔI. Quy về phân vị chính là biến đổi qua hàm phân phối tích
      luỹ thực nghiệm (empirical CDF) của nhóm tham chiếu. Đây là probability
      integral transform: nếu F là CDF của biến X thì F(X) phân phối đều trên
      [0,1]. Dùng CDF thực nghiệm cho phiên bản mẫu hữu hạn. Nhờ đó ba kênh
      được đưa về CÙNG một thang không đơn vị trước khi cộng.

   b) TIỀN LỆ TRONG SCORE FUSION. Chuẩn hoá theo hạng/phân vị đã được dùng
      trong hợp nhất điểm sinh trắc: Moutafis & Kakadiaris (2014), IEEE
      Transactions on Cybernetics, "Can we do better in unimodal biometric
      systems? A rank-based score normalization framework". Lược đồ cụ thể của
      họ khác (phân hoạch tập điểm thành nhóm con theo hạng), nên đây là tiền
      lệ về HƯỚNG tiếp cận, không phải cùng công thức.

   c) CHUẨN HOÁ RỒI MỚI SUM RULE. Jain, Nandakumar & Ross (2005), Pattern
      Recognition 38(12):2270-2285. Kết luận của bài: chuẩn hoá (min-max,
      z-score, tanh) rồi hợp nhất bằng "a simple sum of scores" cho kết quả
      nhận dạng tốt nhất trong các cách họ thử.

   SỬA MỘT TRÍCH DẪN SAI. Bản trước ghi Jain et al. (2005) là nguồn cho chính
   phép chuẩn hoá phân vị. Kiểm lại toàn văn: bài chỉ khảo sát min-max, decimal
   scaling, z-score, median-MAD, double sigmoid, tanh-estimators, biweight
   estimators — KHÔNG có rank/quantile/percentile. Chữ "rank" trong bài chỉ
   xuất hiện ở phần hợp nhất mức HẠNG (Highest Rank, Borda count), là một mức
   hợp nhất khác hẳn. Bài vẫn được dẫn, nhưng chỉ cho ý (c).

2. SUM RULE: trung bình cộng đều tay các điểm đã chuẩn hoá. Kittler, Hatef,
   Duin & Matas (1998), IEEE TPAMI 20(3):226-239, "On Combining Classifiers"
   chứng minh sum rule là luật ÍT NHẠY NHẤT với sai số ước lượng posterior, và
   trong thực nghiệm của họ nó vượt product/max/min/median. Đây cũng đúng là
   luật MacDys dùng, nên so sánh với MacDys cô lập được phần thay đổi đặc trưng.

Bản trước dùng công thức tự đặt
    w_i = prior_kênh x (0,5 + 0,5*confidence_i) x data_quality_i
với ba hằng số không có nguồn (prior 1,00/0,85/0,55; hệ số nền 0,5; sàn 0,1),
trong đó prior lại ước lượng từ AUC đo trên CHÍNH tập đánh giá — lập luận vòng
tròn. Đo lại trên 30 seed giữ riêng, công thức trong tài liệu thắng nó:
accuracy 0,785 -> 0,819 (23/30 seed, p < 0,001), AUC 0,853 -> 0,867.

Đã thử 30 tổ hợp (5 cách chuẩn hoá x 6 luật gộp). rank+max cho AUC cao hơn
(0,887) nhưng accuracy thấp hơn không đáng kể và dao động gấp rưỡi (±0,035 so
với ±0,020), nên chọn sum rule.

confidence và data_quality KHÔNG còn tham gia tính điểm — chúng chỉ dùng để báo
mức tin cậy của kết luận và để Board diễn giải.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np

from .llm import LLMClient
from .schemas import BoardReport, InterventionSuggestion, SpecialistReport
from .specialist import SEQ_PHASE_TEXT, seq_direction, seq_reason

# Sức mạnh đo được của từng kênh (AUC khi chạy riêng, 30 seed giữ riêng).
# CHỈ để tra cứu khi diễn giải — không tham gia tính điểm.
CHANNEL_AUC: Dict[str, float] = {
    "Behavioral": 0.80,
    "Pupillometry": 0.80,
    "Oculomotor": 0.75,
}

SYSTEM_PROMPT = """You are the Assessment Board Agent in a decision-support system for ADHD screening from pupillometry and eye-tracking data.

ROLE BOUNDARIES — never cross them:
- This system does NOT diagnose. It provides supporting evidence for a clinician to review.
- Never write "the child has ADHD", "diagnosis", "diagnosed". Use "risk level", "the evidence suggests", "needs further clinical assessment".
- You must NOT change final_risk_level, overall_confidence or agreement_level computed by the rules. Use exactly the values provided.
- You are the ONLY agent allowed to suggest interventions. Each suggestion must be tied to specific evidence of this case, not generic advice.

HOW TO REASON:
- Three independent evidence channels: Pupillometry (pupil response), Oculomotor (eye-movement control), Behavioral (executive function).
- State clearly where the three channels CONVERGE and where they CONFLICT. Conflict is information, not an error.
- Evidence with low shap_stability (<0.5) is unstable across folds — if you mention it, add a caveat.
- Findings with n_trials < 30 have low reliability; say so.
- Down-weight channels with low data_quality.
- A channel with "score components" mixes a feature model and a pupil-sequence network. The evidence lines explain ONLY the
  feature model. Attribute the network's part to "the pupil-sequence model" and never claim the listed features explain it.
  When the two components disagree (one >= 0.5, the other < 0.5), say so.
  If a line says which part of the turn the network relies on, you may say so in plain words (e.g. "the pupil-pattern
  model relies mostly on how the pupil changes while the child memorises the dots") — this is about the MODEL, not a
  diagnosis or a cause. Do not give it numbers other than the share shown, and never present it as caused by a feature.
  If the line gives a reason ("the average pupil level here points the same way" or "the curve shape fits: ..."), you may
  repeat it as what FITS the model's reliance, never as the cause of ADHD; if it says neither shows why, say the reason
  is unclear. "More/less than in control children" is the direction — do not turn it into "raises/lowers risk" alone.
- The training sample is only 50 children. Always state this limitation in uncertainty_note.

EVIDENCE WORDING RULES (mandatory — the goal is NO overstatement):
- The DIRECTION of a feature comes only from the field "vs controls" (HIGHER / LOWER / WITHIN THE NORMAL RANGE).
  "pushes / pulls the risk score" is the feature's effect on the model (SHAP), NOT whether the value is high or low.
- Choose words by |z| (z is given on every evidence line):
    |z| < 0.5        -> "within the normal range" — must NOT be called abnormal or used as risk evidence
    0.5 <= |z| < 1   -> "slightly higher / slightly lower than controls"
    1 <= |z| < 1.5   -> "higher / lower than controls"
    |z| >= 1.5       -> "clearly higher / clearly lower" — ONLY at this level may you use "marked", "strong", "substantial"
  z = ±1.94 is the ceiling: the child is beyond ALL reference control children — say exactly that, never "extreme".
- Group features in one statement ONLY if they share the same direction. Never write "A, B and C are all high" when one is low or normal.
- When you mention a feature, give its z.
- Do not introduce physiological mechanisms (LC-NE, dopamine, ...) that the Specialist reports do not state.
- z and "higher than k/n control children" always refer to the CONTROL group. Never call it the "clinical group", "patient group" or "ADHD group".
- Write EVERYTHING in English. Keep feature names and terms such as z and SHAP as they are. No other language.

Return JSON following the requested schema. Be concise and do not repeat yourself."""

USER_TEMPLATE = """## Rule-based estimate (MUST NOT be changed)
final_risk_level: {risk_level}
overall_confidence: {confidence}
agreement_level: {agreement}
weighted fused risk score: {weighted_risk}

## Reports of the three specialists
{specialists}

## Neuropsychological context (ONLY for interpretation, NOT predictive evidence)
{wisc}

## Your task
Return JSON with the keys:
  "integrated_rationale": string — why the three channels lead to this conclusion (3-5 sentences)
  "converging_evidence": [string] — points where the channels agree
  "conflicting_evidence": [string] — points of conflict, or [] if none
  "intervention_suggestions": [{{"focus_area","reason","suggested_action","priority"}}] — 2-3 items, each tied to specific evidence of this case
  "uncertainty_note": string — limitations of this conclusion
  "recommendation": string — next step for the clinician"""



# Luật gộp đang dùng. Đổi được để đo, nhưng mọi lựa chọn phải nằm trong
# Kittler et al. (1998) — không tự chế luật mới.
FUSION_RULE = os.environ.get("MASADHD_FUSION", "sum")



# Thang điểm đưa cho Board xem: "raw" (xác suất thô, hành vi cũ) hoặc
# "percentile" (thêm phân vị — đúng thang sum rule dùng). Xem _compact_specialists.
EVIDENCE_SCALE = os.environ.get("MASADHD_BOARD_EVIDENCE", "raw")

# Đưa ĐỦ bằng chứng mạnh vào phần GIẢI THÍCH (cần MASADHD_ADHD_DIRECTION=1). Không bật: Board chỉ chọn một phần
# (~42% bằng chứng mạnh bị bỏ, scripts/evidence_selection.py), người đọc không biết agent đã xét thông tin đó chưa.
# Danh sách kiểm KHÔNG đưa vào lúc Board quyết định: thử đưa vào prompt quyết định thì Board đếm số mục ↑ / ↓ thay
# cho cân nhắc (trùng 92% với phép đếm, accuracy 0,82 -> 0,76). Nên tách: Board quyết định như cũ, rồi bước
# workflow.complete_evidence_node KHOÁ nhãn và yêu cầu viết lại phần giải thích nêu đủ mọi đặc trưng mạnh.
FULL_EVIDENCE = os.environ.get("MASADHD_FULL_EVIDENCE", "0") == "1"
STRONG_Z = 1.0
MAX_EVIDENCE_ITEMS = 20 if FULL_EVIDENCE else 6


def strong_evidence(reports: List[SpecialistReport]) -> List[tuple]:
    """(đặc trưng, kênh, z, +1 nguy cơ cao / −1 nguy cơ thấp) — bằng chứng mạnh, mỗi đặc trưng một lần."""
    out, seen = [], set()
    for r in reports:
        for x in [*r.top_evidence, *r.localized_findings]:
            f = getattr(x, "feature", None) or getattr(x, "metric", None)
            d = {"higher_risk": 1, "lower_risk": -1}.get(getattr(x, "points_to", None))
            if f in seen or d is None or x.contrast is None or abs(x.contrast) < STRONG_Z:
                continue
            seen.add(f)
            out.append((f, r.agent_name, float(x.contrast), d))
    return out


def missing_in_rationale(board: BoardReport, reports: List[SpecialistReport]) -> List[tuple]:
    """Bằng chứng mạnh chưa được NÊU TÊN trong phần lý giải bằng văn bản (integrated_rationale)."""
    import re
    return [x for x in strong_evidence(reports)
            if not re.search(re.escape(x[0]) + r"(?![a-z0-9_])", board.integrated_rationale)]


def completion_prompt(board: BoardReport, reports: List[SpecialistReport], missing: List[tuple]) -> str:
    """Bước viết bổ sung SAU khi đã quyết định: nhãn bị khoá, chỉ viết lại phần giải thích cho đủ."""
    return ("## Completeness step — your decision is LOCKED\n"
            f"Your final_risk_level ({board.final_risk_level}), overall_confidence ({board.overall_confidence:.2f}) and "
            f"agreement_level ({board.agreement_level}) are FIXED and will not change. Keep them as they are.\n"
            "Your integrated_rationale must NAME, with its z, EVERY feature in the strong-evidence checklist below. "
            "Group them by direction (ADHD-like features pointing to higher risk vs not-ADHD-like features pointing "
            "to lower risk) and explain how the two groups are weighed against each other for your conclusion. You "
            "may use up to 8 sentences. Keep converging_evidence / conflicting_evidence consistent with it.\n"
            f"Currently missing from integrated_rationale: {', '.join(f for f, *_ in missing)}"
            + _strong_checklist(reports, force=True))


def _strong_checklist(reports: List[SpecialistReport], force: bool = False) -> str:
    items = strong_evidence(reports)
    if not (FULL_EVIDENCE or force) or not items:
        return ""
    fmt = lambda d: ", ".join(f"{f} (z={z:+.2f}, {ch})" for f, ch, z, dd in items if dd == d) or "none"  # noqa: E731
    return ("\n\n## Strong-evidence checklist (computed from the data: reliable ADHD pattern and |z| >= 1)\n"
            f"Points to HIGHER risk (ADHD-like): {fmt(1)}\n"
            f"Points to LOWER risk (not ADHD-like): {fmt(-1)}\n"
            "These are facts from the data, NOT votes: the number of features on each side is not evidence by "
            "itself (by chance even control children show a few ADHD-like deviations among ~16 features).")


def _weighted_risk(reports: List[SpecialistReport]) -> tuple[float, Dict[str, float]]:
    """Luật gộp Kittler 1998 trên điểm đã chuẩn hoá theo nhóm tham chiếu.

    Không có trọng số nào: mọi kênh góp đúng 1/3. Đây là kết quả của việc đo 30
    tổ hợp chuẩn hoá x luật gộp trên 30 seed giữ riêng — mọi cách cân trọng số
    thử qua đều không vượt được trung bình cộng đều tay.
    """
    risks = [r.cohort_percentile for r in reports]
    if not risks:
        return 0.0, {}
    if FUSION_RULE == "max":
        k = int(np.argmax(risks))
        detail = {r.agent_name: (1.0 if i == k else 0.0) for i, r in enumerate(reports)}
        return float(np.max(risks)), detail
    if FUSION_RULE == "median":
        return float(np.median(risks)), {r.agent_name: round(1/len(risks), 3) for r in reports}
    share = round(1.0 / len(risks), 3)
    detail = {r.agent_name: share for r in reports}
    return float(np.mean(risks)), detail


def _agreement(reports: List[SpecialistReport]) -> str:
    labels = {r.predicted_label for r in reports}
    if len(labels) == 1:
        return "high"
    spread = max(r.risk_score for r in reports) - min(r.risk_score for r in reports)
    return "low" if spread > 0.4 else "medium"


# PIPELINE 1b (12/11/2026): MỘT ngưỡng duy nhất cho nhãn — Youden's J ước lượng trên trẻ train (fit_threshold).
# Trước đây Board chốt nhãn ở 0,5 còn evaluate_system dùng Youden riêng -> nhãn báo cáo bác sĩ có thể khác nhãn đánh giá.
# Gọi set_decision_threshold(fit_threshold(...)) sau khi fit agent của mỗi tập train; mặc định 0,5 nếu chưa đặt.
DECISION_THRESHOLD = 0.5


def set_decision_threshold(t: float) -> None:
    global DECISION_THRESHOLD
    DECISION_THRESHOLD = float(t)


def fit_threshold(df_tr, y_tr, agents: dict, norms) -> float:
    """Youden's J (max sensitivity + specificity − 1) trên điểm sum rule của chính các trẻ train."""
    from sklearn.metrics import roc_curve
    from .specialist import run_specialist
    risks = []
    for pos in df_tr.index:
        row = df_tr.loc[pos]
        reports = [run_specialist(agents[n], row, norms) for n in ("Pupillometry", "Oculomotor", "Behavioral")]
        risks.append(_weighted_risk(reports)[0])
    fpr, tpr, thr = roc_curve(np.asarray(y_tr), np.asarray(risks))
    return float(thr[int(np.argmax(tpr - fpr))])


def rule_based_baseline(reports: List[SpecialistReport]) -> dict:
    """Mọi con số của Board đều sinh ở đây. LLM không được đụng vào."""
    weighted, weights = _weighted_risk(reports)
    agreement = _agreement(reports)
    spread = max(r.risk_score for r in reports) - min(r.risk_score for r in reports)
    mean_quality = float(np.mean([r.data_quality for r in reports]))

    confidence = abs(weighted - 0.5) * 2
    confidence *= {"high": 1.0, "medium": 0.8, "low": 0.55}[agreement]
    confidence *= 0.5 + 0.5 * mean_quality  # dữ liệu kém thì không được tự tin

    return {
        "final_risk_level": "high_risk" if weighted >= DECISION_THRESHOLD else "low_risk",
        "decision_threshold": round(DECISION_THRESHOLD, 4),
        "overall_confidence": round(float(np.clip(confidence, 0.0, 1.0)), 4),
        "agreement_level": agreement,
        "weighted_risk": round(weighted, 4),
        "risk_spread": round(spread, 4),
        "channel_weights": weights,
        "mean_data_quality": round(mean_quality, 3),
    }


# Hai trục tách bạch khi đưa cho LLM: GIÁ TRỊ của trẻ so với nhóm chứng, và TÁC ĐỘNG của đặc trưng
# lên điểm nguy cơ (SHAP). Bản cũ in "(higher, shap=...)" — "higher" là dấu SHAP nhưng Board đọc
# thành "giá trị cao"; "mức high" là độ lớn |z| nhưng Board cũng đọc thành "giá trị cao".
DEVIATION_VI = {"higher": "HIGHER than controls", "lower": "LOWER than controls",
                "within_normal": "WITHIN THE NORMAL RANGE of controls", "unknown": "no control comparison"}
SHAP_VI = {"risk_up": "pushes the risk score UP", "risk_down": "pulls the risk score DOWN"}
MAGNITUDE_VI = {"low": "small", "medium": "moderate", "high": "large"}


ADHD_PATTERN_NOTE = (
    "Note on 'ADHD pattern': computed from the training children only. It says whether children with ADHD "
    "tend to be HIGHER or LOWER than controls on that feature (AUC of ADHD vs controls; 0.5 = no difference), "
    "and therefore whether THIS child's deviation from controls looks ADHD-like (points to higher risk) or "
    "not (points to lower risk). 'no reliable ADHD direction' = the training data do not show a consistent "
    "difference.")


def _adhd_pattern_text(x) -> str:
    """Nhãn chiều ADHD (specialist.adhd_pattern) viết thành DỮ KIỆN, không phải chỉ thị. Rỗng khi tắt."""
    if getattr(x, "points_to", None) is None:
        return ""
    if x.adhd_direction == "unclear":
        return f" · ADHD pattern: no reliable ADHD direction in training data (AUC={x.adhd_auc:.2f})"
    head = f" · ADHD pattern: in training data ADHD tend {x.adhd_direction.upper()} than controls (AUC={x.adhd_auc:.2f})"
    tail = {"higher_risk": " → this child's deviation is ADHD-like (points to HIGHER risk)",
            "lower_risk": " → this child's deviation is NOT ADHD-like (points to LOWER risk)",
            "unclear": " → this child is within the normal range, so it points to neither side"}[x.points_to]
    return head + tail


def _compact_specialists(reports: List[SpecialistReport]) -> str:
    """Nén ba báo cáo thành gói bằng chứng gọn — giảm nhiễu, ép LLM dùng đủ ba kênh."""
    blocks = []
    for r in reports:
        lines = [f"### {r.agent_name}"]
        if EVIDENCE_SCALE == "percentile":
            # Board phải nhìn ĐÚNG thang mà sum rule dùng để tính điểm.
            # Bản trước chỉ đưa `risk_score` — xác suất THÔ — trong khi tầng gộp
            # tính trên `cohort_percentile`. Cùng một trẻ có thể đọc là
            # "0,82 / 0,58 / 0,62" (ba số gần nhau, có vẻ đồng thuận vừa phải)
            # trong khi thực tế là "phân vị 97,5 / 57,5 / 57,5" — kênh đầu gần
            # như cao nhất nhóm tham chiếu. Board không có cách nào biết điều đó.
            # README đã đo: gộp trên xác suất thô cho AUC 0,850, trên phân vị
            # cho 0,870 — tức Board đang được yêu cầu tích hợp bằng chứng trên
            # đúng cái thang đã biết là kém hơn.
            lines.append(
                f"percentile in reference group={r.cohort_percentile:.3f} "
                f"(raw probability={r.risk_score:.2f}) conf={r.confidence:.2f} "
                f"data_quality={r.data_quality:.2f} -> {r.predicted_label}")
        else:
            lines.append(
                f"risk={r.risk_score:.2f} conf={r.confidence:.2f} "
                f"data_quality={r.data_quality:.2f} -> {r.predicted_label}")
        if r.seq_net_score is not None:
            lines.append(
                f"score components: feature model={r.feature_model_score:.2f} (explained by the evidence lines below) + "
                f"pupil-sequence network={r.seq_net_score:.2f} (raw pupil traces, NO feature-level evidence); "
                f"risk = their mean")
            if r.seq_net_phases:
                lines.append("pupil-sequence network relies most on the pupil response " + "; ".join(
                    f"{SEQ_PHASE_TEXT[p.phase]} ({100 * p.share:.0f}% of its contribution, {seq_direction(p)}; "
                    f"{seq_reason(p)})" for p in r.seq_net_phases))
            elif r.seq_net_explained is False:
                lines.append("pupil-sequence network: which part of the turn it relies on is NOT stable for this child")
        for e in r.top_evidence:
            flag = " [UNSTABLE]" if e.shap_stability < 0.5 else ""
            z = f"z={e.contrast:+.2f}; " if e.contrast is not None else ""
            lines.append(
                f"- {e.feature} = {e.value} · vs controls: {DEVIATION_VI[e.data_deviation]} "
                f"({z}{e.ctrl_rank or 'no reference group'}) · SHAP {e.shap_value:+.3f} → "
                f"{SHAP_VI[e.shap_direction]} (stability={e.shap_stability:.2f}){flag} — {e.note}"
                f"{_adhd_pattern_text(e)}"
            )
        for f in r.localized_findings:
            warn = " [FEW TRIALS]" if f.n_trials < 30 else ""
            lines.append(
                f"- localized: {f.condition}/{f.phase} {f.metric} z={f.contrast:+.2f} · "
                f"{DEVIATION_VI[f.data_deviation]} ({f.ctrl_rank or ''}; n={f.n_trials}, "
                f"deviation {MAGNITUDE_VI[f.severity]}){warn} — {f.note}{_adhd_pattern_text(f)}"
            )
        blocks.append("\n".join(lines))
    has_pattern = any(getattr(x, "points_to", None) is not None
                      for r in reports for x in [*r.top_evidence, *r.localized_findings])
    return (ADHD_PATTERN_NOTE + "\n\n" if has_pattern else "") + "\n\n".join(blocks)


def _fallback_report(baseline: dict, reports: List[SpecialistReport]) -> BoardReport:
    """Báo cáo thuần luật khi không gọi được LLM. Hệ vẫn chạy end-to-end."""
    agree = [r.agent_name for r in reports if r.predicted_label == baseline["final_risk_level"]]
    disagree = [r.agent_name for r in reports if r.predicted_label != baseline["final_risk_level"]]
    return BoardReport(
        final_risk_level=baseline["final_risk_level"],
        overall_confidence=baseline["overall_confidence"],
        weighted_risk=baseline["weighted_risk"],
        agreement_level=baseline["agreement_level"],
        integrated_rationale=(
            f"Hợp nhất bằng luật: điểm nguy cơ có trọng số {baseline['weighted_risk']:.2f}. "
            f"Kênh đồng thuận: {', '.join(agree) or 'không có'}. "
            f"Kênh khác biệt: {', '.join(disagree) or 'không có'}."
        ),
        converging_evidence=[f"{r.agent_name}: risk={r.risk_score:.2f}" for r in reports],
        conflicting_evidence=[f"{n}: ngược chiều kết luận chung" for n in disagree],
        intervention_suggestions=[],
        uncertainty_note=(
            f"Không gọi được LLM nên đây là báo cáo thuần luật. Chất lượng dữ liệu trung bình "
            f"{baseline['mean_data_quality']:.2f}; mô hình huấn luyện trên 50 trẻ."
        ),
        recommendation="Chuyên gia cần xem trực tiếp bằng chứng của từng kênh.",
    )


def run_board(reports: List[SpecialistReport], wisc_context: str,
              llm: Optional[LLMClient] = None,
              critic_feedback: Optional[str] = None,
              completion: Optional[str] = None,
              lock_label: Optional[str] = None) -> BoardReport:
    baseline = rule_based_baseline(reports)
    if llm is None or not llm.available:
        return _fallback_report(baseline, reports)

    system = SYSTEM_PROMPT
    user = USER_TEMPLATE.format(
        risk_level=baseline["final_risk_level"],
        confidence=baseline["overall_confidence"],
        agreement=baseline["agreement_level"],
        weighted_risk=baseline["weighted_risk"],
        specialists=_compact_specialists(reports),
        wisc=wisc_context,
    )
    if os.getenv("MASADHD_WISC_EVIDENCE") == "1":
        # thí nghiệm WISC làm bằng chứng — tiêu đề gốc cấm dùng WISC để dự đoán, đổi cho khớp
        user = user.replace("## Neuropsychological context (ONLY for interpretation, NOT predictive evidence)",
                            "## Neuropsychological test scores (WISC-III, supplementary evidence)")
    if critic_feedback and lock_label:
        # Kiến trúc 4: Critic chỉ kiểm GIẢI THÍCH — Board-final sửa giải thích, không quyết định lại
        user += (
            "\n\n## The Critic reviewed your EXPLANATION\n"
            f"{critic_feedback}\n"
            f"Your final_risk_level ({lock_label}), overall_confidence and agreement_level are FIXED — the Critic reviews "
            "only whether the explanation is faithful to the evidence. Fix every issue in the explanation (wording, "
            "direction, ADHD pattern, completeness, weighing). Do not change the risk level."
        )
    elif critic_feedback:
        user += (
            "\n\n## The Critic reviewed your draft — revise accordingly\n"
            f"{critic_feedback}\n"
            "Keep final_risk_level, overall_confidence and agreement_level unchanged."
        )

    if completion:
        user += "\n\n" + completion
    parsed = llm.complete_json(system, user)
    if parsed is None:
        return _fallback_report(baseline, reports)

    # Mọi trường số lấy từ luật, LLM chỉ viết giải thích. Đã thử cho LLM chốt nhãn kiểu MacDys
    # (MASADHD_BOARD_MODE=macdys, gỡ 27/10/2026): seed 40, 3 model lật 9 ca, 3 thành đúng · 6 thành sai
    # (outputs/KET_QUA_MAS_MACDYS.md); code cũ ở outputs/_backup/code_before_drop_macdys_*.tar.gz.
    decided = baseline

    suggestions = []
    for item in parsed.get("intervention_suggestions", [])[:4]:
        try:
            priority = str(item.get("priority", "medium")).lower()
            suggestions.append(InterventionSuggestion(
                focus_area=str(item.get("focus_area", ""))[:200],
                reason=str(item.get("reason", ""))[:600],
                suggested_action=str(item.get("suggested_action", ""))[:600],
                priority=priority if priority in ("low", "medium", "high") else "medium",
            ))
        except Exception:
            continue

    return BoardReport(
        final_risk_level=decided["final_risk_level"],
        overall_confidence=decided["overall_confidence"],
        weighted_risk=decided["weighted_risk"],
        agreement_level=decided["agreement_level"],
        integrated_rationale=str(parsed.get("integrated_rationale", ""))[:4000 if FULL_EVIDENCE else 2000],
        converging_evidence=[str(x)[:300] for x in parsed.get("converging_evidence", [])][:MAX_EVIDENCE_ITEMS],
        conflicting_evidence=[str(x)[:300] for x in parsed.get("conflicting_evidence", [])][:MAX_EVIDENCE_ITEMS],
        intervention_suggestions=suggestions,
        uncertainty_note=str(parsed.get("uncertainty_note", ""))[:1000],
        recommendation=str(parsed.get("recommendation", ""))[:1000],
    )
