"""
Điều phối MAS-ADHD bằng LangGraph.

Hình dạng đồ thị giữ nguyên từ MacDys — đó là chủ ý: kiến trúc specialist và
luồng Specialist -> Board -> Critic -> Board-final không đổi, chỉ trục phân rã
đổi từ "ba nhiệm vụ đọc" sang "ba kênh bằng chứng". Nhờ vậy mọi khác biệt kết
quả so với MacDys quy được về trục phân rã.

Hai lỗi của MacDys đã sửa ở đây:
  - MacDys ghi khoá "needs_revision" nhưng khai báo "need_revision" -> cờ không
    bao giờ đọc đúng
  - đồ thị MacDys tuyến tính, không có conditional edge, nên ALLOW_CRITIC_REVISION
    là dead config và vòng revision không tồn tại
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .board import FULL_EVIDENCE, completion_prompt, missing_in_rationale, run_board
from .claim_check import VI, board_sentences, check_board_text
from .critic import feedback_text, run_critic
from .llm import LLMClient
from .reporter import ENABLED as CLINICAL_REPORT, run_reporter
from .schemas import AssessmentReport, BoardReport, ClinicalReport, CriticReport, SpecialistReport
from .specialist import FittedAgent, run_specialist


class GraphState(TypedDict, total=False):
    subject_id: str
    group_truth: Optional[str]
    row: Any                       # pandas Series — một phiên
    norms: Any                     # DataFrame nhóm chứng, để chuẩn hoá z
    agents: Dict[str, FittedAgent]
    wisc_context: str
    llm: Optional[LLMClient]
    allow_revision: bool

    pupillometry_report: SpecialistReport
    oculomotor_report: SpecialistReport
    behavioral_report: SpecialistReport

    board_draft: BoardReport
    critic_report: CriticReport
    board_final: BoardReport
    needs_revision: bool
    claim_rounds: int              # số vòng sửa câu chữ sau Board-final (0..MAX_CLAIM_ROUNDS)
    claim_left: int                # số câu còn lệch bằng chứng sau vòng cuối
    board_decided: BoardReport     # báo cáo trước bước viết bổ sung bằng chứng (MASADHD_FULL_EVIDENCE=1)
    completion_rounds: int
    completion_missing: int        # số bằng chứng mạnh còn thiếu trong phần giải thích sau vòng cuối
    decision_signal: Optional[dict]  # tín hiệu độc lập Critic dùng kiểm quyết định (MASADHD_CRITIC_DECISION=1)
    board_raw_draft: BoardReport     # bản nháp gốc trước cổng lật nhãn (MASADHD_ARCH4=1)
    board_precomplete: BoardReport   # bản nháp (sau cổng) trước khi bổ sung bằng chứng (MASADHD_ARCH5=1)
    draft_completion_rounds: int
    draft_completion_missing: int
    flip_guard: Optional[dict]
    clinical_report: ClinicalReport  # báo cáo cho bác sĩ (MASADHD_CLINICAL_REPORT=1), không đổi nhãn
    final_report: Dict[str, Any]


def _specialist_node(agent_key: str, state_key: str):
    def node(state: GraphState) -> Dict[str, Any]:
        report = run_specialist(state["agents"][agent_key], state["row"], state["norms"])
        return {state_key: report}
    return node


def _collect(state: GraphState) -> List[SpecialistReport]:
    return [
        state["pupillometry_report"],
        state["oculomotor_report"],
        state["behavioral_report"],
    ]


def board_draft_node(state: GraphState) -> Dict[str, Any]:
    draft = run_board(_collect(state), state.get("wisc_context", ""), state.get("llm"))
    return {"board_draft": draft}


def flip_guard_node(state: GraphState) -> Dict[str, Any]:
    """Kiến trúc 4 (MASADHD_ARCH4=1): Board lật nhãn luật hợp nhất thì phải được đa số K trẻ train giống nhất ủng hộ;
    không thì trả về nhãn luật và Board viết lại báo cáo cho khớp (khoá nhãn). Đây là CHÍNH SÁCH QUYẾT ĐỊNH của Board,
    không phải Critic. Bản nháp gốc giữ trong `board_raw_draft` để đo."""
    from .board import rule_based_baseline
    from .decision_check import ARCH4, flip_guard, neighbour_signal, revert_prompt
    draft = state["board_draft"]
    if not ARCH4 or not state.get("agents"):
        return {}
    reports = _collect(state)
    base = rule_based_baseline(reports)
    g = flip_guard(draft, base["final_risk_level"], neighbour_signal(state["agents"], state["row"]))
    out = {"board_raw_draft": draft, "flip_guard": {k: v for k, v in g.items() if k != "neighbours"} |
           ({"neighbours": g["neighbours"]} if g.get("neighbours") else {})}
    if g["keep"] or state.get("llm") is None:
        return out
    new = run_board(reports, state.get("wisc_context", ""), state.get("llm"),
                    completion=revert_prompt(draft, base["final_risk_level"], g))
    if not new.intervention_suggestions and "Không gọi được LLM" in new.uncertainty_note:
        return out   # LLM hỏng -> giữ bản nháp
    new = new.model_copy(update={"final_risk_level": base["final_risk_level"],
                                 "overall_confidence": base["overall_confidence"],
                                 "agreement_level": base["agreement_level"]})
    return out | {"board_draft": new}


def decision_signal(state: GraphState) -> Optional[dict]:
    """Tín hiệu độc lập cho Critic kiểm quyết định (chỉ khi MASADHD_CRITIC_DECISION=1): trẻ train giống nhất
    + độ ổn định chiều ADHD qua fold nội bộ. Tính từ FittedAgent của fold train — không rò rỉ."""
    from .decision_check import CRITIC_DECISION, direction_stability, neighbour_signal
    if not CRITIC_DECISION or not state.get("agents"):
        return None
    return {"neighbours": neighbour_signal(state["agents"], state["row"]),
            "stability": direction_stability(state["agents"])}


def critic_node(state: GraphState) -> Dict[str, Any]:
    sig = decision_signal(state)
    critic = run_critic(state["board_draft"], _collect(state), state.get("llm"), sig)
    return {"critic_report": critic, "needs_revision": critic.verdict == "revise", "decision_signal": sig}


def should_revise(state: GraphState) -> str:
    """Conditional edge thật — MacDys thiếu đúng chỗ này."""
    if state.get("needs_revision") and state.get("allow_revision", True):
        return "board_final"
    return "keep_draft"


# Vòng sửa câu chữ sau Board-final: đo trên 150 ca Nemotron, Board chỉ sửa ~1/4 số câu mà Critic
# đã chỉ đích danh (61 -> 45). Lặp lại với ĐÚNG những câu còn sai, tối đa MAX_CLAIM_ROUNDS lần.
# Vòng này chỉ sửa lời văn: nhãn / độ tin cậy / đồng thuận giữ nguyên như sau vòng sửa đầu.
MAX_CLAIM_ROUNDS = 2


def _claim_feedback(left) -> str:
    def how(z):
        a = abs(z)
        side = "higher" if z > 0 else "lower"
        if a < 0.5:
            return "say WITHIN THE NORMAL RANGE; do not describe it as abnormal"
        if a < 1:
            return f"say SLIGHTLY {side.upper()} than controls"
        if a < 1.5:
            return f"say {side.upper()} than controls, without 'marked/strong/substantial'"
        return f"say CLEARLY {side.upper()} than controls"
    lines = ["## Automatic check: these sentences STILL do not match the Specialist evidence — you MUST rewrite them"]
    for h in left[:8]:
        if h["kind"] == "language":
            lines.append(f"- «{h['sentence'][:200]}» → rewrite this sentence entirely in English.")
        elif h["kind"] == "reference":
            lines.append(f"- «{h['sentence'][:200]}» → the reference group is the CONTROL group, not a clinical / patient group.")
        else:
            lines.append(f"- «{h['sentence'][:200]}» — {h['feature']}: the Specialist reports "
                         f"{VI.get(h['deviation'], h['deviation'])} (z={h['z']:+.2f}) → {how(h['z'])}.")
    lines.append("Group only features of the SAME direction in one statement. "
                 "Keep final_risk_level, overall_confidence and agreement_level unchanged.")
    return "\n".join(lines)


def board_final_node(state: GraphState) -> Dict[str, Any]:
    from .decision_check import ARCH4
    reports = _collect(state)
    feedback = feedback_text(state["critic_report"])
    draft = state["board_draft"]
    from .decision_check import ARCH5
    if ARCH5:   # bản Critic kiểm đã nêu đủ bằng chứng mạnh -> bản viết lại phải giữ đủ
        from .board import _strong_checklist
        feedback += ("\n\nKeep naming EVERY feature of the strong-evidence checklist below, with its z, in "
                     "integrated_rationale while you fix the issues." + _strong_checklist(reports, force=True))
    final = run_board(reports, state.get("wisc_context", ""), state.get("llm"), critic_feedback=feedback,
                      lock_label=draft.final_risk_level if ARCH4 else None)
    if ARCH4:   # Critic chỉ kiểm giải thích -> nhãn của bản (đã qua cổng lật nhãn) giữ nguyên
        final = final.model_copy(update={k: getattr(draft, k) for k in
                                         ("final_risk_level", "overall_confidence", "agreement_level")})
    rounds = 0
    left = check_board_text(board_sentences(final), reports)
    while left and rounds < MAX_CLAIM_ROUNDS and state.get("llm") is not None:
        new = run_board(reports, state.get("wisc_context", ""), state.get("llm"),
                        critic_feedback=feedback + "\n\n" + _claim_feedback(left))
        if not new.intervention_suggestions and "Không gọi được LLM" in new.uncertainty_note:
            break   # LLM hỏng -> giữ bản đang có, không thay bằng báo cáo thuần luật
        rounds += 1
        final = new.model_copy(update={k: getattr(final, k) for k in
                                       ("final_risk_level", "overall_confidence", "agreement_level")})
        left = check_board_text(board_sentences(final), reports)
    return {"board_final": final, "claim_rounds": rounds, "claim_left": len(left)}


def keep_draft_node(state: GraphState) -> Dict[str, Any]:
    return {"board_final": state["board_draft"]}


MAX_COMPLETION_ROUNDS = 2


def _complete(state: GraphState, board: BoardReport):
    """Viết lại phần giải thích cho tới khi nêu đủ bằng chứng mạnh (khoá nhãn). Trả (bản mới, số vòng, còn thiếu)."""
    reports = _collect(state)
    decided, final, rounds = board, board, 0
    missing = missing_in_rationale(final, reports)
    while missing and rounds < MAX_COMPLETION_ROUNDS:
        new = run_board(reports, state.get("wisc_context", ""), state.get("llm"),
                        completion=completion_prompt(decided, reports, missing))
        if not new.intervention_suggestions and "Không gọi được LLM" in new.uncertainty_note:
            break
        rounds += 1
        final = new.model_copy(update={k: getattr(decided, k) for k in
                                       ("final_risk_level", "overall_confidence", "agreement_level")})
        missing = missing_in_rationale(final, reports)
    return final, rounds, len(missing)


def complete_draft_node(state: GraphState) -> Dict[str, Any]:
    """Kiến trúc 5: bổ sung đủ bằng chứng mạnh vào BẢN NHÁP (sau cổng lật nhãn), để Critic kiểm bản hoàn chỉnh."""
    if not FULL_EVIDENCE or state.get("llm") is None:
        return {}
    done, rounds, left = _complete(state, state["board_draft"])
    return {"board_draft": done, "board_precomplete": state["board_draft"], "draft_completion_rounds": rounds,
            "draft_completion_missing": left}


def complete_evidence_node(state: GraphState) -> Dict[str, Any]:
    """Sau khi đã quyết định (có hay không qua vòng Critic): phần giải thích phải nêu ĐỦ bằng chứng mạnh.
    Nhãn / độ tin cậy / mức đồng thuận bị KHOÁ — bước này chỉ viết lại phần giải thích, không quyết định lại.
    Ở kiến trúc 5 bước này chỉ là lưới an toàn: bổ sung khi bản viết lại theo Critic làm rơi bằng chứng."""
    final = state["board_final"]
    if not FULL_EVIDENCE or state.get("llm") is None:
        return {}
    reports = _collect(state)
    decided, rounds = final, 0
    missing = missing_in_rationale(final, reports)
    while missing and rounds < MAX_COMPLETION_ROUNDS:
        new = run_board(reports, state.get("wisc_context", ""), state.get("llm"),
                        completion=completion_prompt(decided, reports, missing))
        if not new.intervention_suggestions and "Không gọi được LLM" in new.uncertainty_note:
            break   # LLM hỏng -> giữ bản đang có
        rounds += 1
        final = new.model_copy(update={k: getattr(decided, k) for k in
                                       ("final_risk_level", "overall_confidence", "agreement_level")})
        missing = missing_in_rationale(final, reports)
    return {"board_final": final, "board_decided": decided, "completion_rounds": rounds,
            "completion_missing": len(missing)}


def finalize_node(state: GraphState) -> Dict[str, Any]:
    # báo cáo cuối cho bác sĩ: viết lại kết luận đã chốt bằng lời thường, mỗi câu dẫn mã bằng chứng [E#]
    clinical = (run_reporter(state["board_final"], _collect(state), state["row"], state["norms"],
                             state.get("llm"), state.get("wisc_context", "")) if CLINICAL_REPORT else None)
    report = AssessmentReport(
        subject_id=state["subject_id"],
        group_truth=state.get("group_truth"),
        specialist_reports=_collect(state),
        board_draft=state["board_draft"],
        critic_report=state["critic_report"],
        board_final=state["board_final"],
        clinical_report=clinical,
    )
    return {"final_report": report.model_dump(), "clinical_report": clinical}


def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("pupillometry_agent", _specialist_node("Pupillometry", "pupillometry_report"))
    graph.add_node("oculomotor_agent", _specialist_node("Oculomotor", "oculomotor_report"))
    graph.add_node("behavioral_agent", _specialist_node("Behavioral", "behavioral_report"))
    graph.add_node("board_draft", board_draft_node)
    graph.add_node("critic", critic_node)
    graph.add_node("board_final", board_final_node)
    graph.add_node("keep_draft", keep_draft_node)
    graph.add_node("complete_evidence", complete_evidence_node)
    graph.add_node("finalize", finalize_node)

    # ba specialist chạy song song
    for name in ("pupillometry_agent", "oculomotor_agent", "behavioral_agent"):
        graph.add_edge(START, name)
    graph.add_edge(
        ["pupillometry_agent", "oculomotor_agent", "behavioral_agent"], "board_draft"
    )
    from .decision_check import ARCH5
    graph.add_node("flip_guard", flip_guard_node)
    graph.add_edge("board_draft", "flip_guard")
    if ARCH5:
        graph.add_node("complete_draft", complete_draft_node)
        graph.add_edge("flip_guard", "complete_draft")
        graph.add_edge("complete_draft", "critic")
    else:
        graph.add_edge("flip_guard", "critic")
    graph.add_conditional_edges(
        "critic", should_revise, {"board_final": "board_final", "keep_draft": "keep_draft"}
    )
    graph.add_edge("board_final", "complete_evidence")
    graph.add_edge("keep_draft", "complete_evidence")
    graph.add_edge("complete_evidence", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()
