"""
Critic kiểm QUYẾT ĐỊNH bằng tín hiệu độc lập với Board (MASADHD_CRITIC_DECISION=1).

Critic trước đây đọc đúng bộ bằng chứng của Board nên không có gì để phản biện quyết định: Board đổi nhãn sau
Critic 0–3/50 ca, bỏ Critic accuracy gần như không đổi. Tài liệu nói cùng một điều — critic chỉ cải thiện được
quyết định khi có TÍN HIỆU NGOÀI (CRITIC, Gou et al. ICLR 2024; Kamoi et al. TACL 2024; Huang et al. ICLR 2024).

Hai kiểm tra, đều không chạm vào luồng giải thích (các luật câu chữ, bước bổ sung bằng chứng giữ nguyên):

1. Lật nhãn phải có căn cứ độc lập. Khi Board đi ngược nhãn của luật hợp nhất, Critic xem K trẻ TRAIN giống trẻ
   này nhất (khoảng cách trên đặc trưng của cả 3 kênh, chuẩn hoá theo fold train) và nhãn thật của chúng. Các trẻ
   giống nhất không nghiêng về phía Board -> major: Board phải nêu đặc trưng cụ thể, ổn định, đủ để đi ngược
   điểm hợp nhất — hoặc quay về nhãn luật. K cố định trước = 7 (≈ √40), không chọn theo kết quả.
2. "Đếm đặc trưng" là lỗi suy luận. Lập luận kiểu "số đặc trưng ADHD-like nhiều hơn" coi các đặc trưng tương quan
   (nhiều chỉ số đồng tử cùng kênh) như bằng chứng độc lập -> phải cân theo kênh / độ mạnh. Minor nếu không lật
   nhãn (chỉ sửa câu), major nếu đi kèm một lần lật nhãn luật.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional

import numpy as np

from .schemas import BoardReport, CriticIssue, SpecialistReport

CRITIC_DECISION = os.environ.get("MASADHD_CRITIC_DECISION", "0") == "1"
# Kiến trúc 4: Board quyết định + CỔNG LẬT NHÃN ngay sau bản nháp (không thuộc Critic); Critic CHỈ kiểm giải thích,
# Board-final khoá nhãn. Lý do: mọi lần Critic làm hỏng nhãn đều là khi phản hồi về giải thích bị Board-final hiểu
# thành "kết luận sai" (trẻ 33, 40, 42; gpt-oss holdout trẻ 24, 36); lật nhãn RF sai lại là nguồn lỗi chính của gpt-oss.
# Kiến trúc 5 = kiến trúc 4 + đổi thứ tự: bổ sung đủ bằng chứng mạnh TRƯỚC, rồi Critic kiểm phần giải thích HOÀN
# CHỈNH. Ở kiến trúc 4 Critic chạy trước bước bổ sung: sau Critic còn 8 claim suy luận ngược, bước bổ sung (chưa ai
# kiểm) đẩy lên 36 (Nemotron CV).
ARCH5 = os.environ.get("MASADHD_ARCH5", "0") == "1"
ARCH4 = ARCH5 or os.environ.get("MASADHD_ARCH4", "0") == "1"
K_NEIGHBOURS = 7
UNSTABLE_DIR = 0.8   # chiều ADHD giữ nguyên ở < 80% fold nội bộ -> coi là không ổn định

COUNTING = re.compile(
    r"\b(?:larger|greater|higher) (?:number|count) of\b|\bmore (?:ADHD[-‑– ]?like )?(?:features|markers|deviations)\b"
    r"|\boutnumber|\bmajority of (?:the )?(?:features|markers|evidence|deviations)\b"
    r"|\b(?:\d+|two|three|four|five|six|seven|eight|nine|ten|several|multiple|many|numerous) "
    r"(?:ADHD[-‑– ]?like |strong |higher[-‑– ]risk |risk[-‑– ]raising )?(?:features|markers|deviations)\b"
    r"[^.;]{0,60}\b(?:outweigh|tip|tilt|favou?r|point|suggest|indicate)", re.I)


def neighbour_signal(agents: Dict, row) -> Optional[dict]:
    """K trẻ train giống nhất (mỗi kênh đóng góp ngang nhau vào khoảng cách) và tỉ lệ ADHD trong số đó."""
    d2, y = None, None
    for a in agents.values():
        if a.X_train is None:
            return None
        x = a.model[:-1].transform(row[a.columns].to_numpy(dtype=float).reshape(1, -1))
        part = ((a.X_train - x) ** 2).mean(axis=1)          # chia theo số cột: kênh nhiều cột không lấn át
        d2 = part if d2 is None else d2 + part
        y = a.y_train
    idx = np.argsort(d2)[:K_NEIGHBOURS]
    return {"k": len(idx), "adhd": int(y[idx].sum()), "frac_adhd": float(y[idx].mean())}


def direction_stability(agents: Dict) -> Dict[str, float]:
    out = {}
    for a in agents.values():
        out.update(a.dir_stability)
    return out


def decision_issues(board: BoardReport, reports: List[SpecialistReport], rule_level: str,
                    signal: Optional[dict], stability: Dict[str, float]) -> List[CriticIssue]:
    if not CRITIC_DECISION:
        return []
    issues = []
    flip = board.final_risk_level != rule_level
    text = " ".join([board.integrated_rationale, *board.converging_evidence, *board.conflicting_evidence])

    if flip and signal:
        toward = signal["frac_adhd"] if board.final_risk_level == "high_risk" else 1 - signal["frac_adhd"]
        if toward < 0.5:
            cited = [f for f, s in stability.items() if s < UNSTABLE_DIR
                     and re.search(re.escape(f) + r"(?![a-z0-9_])", text)]
            side = "ADHD" if board.final_risk_level == "high_risk" else "control"
            issues.append(CriticIssue(
                issue_type="evidence_consistency", severity="major",
                message=f"The draft overrides the fused rule estimate ({rule_level}, fused score "
                        f"{board.weighted_risk:.2f}) but independent evidence does not support the override: among the "
                        f"{signal['k']} most similar training children, only {round(toward * signal['k'])} are {side}.",
                evidence=(f"nearest training children: {signal['adhd']}/{signal['k']} ADHD"
                          + (f"; features you cite whose ADHD direction is unstable across training folds: "
                             f"{', '.join(cited[:5])}" if cited else "")),
                required_board_action="Either name the specific, stable features that justify departing from the fused "
                                      "estimate despite the most similar training children, or return to the fused "
                                      "risk level. Do not justify the decision by counting features.",
            ))
    if COUNTING.search(text):
        issues.append(CriticIssue(
            issue_type="evidence_consistency", severity="major" if flip else "minor",
            message="The conclusion is justified by COUNTING features (e.g. 'more ADHD-like features'). Features within "
                    "one channel are correlated, so their number is not independent evidence.",
            evidence=re.search(r"[^.]*" + COUNTING.pattern + r"[^.]*", text, re.I).group(0)[:200]
            if re.search(r"[^.]*" + COUNTING.pattern + r"[^.]*", text, re.I) else "",
            required_board_action="Weigh the evidence by channel and strength (channel risk scores, SHAP size and "
                                  "stability, reliable ADHD direction), not by how many features point each way."
                                  + (" Then re-check whether this weighing still supports departing from the fused "
                                     "estimate." if flip else " This is a wording fix, not a reason to change the risk level."),
        ))
    return issues


def counting_issue(board: BoardReport) -> List[CriticIssue]:
    """Kiến trúc 4: lập luận "đếm đặc trưng" là lỗi GIẢI THÍCH (minor) — nhãn đã do Board + cổng lật nhãn quyết."""
    text = " ".join([board.integrated_rationale, *board.converging_evidence, *board.conflicting_evidence])
    m = re.search(r"[^.]*(?:" + COUNTING.pattern + r")[^.]*", text, re.I)
    if not m:
        return []
    return [CriticIssue(
        issue_type="evidence_consistency", severity="minor",
        message="The explanation weighs evidence by COUNTING features (e.g. 'more ADHD-like features'). Features within "
                "one channel are correlated, so their number is not independent evidence.",
        evidence=m.group(0)[:200],
        required_board_action="Rewrite the weighing in terms of channels and strength (channel risk scores, SHAP size and "
                              "stability, reliable ADHD direction), not how many features point each way.",
    )]


def flip_guard(board: BoardReport, rule_level: str, signal: Optional[dict]) -> dict:
    """Cổng lật nhãn: Board đi ngược nhãn luật hợp nhất thì đa số K trẻ train giống nhất phải ủng hộ lần lật.
    Trả {'flip', 'keep', 'toward', ...}. Ngưỡng 'đa số' cố định trước, không chọn theo kết quả."""
    flip = board.final_risk_level != rule_level
    if not flip or not signal:
        return {"flip": flip, "keep": True, "toward": None}
    toward = signal["frac_adhd"] if board.final_risk_level == "high_risk" else 1 - signal["frac_adhd"]
    return {"flip": True, "keep": toward > 0.5, "toward": round(toward, 3), "rule_level": rule_level,
            "board_level": board.final_risk_level, "neighbours": signal}


def revert_prompt(draft: BoardReport, rule_level: str, g: dict) -> str:
    n = g["neighbours"]
    return ("## Decision check — your risk level has been SET by the system\n"
            f"Your draft concluded {draft.final_risk_level}, departing from the fused rule estimate ({rule_level}, fused "
            f"score {draft.weighted_risk:.2f}). Independent evidence does not support departing from it: among the "
            f"{n['k']} most similar training children, {n['adhd']} have ADHD. So the system keeps the fused estimate.\n"
            f"final_risk_level is now {rule_level} and is FIXED. Rewrite the whole report so that it is consistent with "
            f"{rule_level}: explain which evidence supports it, and present the evidence you had used for "
            f"{draft.final_risk_level} as conflicting evidence. Keep every z value and ADHD-pattern statement correct.")
