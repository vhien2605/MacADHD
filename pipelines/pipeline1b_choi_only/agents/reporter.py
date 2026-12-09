"""
Báo cáo cuối cho bác sĩ (tiếng Anh) — bước xuất báo cáo trong finalize, KHÔNG phải agent/tầng riêng.

Vì sao cần: lời giải thích của Board là ngôn ngữ của người làm mô hình
("pupil_peak_probe_cv (z=+1.92)") — đúng và kiểm được, nhưng bác sĩ không dùng được.
Bước này KHÔNG quyết định gì: mức nguy cơ, độ tin cậy, bằng chứng nào nghiêng về đâu
đều chép từ Board/Specialist. Nó chỉ dịch sang câu chữ tự nhiên gắn với bài test mà trẻ đã làm.

Hai lớp tách bạch:
  1. Gói bằng chứng (dựng TẤT ĐỊNH, không LLM): mỗi bằng chứng một mã E#, kèm ý nghĩa bằng lời
     thường, trẻ khác trẻ đối chứng thế nào, giá trị của trẻ, khoảng của trẻ đối chứng, xếp hạng,
     mức độ, độ tin cậy — và cả tên đặc trưng, z, AUC cho người kiểm toán.
  2. Báo cáo bằng lời (LLM, tiếng Anh tự nhiên): mỗi câu quan sát phải dẫn [E#].

Bộ kiểm tra tự động (không cần LLM):
  - mã E# được dẫn phải có trong gói; quan sát cùng chiều kết luận; nhắc đủ bằng chứng mạnh
  - không lọt thuật ngữ mô hình (tên biến, z=, SHAP, AUC, Lévy, percentile...)
  - MỌI con số trong một câu phải có trong các bằng chứng câu đó dẫn — chống bịa số
  - không chen chữ ngoài tiếng Anh, không lặp từ
Lỗi -> một vòng sửa có phản hồi; lỗi nhẹ sửa tất định; vẫn lỗi -> báo cáo khuôn mẫu viết từ gói bằng chứng.

Gọi trong finalize_node (agents/workflow.py). Bật/tắt: MASADHD_CLINICAL_REPORT=1 (mặc định bật; không đổi nhãn nên không ảnh
hưởng mọi kết quả accuracy/AUC trước đây).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .mechanism import build_profile, summary_lines
from .specialist import SEQ_PHASE_TEXT, SEQ_SHAPE_TEXT, SEQ_SIGNAL_FEATURE, seq_direction, seq_reason
from .schemas import (BoardReport, ClinicalIntervention, ClinicalObservation, ClinicalReport, EvidenceRef,
                      SpecialistReport)

ENABLED = os.environ.get("MASADHD_CLINICAL_REPORT", "1") == "1"
# model suy luận tính cả phần "suy nghĩ" vào token trả về
MAX_TOKENS = int(os.environ.get("MASADHD_REPORTER_MAX_TOKENS", "12000"))
# Độ bao phủ của báo cáo cho bác sĩ (chỉ tầng này — chạy SAU khi nhãn đã chốt nên không thể đổi dự báo):
# thêm vào gói bằng chứng mọi đặc trưng lệch rõ khỏi Ctrl mà Specialist không đưa lên Board (top SHAP + localized
# bỏ sót), kể cả chỉ số mô tả không nằm trong mô hình (vị trí mắt). Các mục này vào mục riêng "other observations"
# và ghi rõ không dùng để ra kết luận. Lời mô tả α/γ Lévy sửa cho đúng mức (bước dịch < 1 px/ms, không phải "nhảy").
FULL_COVERAGE = os.environ.get("MASADHD_FULL_COVERAGE", "0") == "1"
# số vòng sửa tối đa của LLM; không đặt = hành vi cũ (3 nếu FULL_COVERAGE, ngược lại 1)
REPAIR_TAG = os.environ.get("MASADHD_REPORTER_REPAIR_TAG", "0") == "1"   # c5: thêm dòng "[repair round k of N]" vào lời nhắc sửa; mặc định tắt ≡ cũ
C6 = os.environ.get("MASADHD_REPORTER_C6", "0") == "1"   # c6 (phương án C): sửa thiết kế Reporter; mặc định tắt ≡ cũ
# (1) câu converging dẫn mục ỦNG HỘ có cờ độ tin cậy phải nêu cờ bằng từ cảnh báo (regex KHOÁ trước khi thấy kết quả)
CAUTION = re.compile(r"\b(not stable|unstable|not (?:very )?reliable|unreliable|only \d+ turns|few turns|few trials|less (?:certain|reliable)|tentative|cautious|caution|limited)\b", re.I)
REPAIR_ROUNDS = int(os.environ["MASADHD_REPORTER_FIX_ROUNDS"]) if os.environ.get("MASADHD_REPORTER_FIX_ROUNDS") else None
ADD_STRONG_Z, ADD_ANY_Z, ADD_AUC, MAX_ADDED = 1.0, 1.4, 0.1, 10
# Báo cáo phải GỌN cho bác sĩ: chỉ bắt buộc phủ đủ phần ánh nhìn THẤY ĐƯỢC trên product (đường đi của mắt trên bảng ô chấm
# lúc chấm hiện) — các số mũ Lévy, ra ngoài lưới, xa giữa lưới. Kênh khác giữ quy tắc cũ (nêu đủ bằng chứng mạnh).
VISIBLE = ("gaze_levy_", "gaze_off_grid_rate", "gaze_dist_center_mean")
MAX_WORDS = 380
# Trích SỐ LIỆU cho đáng tin (chỉ tầng báo cáo — không đổi nhãn / độ tin cậy): mỗi câu nêu phát hiện phải kèm số của
# trẻ và của Ctrl (hoặc thứ hạng "x of y control children"). Đồng tử / ánh nhìn trước chỉ có thứ hạng -> nay có giá trị.
CITE_NUMBERS = os.environ.get("MASADHD_CITE_NUMBERS", "1" if FULL_COVERAGE else "0") == "1"
# mục BẮT BUỘC nêu trong một mục bằng chứng (không chỉ trong tóm tắt): những gì product vẽ ra cho bác sĩ đối chiếu —
# đường đi của mắt (VISIBLE) và, ở chế độ trích số, cả đồ thị đồng tử (scripts/slide_case_pupil.py)
# + các pha mạng chuỗi đồng tử (Choi) dựa vào, nếu có: góc nhìn của mạng phải có mặt trong báo cáo
REQUIRED = VISIBLE + (("pupil_",) if CITE_NUMBERS else ()) + ("choiphase_",)
if CITE_NUMBERS:
    MAX_WORDS = 450   # số liệu thêm chữ; vẫn gọn để bác sĩ đọc trong một phút

DOMAIN = {
    "Behavioral": "Memory and responses",
    "Oculomotor": "Eye movements while viewing the dots",
    "Pupillometry": "Pupil response (mental effort)",
}

TASK = (
    "The test (a Sternberg visuospatial working-memory task): on each turn the child sees three 4x4 grids in a row, "
    "each with 1 dot (easy turns: remember 3 dots) or 2 dots (hard turns: remember 6 dots), and keeps their positions "
    "in mind. A distracting picture may appear (a neutral photo, an emotional photo, or another dot grid). Then one dot "
    "is shown again and the child presses YES/NO: did this dot appear before? 160 turns, about 30 minutes. "
    "An eye tracker records the size of the pupil 1000 times per second."
)

# đặc trưng -> (ý nghĩa bằng lời thường, đơn vị hiển thị)
# đơn vị: pct (tỉ lệ -> %), cv (hệ số biến thiên -> %), ms, idx (2 chữ số), score, rate, rank (chỉ xếp hạng)
CLINICAL: Dict[str, Tuple[str, str]] = {
    "behav_accuracy": ("share of correct answers to 'did this dot appear before?'", "pct"),
    "behav_dprime": ("how well the child tells dots already seen from new dots (higher = more reliable memory)", "idx"),
    "behav_dprime_load_low": ("how well the child tells seen from new dots on easy turns (3 dots)", "idx"),
    "behav_dprime_load_high": ("how well the child tells seen from new dots on hard turns (6 dots)", "idx"),
    "behav_rt_cv": ("how much the child's answer time swings from turn to turn", "cv"),
    "behav_rt_prev_cv": ("how much the child's answer time swings from turn to turn", "cv"),
    "behav_rt_delta_sd": ("how much answer time jumps between two consecutive turns", "ms"),
    "behav_rt_prev_iqr": ("gap between the child's fast and slow answers", "ms"),
    "behav_rt_mean": ("average time to answer", "ms"),
    "behav_rt_sd": ("gap between the child's fast and slow answers", "ms"),
    "behav_rt_prev_sd": ("gap between the child's fast and slow answers", "ms"),
    "behav_rt_iqr": ("gap between the child's fast and slow answers", "ms"),
    "behav_slow_rate": ("share of very slow answers", "pct"),
    "behav_correct_cv": ("how much right/wrong answers swing across parts of the session", "rank"),
    "behav_correct_sd": ("how much right/wrong answers swing across parts of the session", "rank"),
    "behav_correct_skew": ("stretches of the session with clustered errors", "rank"),
    "behav_lapse_rate": ("share of turns answered very late or not at all", "pct"),
    "behav_omission_rate": ("share of turns with no answer", "pct"),
    "pupil_tepr_probe": ("how much the pupil widens while the child recalls the answer (mental effort)", "rank"),
    "pupil_tepr_peak": ("largest pupil widening during a turn", "rank"),
    "pupil_load_effect": ("extra pupil widening when the task gets harder (6 vs 3 dots)", "rank"),
    "pupil_distractor_effect": ("pupil reaction to an emotional picture", "rank"),
    "pupil_peak_probe_cv": ("how much the HIGHEST pupil widening at answer time varies from turn to turn", "rank"),
    "pupil_tepr_probe_cv": ("how much the AVERAGE pupil widening at answer time varies from turn to turn", "rank"),
    "pupil_slope_probe_cv": ("how much the speed of pupil widening varies from turn to turn", "rank"),
    "pupil_peak_probe_skew": ("occasional turns with an unusually high PEAK pupil reaction at answer time", "rank"),
    "pupil_tepr_probe_skew": ("occasional turns with an unusually large AVERAGE pupil reaction at answer time", "rank"),
    "pupil_tepr_encoding": ("how much the pupil widens while the child memorises the dots", "au"),
    "pupil_tepr_delay": ("how much the pupil widens in the short pause after the dots", "au"),
    "pupil_tepr_distractor": ("how much the pupil widens while the distracting picture is shown", "au"),
    "pupil_tepr_encoding_skew": ("occasional off turns of the pupil while memorising the dots", "rank"),
    "pupil_tepr_delay_skew": ("occasional off turns of the pupil while holding the dots in mind", "rank"),
    "pupil_tepr_encoding_sd": ("how much the pupil varies while memorising the dots", "rank"),
    "pupil_tonic_baseline": ("pupil size at rest before each turn (background alertness)", "rank"),
    "pupil_blink_rate_min": ("blinks per minute", "rate"),
    "gaze_levy_alpha_pdf": ("how the eyes move while viewing the dots (sudden long jumps vs small steps)", "rank"),
    "gaze_levy_alpha_pdf_x": ("horizontal eye movement while viewing the dots (sudden long jumps vs small steps)", "rank"),
    "gaze_levy_alpha_pdf_y": ("vertical eye movement while viewing the dots (sudden long jumps vs small steps)", "rank"),
    "gaze_levy_gamma_msd": ("how fast the gaze drifts away from where it was looking", "rank"),
    "gaze_levy_alpha_dfa": ("how regular the path of the gaze is while viewing the dots", "rank"),
}
# chỉ số mô tả vị trí / độ vững của mắt (bộ đặc trưng gaze cũ) — chỉ dùng cho mục quan sát bổ sung
OBSERVE: Dict[str, Tuple[str, str]] = {
    "gaze_off_grid_rate": ("share of the session the eyes were outside the dot grid", "pct"),
    "gaze_off_grid_probe": ("share of time the eyes were outside the grid while the test dot was shown", "pct"),
    "gaze_off_grid_distractor": ("share of time the eyes were outside the grid during the distracting picture", "pct"),
    "gaze_dist_center_mean": ("how far, on average, the eyes were from the middle of the grid", "rank"),
    "gaze_fix_stability_probe": ("how much the eyes wobble while looking at the test dot", "rank"),
    "gaze_fix_stability_distractor": ("how much the eyes wobble during the distracting picture", "rank"),
}
OBSERVE_DIR: Dict[str, Tuple[str, str]] = {
    # cùng một hướng từ cho cả hai chiều ("more/less time … off the grid"): lời "stay on the grid more" cho trẻ ít ra
    # ngoài lưới làm bộ kiểm tra chiều (direction_errors) báo nhầm khi LLM viết đúng "less time outside the grid" (trẻ 30)
    "gaze_off_grid_rate": ("less time with the eyes off the grid", "more time with the eyes off the grid"),
    "gaze_off_grid_probe": ("less time with the eyes off the grid when the test dot is shown",
                            "more time with the eyes off the grid when the test dot is shown"),
    "gaze_off_grid_distractor": ("less time with the eyes off the grid during the picture",
                                 "more time with the eyes off the grid during the picture"),
    "gaze_dist_center_mean": ("eyes stay closer to the middle of the grid", "eyes are further from the middle of the grid"),
    "gaze_fix_stability_probe": ("steadier eyes on the test dot", "eyes wobble more on the test dot"),
    "gaze_fix_stability_distractor": ("steadier eyes during the picture", "eyes wobble more during the picture"),
}
# lời mô tả Lévy đúng mức: đuôi phân bố bước dịch 1 ms (dưới 1 px), không phải cú nhảy mắt
LEVY_FIX_CLINICAL = {
    "gaze_levy_alpha_pdf": ("how steady the eyes are while viewing a dot (small quick shifts of the eye)", "rank"),
    "gaze_levy_alpha_pdf_x": ("how steady the eyes are side to side while viewing a dot", "rank"),
    "gaze_levy_alpha_pdf_y": ("how steady the eyes are up and down while viewing a dot", "rank"),
}
LEVY_FIX_DIR = {
    "gaze_levy_alpha_pdf": ("eyes are less steady on the dot: more larger quick shifts", "eyes are steadier on the dot"),
    "gaze_levy_alpha_pdf_x": ("eyes are less steady side to side: more larger sideways shifts", "eyes are steadier side to side"),
    "gaze_levy_alpha_pdf_y": ("eyes are less steady up and down: more larger up-down shifts", "eyes are steadier up and down"),
}

# kết quả bằng lời theo CHIỀU lệch của trẻ: đặc trưng -> (khi trẻ thấp hơn đối chứng, khi trẻ cao hơn)
DIRECTION: Dict[str, Tuple[str, str]] = {
    "behav_accuracy": ("fewer correct answers", "more correct answers"),
    "behav_dprime": ("weaker at telling seen dots from new ones", "better at telling seen dots from new ones"),
    "behav_dprime_load_low": ("weaker at telling seen from new dots on easy turns", "better on easy turns"),
    "behav_dprime_load_high": ("weaker at telling seen from new dots on hard turns", "better on hard turns"),
    "behav_rt_cv": ("steadier answer times", "answer times swing more, fast one turn and slow the next"),
    "behav_rt_prev_cv": ("steadier answer times", "answer times swing more, fast one turn and slow the next"),
    "behav_rt_delta_sd": ("steadier pace between turns", "bigger jumps in answer time between consecutive turns"),
    "behav_rt_prev_iqr": ("smaller gap between fast and slow answers", "bigger gap between fast and slow answers"),
    "behav_rt_prev_sd": ("smaller gap between fast and slow answers", "bigger gap between fast and slow answers"),
    "behav_rt_iqr": ("smaller gap between fast and slow answers", "bigger gap between fast and slow answers"),
    "behav_rt_sd": ("smaller gap between fast and slow answers", "bigger gap between fast and slow answers"),
    "behav_rt_mean": ("answers faster", "answers slower"),
    "behav_omission_rate": ("fewer skipped turns", "more skipped turns"),
    "behav_correct_cv": ("steadier performance across the session", "performance rises and falls more across the session"),
    "behav_correct_sd": ("steadier performance across the session", "performance rises and falls more across the session"),
    "behav_correct_skew": ("fewer clusters of errors", "errors come in clusters"),
    "behav_lapse_rate": ("fewer very late or missed answers", "more very late or missed answers"),
    "pupil_tepr_probe": ("pupil widens less while recalling the answer", "pupil widens more while recalling the answer"),
    "pupil_tepr_peak": ("smaller peak pupil widening", "larger peak pupil widening"),
    "pupil_load_effect": ("pupil barely widens more when the task gets harder", "pupil widens more when the task gets harder"),
    "pupil_distractor_effect": ("weaker pupil reaction to emotional pictures", "stronger pupil reaction to emotional pictures"),
    "pupil_peak_probe_cv": ("peak pupil widening at answer time is more even from turn to turn",
                            "peak pupil widening at answer time is uneven from turn to turn"),
    "pupil_tepr_probe_cv": ("average pupil widening at answer time is more even from turn to turn",
                            "average pupil widening at answer time is uneven from turn to turn"),
    "pupil_slope_probe_cv": ("more even speed of pupil widening", "speed of pupil widening is uneven from turn to turn"),
    "pupil_peak_probe_skew": ("fewer turns with an unusually high peak pupil reaction",
                              "some turns with an unusually high peak pupil reaction"),
    "pupil_tepr_probe_skew": ("fewer turns with an unusually large average pupil reaction",
                              "some turns with an unusually large average pupil reaction"),
    "pupil_tepr_encoding": ("pupil widens less while memorising the dots", "pupil widens more while memorising the dots"),
    "pupil_tepr_delay": ("pupil widens less in the short pause after the dots",
                         "pupil widens more in the short pause after the dots"),
    "pupil_tepr_distractor": ("pupil widens less while the distracting picture is shown",
                              "pupil widens more while the distracting picture is shown"),
    "pupil_tepr_encoding_skew": ("fewer odd turns while memorising", "some odd pupil turns while memorising"),
    "pupil_tepr_delay_skew": ("fewer odd turns while holding in mind", "some odd pupil turns while holding the dots in mind"),
    "pupil_tepr_encoding_sd": ("steadier pupil while memorising", "pupil varies more while memorising"),
    "pupil_tonic_baseline": ("smaller pupil at rest", "larger pupil at rest"),
    "pupil_blink_rate_min": ("blinks less", "blinks more"),
    "gaze_levy_alpha_pdf": ("eyes make more sudden long jumps while viewing the dots", "eyes make fewer long jumps"),
    "gaze_levy_alpha_pdf_x": ("eyes make more sudden long sideways jumps while viewing the dots", "fewer long sideways jumps"),
    "gaze_levy_alpha_pdf_y": ("eyes make more sudden long up-down jumps while viewing the dots", "fewer long up-down jumps"),
    "gaze_levy_gamma_msd": ("gaze drifts away more slowly", "gaze drifts away from the target faster"),
    "gaze_levy_alpha_dfa": ("less regular gaze path", "more regular gaze path"),
}

WISC_EN = {
    "Cues": "Coding", "Processing_speed": "Processing Speed", "Arithmetic": "Arithmetic", "Digit_span": "Digit Span",
    "Freedom_from_distractibility": "Freedom from Distractibility", "Full_Scale_IQ": "Full Scale IQ",
}

# thuật ngữ của người làm mô hình — không được lọt vào lời cho bác sĩ
JARGON = [r"\b[a-z]+_[a-z0-9_]+\b", r"\bz\s*=", r"\bz-scores?\b", r"\bSHAP\b", r"\bAUC\b", r"Lévy|Levy", r"\bα|\bγ",
          r"\bDFA\b", r"\bMSD\b", r"\bCV\b", r"\bpercentile", r"\bd['′]", r"risk_up|higher_risk|lower_risk",
          r"\bfeature(s)?\b", r"\bclassifier\b", r"\bcoefficient of variation\b"]
# phần bản cho bác sĩ in nguyên lời LLM (KEY FINDINGS dựng tất định) -> không được nói về mô hình
DOCTOR_PARTS = ("integrated_rationale", "conflicting_evidence", "uncertainty_note", "recommendation",
                "intervention_suggestions")
MODEL_TALK = re.compile(r"\b(models?|AI|contributions?|training (sample|set|data))\b", re.I)
NON_ENGLISH = (r"[Ѐ-ӿ฀-๿぀-ヿ㐀-鿿가-힯"
               r"ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹĂÂĐÊÔƠƯ]+")
# Mục từ mạng chuỗi đồng tử (Choi): pha của lượt mà mạng dựa vào (agents/specialist.seq_phase_findings) + tín hiệu
# đồng tử THẬT ở pha đó (đã trừ mức nghỉ, như đồ thị A của slide; data/processed/pupil_phase_signal.csv)
SEQ_SIGNAL = os.environ.get("MASADHD_SEQ_SIGNAL", str(Path(__file__).resolve().parent.parent / "data" / "processed"
                                                      / "pupil_phase_signal.csv"))
SEQ_NEW = {f: p for p, f in SEQ_SIGNAL_FEATURE.items() if f.startswith("choiphase_")}
CLINICAL.update({f: (f"how much the pupil widens {SEQ_PHASE_TEXT[p]}", "au") for f, p in SEQ_NEW.items()})
DIRECTION.update({f: (f"pupil widens less {SEQ_PHASE_TEXT[p]}", f"pupil widens more {SEQ_PHASE_TEXT[p]}")
                  for f, p in SEQ_NEW.items()})

TASK_NUMBERS = {"1", "2", "3", "4", "6", "16", "160", "30", "1000"}
COHORT_NUMBERS = {"50", "22", "28"}   # cỡ mẫu được phép nhắc ở phần độ tin cậy


# đơn vị khi trích số: cỡ đồng tử theo đơn vị máy đo, độ dao động giữa các lượt theo % quanh trung bình của chính trẻ
NUMBER_UNITS = {
    **{f: "au" for f in ("pupil_tepr_probe", "pupil_tepr_peak", "pupil_load_effect", "pupil_distractor_effect",
                         "pupil_tonic_baseline")},
    **{f: "cv" for f in ("pupil_peak_probe_cv", "pupil_tepr_probe_cv", "pupil_slope_probe_cv")},
    **{f: "idx" for f in ("pupil_peak_probe_skew", "pupil_tepr_probe_skew", "pupil_tepr_encoding_skew",
                          "pupil_tepr_delay_skew", "gaze_levy_alpha_pdf", "gaze_levy_alpha_pdf_x",
                          "gaze_levy_alpha_pdf_y", "gaze_levy_gamma_msd", "gaze_levy_alpha_dfa")},
    "pupil_tepr_encoding_sd": "au",
    **{f: "au" for f in ("pupil_tepr_encoding", "pupil_tepr_delay", "pupil_tepr_distractor")},
    **{f: "px" for f in ("gaze_dist_center_mean", "gaze_fix_stability_probe", "gaze_fix_stability_distractor")},
}

# chỉ số không có đơn vị: nói số đó là thang gì (bác sĩ hỏi "1.46 là 1.46 gì")
SCALE = {
    **{f: "memory score: 0 = guessing, higher = better" for f in ("behav_dprime", "behav_dprime_load_low",
                                                                     "behav_dprime_load_high")},
    **{f: "lopsidedness score: 0 = even, above 0 = a few turns far larger than the rest"
       for f in ("pupil_peak_probe_skew", "pupil_tepr_probe_skew", "pupil_tepr_encoding_skew", "pupil_tepr_delay_skew")},
    **{f: "eye-step index: lower = more sudden long jumps, higher = mostly small steps"
       for f in ("gaze_levy_alpha_pdf", "gaze_levy_alpha_pdf_x", "gaze_levy_alpha_pdf_y")},
    "gaze_levy_alpha_dfa": "path index: lower = more long jumps in the gaze path",
    "gaze_levy_gamma_msd": "drift index: about 1 = random wandering, higher = gaze moves away faster",
}

if FULL_COVERAGE:
    CLINICAL.update(LEVY_FIX_CLINICAL)
    DIRECTION.update(LEVY_FIX_DIR)
    CLINICAL.update(OBSERVE)
    DIRECTION.update(OBSERVE_DIR)
if CITE_NUMBERS:
    CLINICAL.update({f: (CLINICAL[f][0], u) for f, u in NUMBER_UNITS.items() if f in CLINICAL})


def num(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}"


def fmt_value(v: float, unit: str) -> Optional[str]:
    if v is None or not np.isfinite(v):
        return None
    out = {"pct": lambda: f"{100 * v:.0f}%", "cv": lambda: f"{100 * v:.0f}%", "ms": lambda: f"{v:.0f} ms",
           "idx": lambda: f"{v:.2f}", "au": lambda: f"{v:.0f} units", "px": lambda: f"{v:.0f} px", "score": lambda: f"{v:.0f}", "rate": lambda: f"{v:.1f} per minute",
           "rank": lambda: None}[unit]()
    if out and out.startswith("-") and float(re.match(r"-[\d.]+", out)[0].rstrip(".")) == 0:   # "-0 units" -> "0 units"
        out = out[1:]
    return out


def meaning_of(feature: str) -> Tuple[str, str]:
    if feature.startswith("behav_wisc_"):
        k = feature[len("behav_wisc_"):]
        return f"WISC {WISC_EN.get(k, k.replace('_', ' '))} score", "score"
    return CLINICAL.get(feature, (feature.replace("_", " "), "rank"))


def compare(v: float, ref: np.ndarray) -> Tuple[str, int, int]:
    """'lower than 16 of 17 control children'."""
    ref = ref[np.isfinite(ref)]
    n = len(ref)
    below, above = int((ref < v).sum()), int((ref > v).sum())
    if below >= above:
        return f"higher than {below} of {n} control children", below, n
    return f"lower than {above} of {n} control children", above, n


def strength(z: Optional[float], auc: Optional[float]) -> str:
    z = 0.0 if z is None else z
    sep = abs((auc if auc is not None else .5) - .5)
    if abs(z) >= 1.5 and sep >= .2:
        return "rõ"
    if abs(z) >= 1.0:
        return "vừa"
    return "nhẹ"


STRENGTH_EN = {"rõ": "strong", "vừa": "moderate", "nhẹ": "weak"}
LINK = {
    "higher_risk": "points in the direction that the reference data and the scoring model associate with ADHD (a group-level direction, not a statement about this child)",
    "lower_risk": "points in the direction that the reference data and the scoring model associate with control children (a group-level direction, not a statement about this child)",
    "unclear": "the reference data did not show a clear group direction for this measure",
    None: "the reference data did not show a clear group direction for this measure",
}


CHANNEL = {"behav_": "Behavioral", "gaze_": "Oculomotor", "pupil_": "Pupillometry"}


def _added_items(reports: List[SpecialistReport], row, train, seen: set, meanings: set = frozenset()) -> List[tuple]:
    """Đặc trưng Specialist không đưa lên Board nhưng lệch rõ khỏi Ctrl fold train: (|z|, kênh, đặc trưng, z, auc, chiều).
    Chiều ADHD tính trên fold train (AUC ADHD vs Ctrl), giống adhd_direction của Specialist; trẻ đang xét không ở đó."""
    from sklearn.metrics import roc_auc_score
    from .specialist import z_of
    ctrl = train[train.group == "Ctrl"]
    names = {r.agent_name for r in reports}
    out = []
    for feat in CLINICAL:
        ch = next((a for p, a in CHANNEL.items() if feat.startswith(p)), None)
        if (feat in seen or ch not in names or feat not in row.index or feat not in train or not np.isfinite(row[feat])
                or CLINICAL[feat][0] in meanings):      # cùng nghĩa với một mục đã có (vd rt_prev_cv ~ rt_cv)
            continue
        z = z_of(float(row[feat]), ctrl[feat].dropna().to_numpy())
        s_ = train[[feat, "label"]].dropna()
        if not np.isfinite(z) or s_.label.nunique() < 2:
            continue
        auc = float(roc_auc_score(s_.label, s_[feat]))
        pts = ("higher_risk" if (z > 0) == (auc > .5) else "lower_risk") if abs(auc - .5) >= ADD_AUC else None
        if (pts and abs(z) >= ADD_STRONG_Z) or abs(z) >= ADD_ANY_Z:
            out.append((abs(z), ch, feat, z, auc, pts))
    out, kept, seen_m = sorted(out, reverse=True), [], set(meanings)
    for x in out:
        if CLINICAL[x[2]][0] not in seen_m:
            kept.append(x)
            seen_m.add(CLINICAL[x[2]][0])
    # chỉ mục ánh nhìn thấy được trên product (không thêm mục đồng tử / hành vi / pha chấm thử / tranh gây nhiễu)
    return [x for x in kept if x[2].startswith(VISIBLE)]


def evidence_pack(reports: List[SpecialistReport], row, norms, train=None) -> List[EvidenceRef]:
    """Gói bằng chứng tất định: lấy đủ bằng chứng các Specialist đã đưa cho Board, dịch sang lời thường."""
    pack, seen = [], set()
    # chỉ bằng chứng mô hình THẬT SỰ dùng để chấm trẻ (đầu vào của mô hình trong fold train; pha Choi thêm ở _add_seq)
    # + mục ánh nhìn product vẽ ra cho bác sĩ (VISIBLE, độ phủ khuôn 23/10) dù mô hình không dùng
    from .specialist import model_input_columns
    used = {a: set(model_input_columns(train, a)) for a in ("Pupillometry", "Oculomotor", "Behavioral")} \
        if train is not None and "label" in train else None
    for r in reports:
        items = [(e.feature, e.contrast, e.adhd_auc, e.points_to, e.shap_stability, None) for e in r.top_evidence]
        items += [(f.metric, f.contrast, f.adhd_auc, f.points_to, None, f.n_trials) for f in r.localized_findings]
        if used is not None:
            items = [x for x in items if x[0] in used[r.agent_name] or x[0].startswith(VISIBLE)]
        _add(pack, seen, r.agent_name, items, row, norms)
        if r.seq_net_phases:
            _add_seq(pack, seen, r, row, norms, train)
    if FULL_COVERAGE and train is not None:
        from .specialist import feature_columns
        for _, ch, feat, z, auc, pts in _added_items(reports, row, train, seen, {e.meaning for e in pack}):
            if used is not None and feat not in used[ch] and not feat.startswith(VISIBLE):
                continue
            n0 = len(pack)
            _add(pack, seen, ch, [(feat, z, auc, pts, None, None)], row, norms)
            if len(pack) > n0:
                pack[-1] = pack[-1].model_copy(update={"added": True,
                                                       "in_model": feat in feature_columns(train, ch)})
    return pack


def _seq_consistent(feat: str, v: float, norms, train, fallback: bool, raises: bool) -> bool:
    """Chiều của CHÍNH con số in ra (trẻ vs trung vị Ctrl) có về phía mà mạng đẩy tới không (phía ADHD = phía trung vị
    ADHD của tập train so với Ctrl). Không có tập train thì dùng cờ tính sẵn (scripts/choi_explain_eval.py)."""
    if train is None or feat not in train or not np.isfinite(v):
        return fallback
    c = np.nanmedian(norms[feat].to_numpy(dtype=float))
    a = np.nanmedian(train.loc[train.group == "off-ADHD", feat].to_numpy(dtype=float))
    toward_adhd = np.sign(v - c) == np.sign(a - c)
    return bool(toward_adhd if raises else not toward_adhd)


def _add_seq(pack, seen, r: SpecialistReport, row, norms, train=None) -> None:
    """Tầng MÔ HÌNH cho các pha mạng chuỗi đồng tử dựa vào, gắn vào chỉ số tín hiệu của đúng pha đó.

    Chỉ số tra theo PHA (SEQ_SIGNAL_FEATURE), không theo tên đã lưu trong báo cáo. Chỉ số đã có trong gói (vd mức giãn
    lúc nhớ lại là bằng chứng RF) -> gắn thêm model_reliance vào CHÍNH mục đó, không tạo mục trùng; chưa có -> thêm
    mục mới với giá trị của trẻ vs Ctrl tham chiếu, chiều = chiều đóng góp của mạng."""
    from .specialist import z_of
    sig = pd.read_csv(SEQ_SIGNAL).set_index("subject") if Path(SEQ_SIGNAL).exists() else None
    for p in r.seq_net_phases:
        feat = SEQ_SIGNAL_FEATURE[p.phase]
        if feat in SEQ_NEW and sig is not None:      # pha chưa có chỉ số: thêm cột từ bảng tín hiệu theo pha
            col = f"pupil_phase_{p.phase}_all"
            if row.subject not in sig.index:
                continue
            row = pd.concat([row, pd.Series({feat: sig.loc[row.subject, col]})])
            norms = norms.assign(**{feat: norms.subject.map(sig[col])})
            if train is not None:
                train = train.assign(**{feat: train.subject.map(sig[col])})
        if feat not in row.index or feat not in norms:
            continue
        ok = _seq_consistent(feat, float(row[feat]), norms, train, p.signal_consistent, p.raises_risk)
        rel = f"about {100 * p.share:.0f}% of its contribution, {seq_direction(p)}; {seq_reason(p, ok)}"
        old = next((k for k, e in enumerate(pack) if e.feature == feat), None)
        if old is not None:
            pack[old] = pack[old].model_copy(update={"model_reliance": rel})
            continue
        z = z_of(float(row[feat]), norms[feat].dropna().to_numpy())
        auc = None   # chiều ADHD của chính chỉ số này trên tập train (trẻ đang xét không ở đó), như mục RF
        if train is not None and feat in train:
            from sklearn.metrics import roc_auc_score
            t_ = train[[feat, "label"]].dropna()
            auc = float(roc_auc_score(t_.label, t_[feat])) if t_.label.nunique() == 2 else None
        pts = ("higher_risk" if (z > 0) == (auc > .5) else "lower_risk") if auc is not None and abs(auc - .5) >= ADD_AUC else None
        n0 = len(pack)
        _add(pack, seen, r.agent_name, [(feat, z, auc, pts, None, None)], row, norms)
        if len(pack) > n0:
            pack[-1] = pack[-1].model_copy(update={"points_to": "higher_risk" if p.raises_risk else "lower_risk",
                                                   "model_reliance": rel})


def _add(pack, seen, agent, items, row, norms):
    """Dịch từng (đặc trưng, z, auc, chiều, độ ổn định SHAP, số trial) sang một mục EvidenceRef bằng lời thường."""
    for feat, z, auc, pts, stab, n_tr in items:
        if feat in seen or feat not in row.index:
            continue
        seen.add(feat)
        mean, unit = meaning_of(feat)
        if any(e.meaning == mean for e in pack):   # cùng đại lượng (vd behav_rt_prev_* = thời gian trả lời lệch 1 lượt)
            continue
        v = float(row[feat]) if np.isfinite(row[feat]) else np.nan
        ref = norms[feat].to_numpy(dtype=float) if feat in norms else np.array([])
        cmp_txt, _, _ = compare(v, ref) if np.isfinite(v) and len(ref) else ("—", 0, 0)
        child = fmt_value(v, unit)
        typ = None
        if child is not None and len(ref):
            lo, md, hi = np.nanpercentile(ref, [10, 50, 90])
            typ = f"{fmt_value(md, unit)} (most between {fmt_value(lo, unit)} and {fmt_value(hi, unit)})"
        rel = []
        if stab is not None and stab < .5:
            rel.append("the model is not stable on this measure")
        if n_tr is not None and n_tr < 30:
            rel.append(f"based on only {n_tr} turns")
        dlow, dhigh = DIRECTION.get(feat, ("lower than control children", "higher than control children"))
        finding = dhigh if cmp_txt.startswith("higher") else dlow
        pack.append(EvidenceRef(
            id=f"E{len(pack) + 1}", domain=DOMAIN[agent], meaning=mean, finding=finding, child=child,
            typical=child and typ, comparison=cmp_txt, link=LINK.get(pts, LINK[None]), strength=strength(z, auc),
            reliability="; ".join(rel) or "normal", n_trials=n_tr,
            feature=feat, z=None if z is None else round(float(z), 2),
            adhd_auc=None if auc is None else round(float(auc), 2), points_to=pts or "unclear"))
    return pack


def _net_opposes_numbers(e: EvidenceRef) -> bool:
    """Mục mạng chuỗi: nhãn points_to (chiều đóng góp của mạng) ngược chiều của CHÍNH số in ra (trẻ cao/thấp hơn Ctrl × dấu AUC train)."""
    if not e.model_reliance or e.points_to not in ("higher_risk", "lower_risk") or e.adhd_auc is None or e.comparison in ("—", None):
        return False
    by_numbers = "higher_risk" if e.comparison.startswith("higher") == (e.adhd_auc > .5) else "lower_risk"
    return by_numbers != e.points_to


def pack_table(pack: List[EvidenceRef]) -> str:
    rows = []
    for e in pack:
        val = f"child: {e.child}; control children: {e.typical}" if e.child else "rank only"
        if e.child and e.feature in SCALE:
            val += f" (scale: {SCALE[e.feature]})"
        rows.append(f"[{e.id}] {e.domain} | {e.meaning} | FINDING: {e.finding} | {val} | {e.comparison} | {e.link} | "
                    f"strength: {STRENGTH_EN[e.strength]} | reliability: {e.reliability}"
                    + (f" | PUPIL-PATTERN MODEL: {e.model_reliance}" if e.model_reliance else "")
                    + (" | NOTE: the child's own value lies on the opposite side of control children from what this group direction suggests; say that plainly"
                       if C6 and _net_opposes_numbers(e) else "")
                    + (" | OTHER OBSERVATION (not weighed by the board" + ("" if e.in_model else "; not a model input")
                       + ")" if e.added else ""))
    return "\n".join(rows)


SYSTEM_V4 = (
    "You write ADHD screening-support reports for CLINICIANS (paediatricians, child psychiatrists). Clinicians do not "
    "read statistics or model variable names; they want to know WHAT THE CHILD DID in the test, how that differs from "
    "children of the same age, how sure the system is, and what to check next. You do NOT diagnose and you must NOT "
    "change the conclusion. Use only the evidence pack. Write plain, natural English in short sentences — no academic "
    "or statistical jargon. Return JSON only."
)

SYSTEM_V51_PATCH = """

SCIENTIFIC CALIBRATION (higher priority than stylistic wording):
- Every evidence-pack item gives three things: what this child did in the task,
  how that compares with control children, and the "group direction": the
  direction that the reference data and the scoring model associate with this
  measurement (a group-level direction only, not a statement about this child). These are the only scientific statements you may make. An
  item is not, by itself, proof of an ADHD association in the wider population,
  a biomarker, a physiological or cognitive state, or a cause, and it does not
  say what is wrong with this child.
- For every item you cite, write a calibrated interpretation in plain words:
  (1) what the child did and how it differs from control children; (2) which
  direction the reference data and the scoring model associate with this
  measurement, copying the item's group direction wording; (3) how sure this is, using the item's strength and
  reliability, and its scope (one task, one visit, a reference group from this
  study; not established for this child). Keep it natural: vary the wording and
  do not repeat the same scope sentence for every item.
- Do not call a child, a measure or a curve "ADHD-like" or "typical-like", and
  do not call it a sign of ADHD, a biomarker or a known pattern.
- Do not infer arousal, mental effort, working memory, attention control, brain
  mechanism, causation or an individual clinical state from a task
  measurement. Name what the task measures instead.
- Do not turn a model contribution, score share, feature importance or curve
  shape into scientific or clinical relevance. Describe it only as how the
  system used the measurement, with the existing uncertainty wording.
- If the group direction is unclear, say that the reference data did not show a
  clear direction and that this report does not establish an association for
  that exact measure. Never say there is "no link".
- If the evidence is mixed, limited or not specific to one measure, keep that
  uncertainty; do not pick one direction.
- A sentence with an interpretation uses one exact E-code and one exact
  measurement. Write observations about several measures as separate
  sentences. Never infer a claim from citation order or a measure name.
"""

SYSTEM = SYSTEM_V4 + SYSTEM_V51_PATCH


AGREEMENT = {"high": "The three measurement channels (memory/responses, eye movements, pupil) agree.",
             "medium": "The three measurement channels mostly agree.",
             "low": "The three measurement channels do not fully agree."}


def board_text(board: BoardReport) -> str:
    """Toàn văn báo cáo Board-final (các mục như slide so sánh model), làm nguồn để ánh xạ 1-1."""
    iv = "\n".join(f"  - focus: {i.focus_area} | reason: {i.reason} | action: {i.suggested_action} | priority: {i.priority}"
                   for i in board.intervention_suggestions) or "  (none)"
    return (f"Integrated rationale: {board.integrated_rationale}\n"
            f"Converging evidence:\n" + "\n".join(f"  - {c}" for c in board.converging_evidence) + "\n"
            f"Conflicting evidence:\n" + "\n".join(f"  - {c}" for c in board.conflicting_evidence) + "\n"
            f"Intervention suggestions:\n{iv}\n"
            f"Uncertainty note: {board.uncertainty_note}\n"
            f"Recommendation: {board.recommendation}")


def _c6_lim() -> str:
    return ("other limitations the board listed. An item whose group direction supports the conclusion stays in converging_evidence even when its reliability is low: say so in the same sentence (e.g. \"... but the system is not stable on this measure\")"
            if C6 else "limitations the board listed (unstable measures, few turns)")


def _c6_notes() -> str:
    if not C6:
        return ""
    return ("\n- The board text above is background. If it lists an item under conflicting evidence but the pack's group direction says that item supports the conclusion, follow the pack."
            "\n- When the pack has a moderate or strong item supporting the conclusion, do not let weak items be the only support you cite in converging_evidence."
            "\n- Keep three situations apart, in plain words, and never mix them: (a) a measure that points the OPPOSITE way to the conclusion (say it points the other way); (b) a measure with NO CLEAR group direction (say the reference data did not show a clear direction, so it is not evidence either way); (c) a measure the system is LESS RELIABLE on (say it is not stable or rests on few turns). A flagged measure is still judged by its direction; an unclear measure is not an opposite one.")


def build_prompt(board: BoardReport, pack: List[EvidenceRef], wisc_context: str = "") -> str:
    level = {"high_risk": "HIGH RISK", "low_risk": "LOW RISK"}.get(board.final_risk_level, board.final_risk_level)
    return f"""{TASK}

FIXED CONCLUSION (copy, do not argue): {level}; system confidence {num(board.overall_confidence, 2)}; agreement {board.agreement_level}.

FULL REPORT OF THE MODEL BOARD (written for model developers — you must RE-EXPRESS EVERY SECTION for a clinician,
keeping its content and order, but replacing variable names, z-scores and SHAP talk with plain findings):
{board_text(board)}

EVIDENCE PACK (code | area | what it measures | FINDING in plain words | values | rank | group direction in the reference data | strength | reliability):
{pack_table(pack)}

HOW TO MAP EACH SECTION
- integrated_rationale -> "integrated_rationale": 3-5 plain sentences explaining WHY the conclusion was reached, citing
  codes, e.g. "... [E3][E7]". Keep the board's logic (which signs pushed risk up, which pushed it down, why the balance).
  WORDS ONLY: no numbers at all in integrated_rationale (the clinician sees every number under KEY FINDINGS), and do
  not talk about models, scores or shares — say what the child did and how it differs from control children, and how sure each cited item is. Still end each sentence
  with its hidden evidence codes [E#].
- converging_evidence -> "converging_evidence": signs that SUPPORT the conclusion. You MUST include every "strong" item
  pointing the same way as the conclusion. Prefer one area per item (copy one of the three area names as "domain"),
  1-2 sentences, grouping items of the same area and meaning.
- conflicting_evidence -> "conflicting_evidence": signs that do NOT support the conclusion (items whose group direction points the opposite way to the
  conclusion, or whose group direction is unclear), plus {_c6_lim()}. At most 5 items.
- intervention_suggestions -> "intervention_suggestions": keep the same suggestions and priorities, rewritten in plain
  words; the reason cites codes.
- uncertainty_note -> "uncertainty_note"; recommendation -> "recommendation".{_c6_notes()}
{_other_rule(pack)}
WRITING RULES
- Describe behaviour in the test using the FINDING and "what it measures" columns. Do NOT add details they do not
  state (e.g. do not say "said yes to new dots" if the measure is only "telling seen from new dots"; a "gap between
  fast and slow answers" does not mean "slow").
- End sentences that report a finding with their evidence codes, e.g. [E2] or [E2][E5]. Only use codes from the pack.
  The codes are HIDDEN tags for checking: they are deleted before the clinician reads the report. Every sentence must
  read completely without them — put the finding and its numbers in words, never refer to a code in words ("see E3",
  "items E1-E3"), and never let a code stand in for a description.
- The clinician reads the report in four parts: CLINICAL SUMMARY (integrated_rationale), KEY FINDINGS
  (converging_evidence), UNCERTAINTY & LIMITATIONS (conflicting_evidence + uncertainty_note), RECOMMENDED NEXT STEPS
  (recommendation + intervention_suggestions, each with its reason). Write plainly for a doctor, not academically: no
  model or brain-science jargon.
- Numbers: ONLY copy numbers that appear in the items the sentence cites (child value, control range, "x of y control
  children"), plus the confidence {num(board.overall_confidence, 2)}. Never compute new numbers. No z-scores,
  percentiles, AUC, SHAP, variable names (with _), and never the words Lévy, d', CV, feature.
- When an item has values ("child: …; control children: …"), WRITE BOTH the child's number and the control children's
  number. If the values have no unit and the item shows a "scale", name the scale with the numbers (e.g. "a memory
  score of 0.01, against 2.05 for control children"). Rank-only items: "higher than 16 of 18 control children" (or "all 18" only if the pack says 18 of 18).
{_numbers_rule()}- Write like a clinician's note, natural and warm, not like a table. Example sentences (codes made up):
  "The child had real trouble telling dots already seen from new ones: a score of 0.14, against 1.61 for control children [E7]."
  "Answer times swung a lot — 59% around the child's own average, while most control children stayed between 19% and 30% [E9]."
- The clinician does NOT see the models: in integrated_rationale, conflicting_evidence, uncertainty_note,
  recommendation and intervention_suggestions never mention "the model", "AI", "pupil-pattern model", scores,
  shares or "contribution", and never say "training sample" (say "the reference group"). Describe the
  child (e.g. "the pupil curve after answering differed from control children in the direction that was more common among control children in the reference data; the reason is unclear").
- Items marked PUPIL-PATTERN MODEL come from a second pupil model that reads the whole pupil curve of each turn. In
  converging_evidence (only there) say
  which part of the turn it relies on and its share (e.g. "the pupil-pattern model relied mostly on how the pupil
  changed while the child memorised the dots, about 36% of its contribution [E4]"), give the pupil numbers, and copy
  the end of that note honestly: the direction is relative to control children ("pushing the score toward ADHD more /
  less than in control children"); the reason is either the average pupil level, or "the curve shape fits: ..." (copy
  the plain description and its "x of y control children"), or neither — if neither, say the reason is unclear. Never
  present the share or the shape as a cause of ADHD, and never say the pupil-pattern model "found" or "detected" it.
- Do not diagnose: use "the screening result suggests …" for the conclusion only; for a measure say what it showed and which way it pointed in the reference data; use "needs further assessment". English only.

Return JSON with exactly these keys:
{{
 "integrated_rationale": "3-5 sentences",
 "converging_evidence": [{{"domain": "{'" | "'.join(DOMAIN.values())}", "text": "1-2 sentences ending with [E#]"}}],
 "conflicting_evidence": ["1 sentence, ending with [E#] when it is a finding"],
 "intervention_suggestions": [{{"focus_area": "...", "reason": "... [E#]", "suggested_action": "...", "priority": "high|medium|low"}}],
 "uncertainty_note": "1-2 sentences",
 "recommendation": "1 sentence"{_other_key(pack)}
}}"""


def _numbers_rule() -> str:
    if not CITE_NUMBERS:
        return ""
    return ("- NUMBERS ARE REQUIRED (except in integrated_rationale, which has none), so the clinician can trust each "
            "statement: keep the plain-words explanation, then back EVERY evidence code you cite with its numbers in the same sentence — the child's value and the control "
            "children's typical value (e.g. \"pupil size at rest 7480 units, against 5521 for control children\"); add "
            "the rank (\"higher than 18 of 18 control children\") when it shows how unusual the child is, and use the "
            "rank alone only for items without values. When one sentence groups several codes, give each its numbers "
            "briefly, e.g. \"(1.04 vs 0.67) [E1] ... (2.51 vs -0.10) [E2]\". Pupil sizes are in the eye tracker's "
            "units — write \"units\", never mm. Keep numbers COMPACT so the report stays short: only the child's "
            "value vs the control children's typical value (the first number) — do NOT copy the \"most between … and "
            "…\" ranges; call the control value \"typical\", never \"mean\" or \"average\".\n")


def _missing_numbers(t: str, P: Dict[str, EvidenceRef], lenient: bool = False) -> List[str]:
    """Mã được dẫn mà câu chứa nó không có số nào của chính mục đó.

    lenient: câu nêu tỉ trọng mạng chuỗi của mục (số trong model_reliance), hoặc mục đã có số ở câu TRƯỚC trong cùng
    đoạn, cũng tính là có số — dùng để kiểm bản đã dọn lặp (_tidy_report), không dùng trong vòng sửa của LLM."""
    out, done = [], set()
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", t):
        have = _nums(sent)
        for i in CITE.findall(sent):
            e = P.get(i)
            if not e:
                continue
            own = [e.child, e.typical, e.comparison] + ([e.model_reliance] if lenient else [])
            if have & _nums(" ".join(filter(None, own))) or (lenient and i in done):
                done.add(i)
            else:
                out.append(i)
    return out


def _with_numbers(t: str, P: Dict[str, EvidenceRef]) -> str:
    """Chèn số của từng mã còn thiếu ngay trước mã đó (giữ nguyên lời LLM)."""
    miss = set(_missing_numbers(t, P))
    def add(m):
        e = P.get(m.group(1))
        if m.group(1) not in miss or not e:
            return m.group(0)
        val = (f"child {e.child} vs {e.typical.split(' (')[0]} in control children" if e.child and e.typical
               else e.comparison)
        return f" ({val}) [{m.group(1)}]"
    return re.sub(r"\s*\[(E\d+)\]", add, t)


INJECTED = re.compile(r"\s*\(child (-?\d+(?:\.\d+)?)[^()]*? vs [^()]*? in control children\)")


def _tidy_text(t: str) -> str:
    """Bỏ lặp trong MỘT đoạn (giữ lời LLM): (1) cụm '(child X vs Y in control children)' do _with_numbers chèn ở vòng
    sửa mà giá trị X của trẻ đã có ở chỗ khác trong đoạn (trẻ 21: cùng số in hai, ba lần); (2) một mã dẫn hai lần trong
    CÙNG câu -> giữ lần cuối (trẻ 10: '[E7][E8]; the pupil-pattern model ... [E7][E8]')."""
    while True:
        for m in INJECTED.finditer(t):
            rest = t[:m.start()] + t[m.end():]
            if re.search(r"(?<![\d.])" + re.escape(m.group(1).lstrip("-")) + r"(?![\d.])", CITE.sub("", rest)):
                t = rest
                break
        else:
            break
    out = []
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", t):
        ids = CITE.findall(sent)
        for i in dict.fromkeys(ids):
            if ids.count(i) > 1:
                sent = re.sub(r"\s*\[" + i + r"\]", "", sent, count=ids.count(i) - 1)
        out.append(sent)
    return re.sub(r"\s+([.,;])", r"\1", " ".join(out))


def _tidy_report(rep: Dict[str, Any]) -> Dict[str, Any]:
    f = _tidy_text
    return {**rep, "converging_evidence": [{**o, "text": f(o.get("text", ""))} if isinstance(o, dict) else o
                                           for o in rep.get("converging_evidence", [])],
            "conflicting_evidence": [f(t) if isinstance(t, str) else t for t in rep.get("conflicting_evidence", [])],
            "other_observations": [{**o, "text": f(o.get("text", ""))} if isinstance(o, dict) else o
                                   for o in rep.get("other_observations", []) or []]}


_V = r"(-?\d+(?:\.\d+)?%?(?: units| px| pixels| ms)?)"
COMPACT = [   # "7480 units against 5515 units for control children, higher than 18 of 18 control children"
    (re.compile(_V + r" (?:against|compared with|versus|vs\.?) " + _V + r" (?:for|in) (?:the )?control children"
                r"(?:,| and|;)? (higher|lower) than (all \d+|\d+ of \d+) control children"), r"\1 vs typical \2 (\3 than \4 controls)"),
    (re.compile(_V + r" (?:against|compared with|versus) " + _V + r" (?:for|in) (?:the )?control children"), r"\1 vs typical \2"),
    (re.compile(r"\bpixels\b"), "px"),
]


def compact_numbers(t: str) -> str:
    """Định dạng số gọn, thống nhất (chỉ đổi cách viết số, giữ lời LLM): 'A vs typical B (higher than x of y controls)'."""
    for pat, rep_ in COMPACT:
        t = pat.sub(rep_, t)
    return t


def _compact_report(rep: Dict[str, Any]) -> Dict[str, Any]:
    f = compact_numbers
    return {**rep, "integrated_rationale": f(str(rep.get("integrated_rationale", ""))),
            "converging_evidence": [{**o, "text": f(o.get("text", ""))} if isinstance(o, dict) else o
                                    for o in rep.get("converging_evidence", [])],
            "conflicting_evidence": [f(t) if isinstance(t, str) else t for t in rep.get("conflicting_evidence", [])],
            "other_observations": [{**o, "text": f(o.get("text", ""))} if isinstance(o, dict) else o
                                   for o in rep.get("other_observations", []) or []],
            "intervention_suggestions": [{**i, "reason": f(str(i.get("reason", "")))} if isinstance(i, dict) else i
                                         for i in rep.get("intervention_suggestions", [])]}


def _other_rule(pack: List[EvidenceRef]) -> str:
    ids = [e.id for e in pack if e.added]
    base = [e.id for e in pack if not e.added]
    same = {e.id for e in pack if not e.added}
    eye = [e.id for e in pack if not e.added and e.feature.startswith(VISIBLE)]
    pupil = [e.id for e in pack if not e.added and e.feature.startswith("pupil_")] if CITE_NUMBERS else []
    cover = (f"- BE SHORT: the whole report must stay under {MAX_WORDS} words — a clinician reads it in one minute. One "
             "idea per sentence, group related signs, do not repeat the same number twice.\n"
             f"- EYE MOVEMENTS: mention every eye-movement item ({', '.join(eye) or 'none'}) — they are shown to the "
             "clinician on the gaze picture — but GROUP them: at most 2 sentences in total, described by what the eyes "
             "did (steady or drifting on the dot, shifts side to side / up and down), each sentence ending with its "
             "codes, e.g. [E7][E8][E10]. Items supporting the conclusion go in converging_evidence; items against it or "
             "with an unclear group direction go in conflicting_evidence. Never write the word 'features'.\n"
             + (f"- PUPIL: every pupil item ({', '.join(pupil)}) is shown to the clinician on the pupil chart — each must "
                "appear in converging_evidence or conflicting_evidence (mentioning it only in integrated_rationale is "
                "NOT enough). The same holds for every eye-movement item.\n" if pupil else "")
             ) if FULL_COVERAGE and eye else ""
    if not ids:
        return cover
    return cover + (f"- OTHER OBSERVATION items ({', '.join(ids)}) were seen in the test data but were NOT weighed by the board. "
            "Put ALL of them in ONE \"other_observations\" item of 1-2 short sentences (codes at the end). Do NOT cite "
            "them anywhere else and do not say they changed the conclusion.\n")


def _other_key(pack: List[EvidenceRef]) -> str:
    if not any(e.added for e in pack):
        return ""
    return (',\n "other_observations": [{"domain": "' + '" | "'.join(DOMAIN.values())
            + '", "text": "1-2 sentences ending with [E#]"}]')


KEYS = ("integrated_rationale", "converging_evidence", "conflicting_evidence", "intervention_suggestions",
        "uncertainty_note", "recommendation", "other_observations")


def normalize_keys(rep: Any) -> Optional[Dict[str, Any]]:
    """Một số model trả tên khoá hỏng (vd ': 2-3 sentences…'): khớp lại theo tên gần đúng."""
    if not isinstance(rep, dict):
        return None
    out = {}
    for k, v in rep.items():
        kk = re.sub(r"[^a-z_]", "", str(k).lower().replace(" ", "_"))
        hit = next((key for key in KEYS if kk and (key in kk or kk in key)), None)
        if hit and hit not in out:
            out[hit] = v
    return out if "converging_evidence" in out else rep


NUM = re.compile(r"\d+(?:[.,]\d+)?")
CITE = re.compile(r"\[(E\d+)\]")


def _nums(text: str) -> set:
    return {n.replace(",", ".") for n in NUM.findall(CITE.sub("", text))}


def _allowed(ids: List[str], pack: Dict[str, EvidenceRef]) -> set:
    """Số được phép: của các bằng chứng câu đó dẫn; câu không dẫn mã nào thì mọi số trong gói + cỡ mẫu."""
    out = set(TASK_NUMBERS)
    if not ids:
        ids = list(pack)
        out |= COHORT_NUMBERS
    for i in ids:
        e = pack.get(i)
        if e:
            out |= _nums(" ".join(filter(None, [e.child, e.typical, e.comparison, str(e.n_trials or ""),
                                                e.model_reliance])))
    return out


def style_warnings(rep: Dict[str, Any], pack: List[EvidenceRef]) -> List[str]:
    """Quy tắc TRÌNH BÀY (không chặn): mỗi mục một lĩnh vực, tối đa 2 câu / 3 mã."""
    P = {e.id: e for e in pack}
    out = []
    for o in [o for o in rep.get("converging_evidence", []) if isinstance(o, dict)]:
        t = o.get("text", "")
        if len(CITE.findall(t)) > 3 or len([x for x in re.split(r"(?<=[.;!?])\s+", t) if x.strip()]) > 2:
            out.append(f"converging_evidence: item long (>2 sentences or >3 codes): “{t[:80]}”")
        dom_ids = {P[i].domain for i in CITE.findall(t) if i in P}
        if len(dom_ids) > 1:
            out.append(f"converging_evidence: one item mixes areas {sorted(dom_ids)}: “{t[:80]}”")
    return out


UP = r"\b(more|larger|bigger|faster|higher|greater|stronger|swing more|uneven|odd)\b"
DOWN = r"\b(fewer|less|smaller|slower|slowly|lower|weaker|steadier|more even|barely)\b"   # "more slowly" -> cả hai -> bỏ qua
RANK = r"\b(higher|lower) than (all )?\d+( of \d+)?\b|\b(higher|lower) than (any|every|most|all|many)\b"
# cụm nói về MÔ HÌNH đồng tử (chiều so với trẻ Ctrl, lý do theo hình dạng) — không phải chiều của số đo
MODEL_DIR = re.compile("|".join([r"(toward )?adhd (more|less) than in control children",   # mệnh đề bị cắt tại chữ hoa "ADHD"
                                 *[re.escape(t) for t in SEQ_SHAPE_TEXT.values()]]))


def direction_errors(text: str, P: Dict[str, EvidenceRef]) -> List[str]:
    """Câu dẫn mã có kết quả 'more…' mà viết 'fewer…' (hoặc ngược lại) -> sai chiều. Bỏ qua cụm xếp hạng 'x of y'."""
    out = []
    for clause in re.split(r"(?<=\])[^\[]*?(?=[A-Z]|$)|(?<=\.)\s+", text):
        ids = [i for i in CITE.findall(clause) if i in P]
        if len(ids) != 1:
            continue
        f = P[ids[0]].finding.lower()
        body = re.sub(RANK, "", MODEL_DIR.sub("", CITE.sub("", clause).lower()))
        f_up, f_dn = bool(re.search(UP, f)), bool(re.search(DOWN, f))
        if f_up == f_dn:
            continue
        if f_up and re.search(DOWN, body) and not re.search(UP, body):
            out.append(f"direction: [{ids[0]}] means “{P[ids[0]].finding}”, but the sentence says the opposite: “{clause.strip()[:90]}”")
        if f_dn and re.search(UP, body) and not re.search(DOWN, body):
            out.append(f"direction: [{ids[0]}] means “{P[ids[0]].finding}”, but the sentence says the opposite: “{clause.strip()[:90]}”")
    return out


def _check_report_strict(rep: Dict[str, Any], pack: List[EvidenceRef], level: str = "", extra: frozenset = frozenset(),
                 lenient: bool = False) -> List[str]:
    """Lỗi về ĐỘ ĐÚNG của bản báo cáo so với gói bằng chứng (tiếng Anh để gửi lại LLM). Rỗng = đạt."""
    P = {e.id: e for e in pack}
    errs = []
    obs = [o for o in rep.get("converging_evidence", []) if isinstance(o, dict)]
    ivs = [i for i in rep.get("intervention_suggestions", []) if isinstance(i, dict)]
    for i in rep.get("intervention_suggestions", []) or []:   # c6 (P10): phần tử không phải đối tượng bị lọc im lặng ở trên
        if not isinstance(i, dict):
            errs.append(f"intervention_suggestions: not an object: “{str(i)[:60]}”")
    texts = [("integrated_rationale", rep.get("integrated_rationale", ""))]
    texts += [("converging_evidence", o.get("text", "")) for o in obs]
    texts += [("conflicting_evidence", t) for t in rep.get("conflicting_evidence", [])]
    texts += [("intervention_suggestions", " ".join(str(i.get(k, "")) for k in ("focus_area", "reason", "suggested_action")))
              for i in ivs]
    texts += [("uncertainty_note", rep.get("uncertainty_note", "")), ("recommendation", rep.get("recommendation", ""))]
    other = [o for o in rep.get("other_observations", []) or [] if isinstance(o, dict)]
    texts += [("other_observations", o.get("text", "")) for o in other]
    added = {e.id for e in pack if e.added}
    if FULL_COVERAGE:   # phủ đủ phần ánh nhìn thấy được trên product, và GỌN
        cited_all = {i for part, t in texts if isinstance(t, str)
                     and not (CITE_NUMBERS and part == "integrated_rationale") for i in CITE.findall(t)}
        # mục không có dữ liệu (trẻ thiếu ánh mắt: so sánh "—") không bắt buộc — không có số nào để nêu
        left = [e.id for e in pack if not e.added and e.feature.startswith(REQUIRED) and e.id not in cited_all
                and e.comparison != "—"]
        if left and CITE_NUMBERS:
            errs.append(f"coverage: every eye-movement and pupil item must appear in converging_evidence or "
                        f"conflicting_evidence (the rationale alone is not enough); missing {left}")
        elif left:
            errs.append(f"coverage: every eye-movement item must be mentioned at least once (integrated_rationale, "
                        f"converging_evidence or conflicting_evidence); missing {left}")
        words = " ".join(CITE.sub("", t) for _, t in texts if isinstance(t, str)).split()
        if CITE_NUMBERS:   # số liệu được yêu cầu thêm — không tính vào độ dài lời văn (bỏ token có chữ số và "vs")
            words = [w for w in words if not re.search(r"\d", w) and w.strip("(),.;") not in ("vs", "units", "px", "ms")]
        n_words = len(words)
        if n_words > MAX_WORDS * 1.25:   # mục tiêu MAX_WORDS trong prompt; chỉ chặn khi vượt hẳn
            errs.append(f"length: the report has {n_words} words; keep it under {MAX_WORDS} — clinicians must read it "
                        f"quickly. Group related signs in one sentence, one sentence per idea"
                        + (", numbers only as '(child vs typical)' without ranges." if CITE_NUMBERS else ", do not repeat numbers."))
    if added:
        in_other = {i for o in other for i in CITE.findall(o.get("text", ""))}
        all_other = [i for o in other for i in CITE.findall(o.get("text", ""))]
        dup = sorted({i for i in all_other if all_other.count(i) > 1})
        if dup:   # trẻ 3: LLM viết mỗi mục hai lần (lời mình + chép nguyên bảng bằng chứng)
            errs.append(f"other_observations: each OTHER OBSERVATION item must be described ONCE, in plain words; "
                        f"repeated {dup}. Do not copy the evidence table.")
        if added - in_other:
            errs.append(f"other_observations: every OTHER OBSERVATION item must appear there, missing {sorted(added - in_other)}")
        for part, t in texts:
            if part != "other_observations" and isinstance(t, str) and added & set(CITE.findall(t)):
                errs.append(f"{part}: cites OTHER OBSERVATION items {sorted(added & set(CITE.findall(t)))} — they belong "
                            f"only in other_observations")
    if CITE_NUMBERS:
        for part, t in texts:
            if part in ("converging_evidence", "conflicting_evidence", "other_observations") and isinstance(t, str):
                miss = _missing_numbers(t, P, lenient)
                if miss:
                    errs.append(f"{part}: no numbers for {sorted(set(miss))} — add the child's value vs the control "
                                f"children's value (or the rank 'x of y control children') before the code: “{t[:80]}”")
    # không lặp: một bằng chứng chỉ ở MỘT phần (ủng hộ HOẶC mâu thuẫn) và một lần trong phần đó
    conv_ids = [i for o in obs for i in dict.fromkeys(CITE.findall(o.get("text", "")))]
    conf_ids = [i for t in rep.get("conflicting_evidence", []) if isinstance(t, str) for i in dict.fromkeys(CITE.findall(t))]
    both = sorted(set(conv_ids) & set(conf_ids))
    if both:
        errs.append(f"duplicate: {both} appear in BOTH converging_evidence and conflicting_evidence — keep each item in "
                    f"one section only")
    rep_ids = sorted({i for i in conv_ids if conv_ids.count(i) > 1} | {i for i in conf_ids if conf_ids.count(i) > 1})
    if rep_ids:
        errs.append(f"duplicate: {rep_ids} are described more than once — describe each item once")
    seq_ids = [e.id for e in pack if e.model_reliance and not e.added]
    if seq_ids:
        in_sections = {i for part, t in texts if isinstance(t, str) and part in ("converging_evidence", "conflicting_evidence")
                       for i in CITE.findall(t)}
        if set(seq_ids) - in_sections:
            errs.append(f"coverage: every PUPIL-PATTERN MODEL item must appear in converging_evidence (if it points the "
                        f"same way as the conclusion) or conflicting_evidence; missing {sorted(set(seq_ids) - in_sections)}")
    if not obs:
        errs.append("missing converging_evidence")
    if not CITE.search(str(rep.get("integrated_rationale", ""))):
        errs.append("integrated_rationale must cite evidence codes")
    for part, t in texts:   # phần bác sĩ đọc (agents/clinical_view): không nói về mô hình
        if part in DOCTOR_PARTS and isinstance(t, str) and (m := MODEL_TALK.search(CITE.sub("", t))):
            errs.append(f"{part}: the clinician does not see the models — remove “{m.group(0)}” and describe the "
                        f"child instead: “{t[:80]}”")
    if CITE_NUMBERS:   # tóm tắt chỉ lời, số đã có ở KEY FINDINGS
        n = sorted(_nums(CITE.sub("", str(rep.get("integrated_rationale", "")))) - set(extra) - set(TASK_NUMBERS))
        if n:
            errs.append(f"integrated_rationale: words only — remove the numbers {n}; they are shown under KEY FINDINGS")
    if len(rep.get("conflicting_evidence", [])) > 5:
        errs.append("conflicting_evidence: at most 5 items")
    for i in ivs:
        if i.get("priority") not in ("high", "medium", "low"):
            errs.append(f"intervention_suggestions: priority must be high|medium|low, not “{i.get('priority')}”")
    same = {"high_risk": "higher_risk", "low_risk": "lower_risk"}.get(level)
    for o in obs:
        ids = CITE.findall(o.get("text", ""))
        if same and ids and any(e.points_to == same and not e.added for e in pack) and not any(P[i].points_to == same for i in ids if i in P):
            errs.append(f"converging_evidence: cites no evidence supporting the conclusion: “{o.get('text', '')[:80]}”")
    for t in rep.get("conflicting_evidence", []):
        bad = [i for i in CITE.findall(t if isinstance(t, str) else "") if i in P and P[i].points_to == same]
        if bad:
            errs.append(f"conflicting_evidence: {bad} SUPPORT the conclusion, they are not conflicting evidence")
    if C6:
        for o in obs:   # (1) mục ủng hộ có cờ ở converging: nêu cờ bằng lời
            ids_o = [i for i in CITE.findall(o.get("text", "")) if i in P]
            flagged = [i for i in ids_o if P[i].points_to == same and not P[i].added and P[i].reliability != "normal"]
            if flagged and not CAUTION.search(CITE.sub("", o.get("text", ""))):
                errs.append(f"converging_evidence: {flagged} are flagged ({P[flagged[0]].reliability}) — say so in the same sentence "
                            f"(e.g. 'but the system is not stable on this measure'): “{o.get('text', '')[:80]}”")
        # (5) mục nhẹ không là bằng chứng ủng hộ duy nhất — chỉ khi pack CÓ mục ủng hộ không nhẹ
        cs = {i for o in obs for i in CITE.findall(o.get("text", "")) if i in P and P[i].points_to == same and not P[i].added}
        if same and cs and all(P[i].strength == "nhẹ" for i in cs) and any(e.points_to == same and not e.added and e.strength != "nhẹ" for e in pack):
            errs.append("converging_evidence: only weak items support the conclusion; also cite a moderate or strong supporting item")
    doms = set(DOMAIN.values())
    for o in obs:
        if o.get("domain") not in doms:
            errs.append(f"converging_evidence: domain must be exactly one of {sorted(doms)}, not “{o.get('domain')}”")
    cited_obs = {i for o in obs for i in CITE.findall(o.get("text", ""))}
    miss = [e.id for e in pack if e.strength == "rõ" and e.points_to == same and e.id not in cited_obs and not e.added]
    if miss:
        errs.append(f"converging_evidence: strong evidence not mentioned {miss}")
    for part, t in texts:
        if not isinstance(t, str):
            errs.append(f"{part}: not a string")
            continue
        ids = CITE.findall(t)
        for i in ids:
            if i not in P:
                errs.append(f"{part}: cites a code not in the pack [{i}]")
        if part == "converging_evidence" and not ids:
            errs.append(f"converging_evidence: sentence cites no evidence: “{t[:80]}”")
        errs += direction_errors(t, P)
        m = re.search(NON_ENGLISH, t)
        if m:
            errs.append(f"{part}: non-English text “{m.group(0)}”")
        m = re.search(r"\b(\w+) \1\b", t, re.I)
        if m:
            errs.append(f"{part}: repeated word “{m.group(0)}”")
        for pat in JARGON:
            m = re.search(pat, CITE.sub("", t), re.I if pat.startswith(r"\bfeature") else 0)
            if m:
                errs.append(f"{part}: model jargon “{m.group(0)}” in “{t[:80]}”")
        bad = _nums(t) - _allowed(ids, P) - set(extra)
        if bad:
            errs.append(f"{part}: numbers not found in the cited evidence {sorted(bad)} in “{t[:80]}”")
    return errs


# --- c5 (khai trước e968c4a2 §2): nới các họ lỗi HÌNH THỨC có tham số; mặc định rỗng ≡ cũ ---------------------------------
# MASADHD_CHECK_RELAX="LEN,DUP,NUMREQ,COV,STYLE,SUPPORTFLAG" (tập con). Nhóm đúng/trung thành và lược đồ KHÔNG nới được, trừ SUPPORTFLAG:
# SUPPORTFLAG = lỗi "conflicting_evidence … SUPPORT the conclusion" được bỏ NẾU mọi mục bị nêu đều mang cờ độ tin cậy (reliability != "normal":
# "not stable"/"only N turns") — khớp lời dặn của prompt "limitations (unstable measures, few turns) → conflicting".
_FAMILIES = [
    ("LEN", r"^length:"),
    ("DUP", r"^duplicate:|each OTHER OBSERVATION item must be described ONCE"),
    ("NUMREQ", r": no numbers for "),
    ("COV", r"^coverage:|every OTHER OBSERVATION item must appear|converging_evidence: strong evidence not mentioned"),
    ("STYLE", r": repeated word |integrated_rationale: words only|conflicting_evidence: at most 5 items"),
]
RELAX = frozenset(f for f in os.environ.get("MASADHD_CHECK_RELAX", "").replace(" ", "").split(",") if f)
_VALID = {f for f, _ in _FAMILIES} | {"SUPPORTFLAG"}
assert RELAX <= _VALID, f"MASADHD_CHECK_RELAX: họ không hợp lệ {sorted(RELAX - _VALID)}"


def error_family(e: str) -> str:
    for f, rx in _FAMILIES:
        if re.search(rx, e):
            return f
    return ""   # nhóm giữ nguyên (đúng/trung thành, lược đồ)


def check_report(rep: Dict[str, Any], pack: List[EvidenceRef], level: str = "", extra: frozenset = frozenset(),
                 lenient: bool = False) -> List[str]:
    errs = _check_report_strict(rep, pack, level, extra, lenient)
    if not RELAX:
        return errs
    P = {e.id: e for e in pack}

    def keep(e: str) -> bool:
        if error_family(e) in RELAX:
            return False
        if "SUPPORTFLAG" in RELAX and " SUPPORT the conclusion" in e:
            ids = re.findall(r"E\d+", e.split(" SUPPORT the conclusion")[0])
            if ids and all(i in P and P[i].reliability != "normal" for i in ids):
                return False
        return True
    return [e for e in errs if keep(e)]


def _say(e: EvidenceRef) -> str:
    if e.model_reliance:
        return _say_seq(e)
    if CITE_NUMBERS and e.child and e.typical:
        cmp_ = e.comparison.replace(" control children", " controls")
        return f"{e.finding[0].upper() + e.finding[1:]}: {e.child} vs typical {e.typical.split(' (')[0]} ({cmp_}) [{e.id}]."
    val = f": child {e.child}, control children {e.typical}" if e.child else ""
    return f"{e.finding[0].upper() + e.finding[1:]} — {e.comparison}{val} [{e.id}]."


def _say_seq(e: EvidenceRef) -> str:
    """Câu cho mục có tầng mô hình: tín hiệu thật (số của trẻ vs Ctrl) + mạng chuỗi dựa vào pha này bao nhiêu."""
    head, why = e.model_reliance.split("; ", 1)
    val = f"{e.child} vs typical {(e.typical or '').split(' (')[0]}" if e.child else e.comparison
    return (f"{e.finding[0].upper() + e.finding[1:]} ({val}); the pupil-pattern model relied on this part of the turn "
            f"({head}), and {why} [{e.id}].")


def _say_seq_plain(e: EvidenceRef) -> str:
    """Như _say_seq nhưng không nói về mô hình / tỉ trọng — dùng cho phần bác sĩ đọc (conflicting_evidence)."""
    head, why = e.model_reliance.split("; ", 1)
    val = f"{e.child} vs typical {(e.typical or '').split(' (')[0]}" if e.child else e.comparison
    like = "more" if "toward ADHD more" in head else "less"
    way = ("toward the ADHD group in our reference data and model" if like == "more"
           else "toward the control group in our reference data and model")
    why = ("the reason is unclear" if why.startswith("neither") else
           why[len("the curve shape fits: "):] if why.startswith("the curve shape fits: ") else why)
    return (f"{e.finding[0].upper() + e.finding[1:]} ({val}); the pupil curve in this part of the turn differed from "
            f"control children, leaning {way}, and {why} [{e.id}].")


def fix_structure(rep: Dict[str, Any], pack: List[EvidenceRef], level: str) -> Tuple[Dict[str, Any], List[str]]:
    """MASADHD_FULL_COVERAGE: sửa tất định CHỖ ĐẶT câu, giữ nguyên lời LLM — (1) câu 'converging' không dẫn bằng chứng
    ủng hộ kết luận -> chuyển sang 'conflicting'; (2) câu dẫn mục bổ sung ở ngoài 'other_observations' -> chuyển vào đó;
    (3) mục chưa được nêu -> thêm một câu khuôn mẫu vào đúng mục. Trả (báo cáo, danh sách việc đã làm)."""
    P = {e.id: e for e in pack}
    same = {"high_risk": "higher_risk", "low_risk": "lower_risk"}.get(level)
    added = {e.id for e in pack if e.added}
    rep = {**rep, "converging_evidence": list(rep.get("converging_evidence", [])),
           "conflicting_evidence": list(rep.get("conflicting_evidence", [])),
           "other_observations": list(rep.get("other_observations", []) or [])}
    done = []
    if CITE_NUMBERS:   # tóm tắt chỉ lời: bỏ cụm số trong ngoặc "(0.01 vs 2.05, lower than 17 of 17)"
        r0 = str(rep.get("integrated_rationale", ""))
        r1 = re.sub(r"\s*\([^()]*\d[^()]*\)", "", r0)
        if r1 != r0:
            rep["integrated_rationale"] = r1; done.append("rationale numbers dropped")
    conv = []
    for o in rep["converging_evidence"]:
        ids = [i for i in CITE.findall(o.get("text", "")) if i in P] if isinstance(o, dict) else []
        if ids and set(ids) <= added:
            rep["other_observations"].append(o); done.append(f"moved to other_observations: {ids}")
        elif ids and not any(P[i].points_to == same for i in ids):
            rep["conflicting_evidence"].append(o.get("text", "")); done.append(f"moved to conflicting: {ids}")
        else:
            conv.append(o)
    rep["converging_evidence"] = conv
    conf = []
    # tách câu: một mục "conflicting" hay gộp nhiều câu, có câu ủng hộ kết luận lẫn vào (trẻ 30, Nemotron-3.5)
    rep["conflicting_evidence"] = [t if isinstance(t, str) else (str(t.get("text", "")) if isinstance(t, dict) else str(t))
                                   for t in rep["conflicting_evidence"]]   # c6 (7): phần tử không phải chuỗi gây TypeError ở " ".join
    pieces = [x for t in rep["conflicting_evidence"]
              for x in (re.split(r"(?<=[.!?])\s+(?=[A-Z])", t) if isinstance(t, str) and len(set(CITE.findall(t))) > 1 else [t])]
    for t in pieces:
        ids = set(CITE.findall(t)) if isinstance(t, str) else set()
        if ids and ids <= added:
            rep["other_observations"].append({"domain": P[sorted(ids)[0]].domain, "text": t}); done.append(f"moved {sorted(ids)}")
        elif ids and same and all(P[i].points_to == same for i in ids if i in P) and not ids & added:
            # câu "conflicting" mà mọi mã đều ủng hộ kết luận -> chỗ đúng là converging
            rep["converging_evidence"].append({"domain": P[sorted(ids)[0]].domain, "text": t}); done.append(f"to converging {sorted(ids)}")
        else:
            if ids & added:   # câu lẫn mã mục bổ sung: bỏ mã đó khỏi câu (mục bổ sung được nêu ở other_observations)
                t = re.sub(r"\s*\[(" + "|".join(sorted(ids & added)) + r")\]", "", t)
                t = re.sub(r"\s+([.,;])", r"\1", t); done.append(f"strip {sorted(ids & added)}")
            conf.append(t)
    if len(conf) > 5:   # trần 5 mục: gộp phần dư vào mục cuối
        conf = conf[:4] + [" ".join(conf[4:])]; done.append("merged conflicting")
    rep["conflicting_evidence"] = conf
    # câu bác sĩ đọc mà vẫn nói về mô hình (thường là mục mạng chuỗi chép nguyên "about 36% of its contribution") ->
    # thay bằng câu tất định lời thường của chính các mục câu đó dẫn
    for k, t in enumerate(conf):
        ids = [i for i in dict.fromkeys(CITE.findall(t)) if i in P]
        if ids and MODEL_TALK.search(CITE.sub("", t)) and any(P[i].model_reliance for i in ids):
            conf[k] = " ".join(_say_seq_plain(P[i]) if P[i].model_reliance else _say(P[i]) for i in ids)
            done.append(f"model talk replaced {ids}")
    # bỏ câu lặp trong other_observations: câu chỉ dẫn những mã ĐÃ được nêu ở câu trước thì bỏ (giữ lời LLM còn lại)
    seen_o, oth = set(), []
    for o in rep["other_observations"]:
        if not isinstance(o, dict):
            continue
        keep = []
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", o.get("text", "")):
            ids = set(CITE.findall(sent))
            if ids and ids <= seen_o:
                done.append(f"dropped repeated sentence {sorted(ids)}")
                continue
            seen_o |= ids
            keep.append(sent)
        if keep:
            oth.append({**o, "text": " ".join(keep)})
    rep["other_observations"] = oth
    if CITE_NUMBERS:
        for key in ("converging_evidence", "other_observations"):   # bản sao, không sửa vào báo cáo gốc của LLM
            for k, o in enumerate(rep[key]):
                if isinstance(o, dict) and _missing_numbers(o.get("text", ""), P):
                    rep[key][k] = {**o, "text": _with_numbers(o["text"], P)}; done.append("numbers added")
        for k, t in enumerate(rep["conflicting_evidence"]):
            if isinstance(t, str) and _missing_numbers(t, P):
                rep["conflicting_evidence"][k] = _with_numbers(t, P); done.append("numbers added")
    texts = [rep.get("integrated_rationale", "") if not CITE_NUMBERS else "",
             *[o.get("text", "") for o in rep["converging_evidence"] if isinstance(o, dict)],
             *[t for t in rep["conflicting_evidence"] if isinstance(t, str)]]
    other_txt = [o.get("text", "") for o in rep["other_observations"] if isinstance(o, dict)]
    cited = {i for t in texts for i in CITE.findall(t)}
    cited_other = {i for t in other_txt for i in CITE.findall(t)}
    for e in pack:
        if e.added and e.id not in cited_other:
            rep["other_observations"].append({"domain": e.domain, "text": _say(e)}); done.append(f"added {e.id} (other)")
        elif not e.added and e.id not in cited and e.feature.startswith(REQUIRED):
            if e.points_to == same:
                rep["converging_evidence"].append({"domain": e.domain, "text": _say(e)})
            else:
                rep["conflicting_evidence"].append(_say(e))
            done.append(f"added {e.id}")
    return rep, done


def _insert_seq(rep: Dict[str, Any], pack: List[EvidenceRef], level: str) -> Dict[str, Any]:
    """Mục mạng chuỗi đồng tử LLM bỏ sót: chèn câu dựng sẵn (_say_seq) vào converging / conflicting theo chiều."""
    same = {"high_risk": "higher_risk", "low_risk": "lower_risk"}.get(level)
    texts = [o.get("text", "") for o in rep.get("converging_evidence", []) if isinstance(o, dict)]
    texts += [t for t in rep.get("conflicting_evidence", []) if isinstance(t, str)]
    cited = {i for t in texts for i in CITE.findall(t)}
    rep = {**rep, "converging_evidence": list(rep.get("converging_evidence", [])),
           "conflicting_evidence": list(rep.get("conflicting_evidence", []))}
    for e in pack:
        if e.model_reliance and not e.added and e.id not in cited:
            if e.points_to == same:
                rep["converging_evidence"].append({"domain": e.domain, "text": _say_seq(e)})
            else:
                rep["conflicting_evidence"].append(_say_seq_plain(e))
    return rep


def _brief(e: EvidenceRef) -> str:
    return f"{e.child} vs typical {e.typical.split(' (')[0]}" if e.child and e.typical else e.comparison


def template_report(board: BoardReport, pack: List[EvidenceRef]) -> Dict[str, Any]:
    """Bản khuôn mẫu không LLM — dùng khi LLM hỏng hoặc vẫn vi phạm sau vòng sửa."""
    same = "higher_risk" if board.final_risk_level == "high_risk" else "lower_risk"
    order = {"rõ": 0, "vừa": 1, "nhẹ": 2}
    extra = [e for e in pack if e.added]
    pack = [e for e in pack if not e.added]
    strong = sorted([e for e in pack if e.points_to == same], key=lambda e: order[e.strength])
    if not strong:   # không có bằng chứng cùng chiều: nêu các chỉ số không rõ liên quan
        strong = sorted([e for e in pack if e.points_to == "unclear"], key=lambda e: order[e.strength])[:3]
    against = [e for e in pack if e.points_to not in (same, "unclear") and (e.strength != "nhẹ" or e.model_reliance)]
    level = "high risk" if board.final_risk_level == "high_risk" else "low risk"

    def say(e):
        if e.model_reliance:
            return _say_seq(e)
        val = f": child {e.child}, control children {e.typical}" if e.child else ""
        return f"{e.finding[0].upper() + e.finding[1:]} — {e.comparison}{val} [{e.id}]."
    codes = "".join(f"[{e.id}]" for e in strong[:4])
    return {
        "integrated_rationale": f"The system rates this child as {level}: " + (
            f"most of the strongest signs lean toward the ADHD group in our reference data and model {codes}."
            if board.final_risk_level == "high_risk" else
            f"most of the strongest signs lean toward the control group in our reference data and model {codes}."
            if board.final_risk_level == "low_risk" else f"the signs point in different directions {codes}."),
        "converging_evidence": [{"domain": e.domain, "text": say(e)} for e in strong],
        # đủ độ bao phủ: khuôn mẫu cũng nêu mọi mục còn lại
        "conflicting_evidence": [_say_seq_plain(e) if e.model_reliance else say(e) for e in against[:3]] + (
            # ánh nhìn thấy được trên product: gộp thành MỘT câu cho gọn
            ["Eye movements: " + "; ".join(f"{e.finding} ({e.comparison})" for e in eyes) + " "
             + "".join(f"[{e.id}]" for e in eyes) + "."]
            if FULL_COVERAGE and (eyes := [e for e in pack if e not in strong and e not in against[:3]
                                           and e.feature.startswith(VISIBLE) and e.comparison != "—"]) else []) + (
            # mục đồng tử bắt buộc còn lại (chế độ trích số): MỘT câu, mỗi mã kèm số của chính nó
            ["Pupil response: " + "; ".join(f"{e.finding} ({_brief(e)}) [{e.id}]" for e in pupils) + "."]
            if FULL_COVERAGE and CITE_NUMBERS and (pupils := [
                e for e in pack if e not in strong and e not in against[:3] and e.feature.startswith("pupil_")]) else []),
        "intervention_suggestions": [],
        "uncertainty_note": "The reference group had only 50 children; findings need to be checked against a clinical exam.",
        "recommendation": "This result only supports screening; a full clinical assessment is needed.",
        **({"other_observations": [{"domain": e.domain, "text": say(e)} for e in extra]} if extra else {}),
    }


def _dedup(rep: Dict[str, Any], pack: List[EvidenceRef]) -> Tuple[Dict[str, Any], int]:
    """c6 (6): bỏ câu/mục lặp tất định TRƯỚC check_report. Giữ lần xuất hiện đầu (converging trước conflicting); chỉ bỏ khi MỌI mã của
    câu đã xuất hiện ở chỗ trước (nên không bao giờ xoá mã duy nhất của một mục). Không đụng câu không có mã."""
    P = {e.id for e in pack}
    seen, n = set(), 0
    conv = []
    for o in rep.get("converging_evidence", []) or []:
        ids = {i for i in CITE.findall(o.get("text", "")) if i in P} if isinstance(o, dict) else set()
        if ids and ids <= seen:
            n += 1; continue
        seen |= ids; conv.append(o)
    conf = []
    for t in rep.get("conflicting_evidence", []) or []:
        ids = {i for i in CITE.findall(t) if i in P} if isinstance(t, str) else set()
        if ids and ids <= seen:
            n += 1; continue
        seen |= ids; conf.append(t)
    return ({**rep, "converging_evidence": conv, "conflicting_evidence": conf} if n else rep), n


def run_reporter(board: BoardReport, reports: List[SpecialistReport], row, norms, llm=None,
                 wisc_context: str = "", train=None) -> ClinicalReport:
    pack = evidence_pack(reports, row, norms, train)
    conf = frozenset({num(board.overall_confidence, 2)})   # số được chép từ Board
    n_dedup = 0
    rep, source, rounds, errs = None, "template", 0, []   # errs: lỗi của bản LLM cuối cùng
    if llm is not None and getattr(llm, "available", False):
        user = build_prompt(board, pack, wisc_context)
        rep = normalize_keys(llm.complete_json(SYSTEM, user, max_tokens=MAX_TOKENS))
        if C6 and rep:
            rep, nd = _dedup(rep, pack); n_dedup += nd
        source = "llm"
        errs = check_report(rep, pack, board.final_risk_level, conf) if rep else ["LLM returned no JSON"]
        # độ bao phủ đầy đủ là ràng buộc khó hơn: cho thêm vòng sửa (mỗi vòng sửa trên bản MỚI NHẤT)
        for _ in range(REPAIR_ROUNDS if REPAIR_ROUNDS is not None else (3 if FULL_COVERAGE else 1)):
            if not (errs and rep):
                break
            rounds += 1
            fix = (user + "\n\nYOUR PREVIOUS ANSWER:\n" + str(rep) + "\n\nIT BREAKS THESE RULES. FIX ALL OF THEM AND "
                   "RETURN THE FULL JSON AGAIN:\n- " + "\n- ".join(errs[:15]))
            if REPAIR_TAG:   # c5 §4: dòng cố định trung tính làm khoá cache mỗi vòng khác nhau
                fix += f"\n\n[repair round {rounds} of {REPAIR_ROUNDS if REPAIR_ROUNDS is not None else (3 if FULL_COVERAGE else 1)}]"
            rep2 = normalize_keys(llm.complete_json(SYSTEM, fix, max_tokens=MAX_TOKENS))
            if not rep2:
                break
            if C6:
                rep2, nd = _dedup(rep2, pack); n_dedup += nd
            rep, errs = rep2, check_report(rep2, pack, board.final_risk_level, conf)
    fixed_notes = []
    if FULL_COVERAGE and rep and errs:
        rep2, fixed_notes = fix_structure(rep, pack, board.final_risk_level)
        errs2 = check_report(rep2, pack, board.final_risk_level, conf)
        if len(errs2) < len(errs):
            rep, errs = rep2, errs2
        else:
            fixed_notes = []
    if rep and errs and any(e.model_reliance for e in pack):
        rep2 = _insert_seq(rep, pack, board.final_risk_level)
        errs2 = check_report(rep2, pack, board.final_risk_level, conf)
        if len(errs2) < len(errs):
            rep, errs = rep2, errs2
    if rep and errs:
        # sửa tất định lỗi nhẹ: bỏ mục "against" dẫn bằng chứng cùng chiều kết luận, rồi kiểm lại
        same = {"high_risk": "higher_risk", "low_risk": "lower_risk"}.get(board.final_risk_level)
        P = {e.id: e for e in pack}
        keep = [t for t in rep.get("conflicting_evidence", []) if isinstance(t, str)
                and not any(P[i].points_to == same for i in CITE.findall(t) if i in P)]
        if len(keep) != len(rep.get("conflicting_evidence", [])):
            rep = {**rep, "conflicting_evidence": keep}
            errs = check_report(rep, pack, board.final_risk_level, conf)
    if CITE_NUMBERS and rep and source == "llm":
        rep2 = _compact_report(rep)
        if len(check_report(rep2, pack, board.final_risk_level, conf)) <= len(errs):
            rep, errs = rep2, check_report(rep2, pack, board.final_risk_level, conf)
    if CITE_NUMBERS and rep and not errs:
        # dọn lặp sau cùng (không gửi lại LLM): chỉ nhận khi bản đã dọn vẫn đạt mọi kiểm tra
        rep2 = _tidy_report(rep)
        if rep2 != rep and not check_report(rep2, pack, board.final_risk_level, conf, lenient=True):
            rep = rep2
    llm_errors = list(errs)
    if not rep or errs:
        rep, source = template_report(board, pack), "template"
    errs = check_report(rep, pack, board.final_risk_level, conf, lenient=CITE_NUMBERS)
    obs = [ClinicalObservation(domain=str(o.get("domain", "")), text=str(o.get("text", "")))
           for o in rep.get("converging_evidence", []) if isinstance(o, dict)]
    ivs = [ClinicalIntervention(focus_area=str(i.get("focus_area", "")), reason=str(i.get("reason", "")),
                                suggested_action=str(i.get("suggested_action", "")),
                                priority=i.get("priority") if i.get("priority") in ("high", "medium", "low") else "medium")
           for i in rep.get("intervention_suggestions", []) if isinstance(i, dict)]
    # tổng kết theo dấu hiệu sinh lý đã nghiên cứu (tất định, không trích dẫn): chỉ gom các mã [E#] báo cáo đã dẫn
    cited = set(CITE.findall(json.dumps({k: rep.get(k) for k in ("integrated_rationale", "converging_evidence",
                                                                  "conflicting_evidence", "other_observations")})))
    return ClinicalReport(
        risk_level=board.final_risk_level, confidence=board.overall_confidence,
        agreement=AGREEMENT.get(board.agreement_level, ""), summary=str(rep.get("integrated_rationale", "")),
        profile=summary_lines(build_profile(pack, cited)),
        observations=obs, against=[str(t) for t in rep.get("conflicting_evidence", [])], interventions=ivs,
        other_observations=[ClinicalObservation(domain=str(o.get("domain", "")), text=str(o.get("text", "")))
                            for o in rep.get("other_observations", []) or [] if isinstance(o, dict)],
        uncertainty=str(rep.get("uncertainty_note", "")), recommendation=str(rep.get("recommendation", "")),
        model=(getattr(llm, "model", "") if source == "llm" else "template"),
        evidence=pack, source=source, repair_rounds=rounds, check_errors=errs, llm_errors=llm_errors,
        style_warnings=style_warnings(rep, pack) + [f"structure fixed: {n}" for n in fixed_notes]
                        + ([f"c6 dedup: {n_dedup}"] if n_dedup else []))
