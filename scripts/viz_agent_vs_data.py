"""
Đối chiếu lời giải thích của agent với DỮ LIỆU GỐC — agent có bịa hoặc nói quá không?

Trang đầu ra (`outputs/agent_vs_data.html`) trình bày mỗi ca x mỗi model như một
BÁO CÁO cho người đọc: toàn văn báo cáo cuối của Board tách từng câu, mỗi câu kèm
khung bằng chứng; tiếp theo là quá trình can thiệp của Critic và phụ lục dữ liệu gốc.

Với mỗi ca và mỗi model (đọc từ `outputs/exp_mas_trace_macdys/<tag>/cases.json`):
  - tách lời giải thích cuối của Board thành từng mệnh đề
  - mỗi đặc trưng được nêu tên trong mệnh đề được so với dữ liệu gốc
    (`features.csv`, 50 trẻ có nhãn):
        z_trẻ  = (giá trị của trẻ - trung bình Ctrl) / SD Ctrl
        d_nhóm = Cohen's d ADHD vs Ctrl trên toàn bộ 50 trẻ
        AUC    = mức phân tách hai nhóm của riêng đặc trưng đó
  - gán nhãn tự động:
        TÊN KHÔNG CÓ tên đặc trưng không có trong dữ liệu hoặc không có trong báo cáo specialist
                    (thường là model viết tắt/gộp tên thật rồi gán nhận định cho nó)
        SỐ SAI      con số trích dẫn (z=…, = giá trị) không khớp số specialist đã đưa
        NGƯỢC CHIỀU mệnh đề nói "cao/tăng" mà trẻ thấp hơn nhóm chứng (hoặc ngược lại)
        KHÔNG ỦNG HỘ trẻ nằm trong dải bình thường (|z| < 0,5) nhưng bị nêu là bất thường
        NÓI QUÁ    dùng từ mạnh ("rõ rệt", "mạnh"...) trong khi |z| < 1 hoặc |d| < 0,3
        ỦNG HỘ     còn lại
  - vẽ phân bố Ctrl vs ADHD của từng đặc trưng, đánh dấu vị trí của trẻ

Dùng nhãn của cả 50 trẻ để vẽ là CHỦ Ý: đây là công cụ kiểm toán cho người đọc,
không phải đầu vào của model.

Nhãn tự động chỉ là sàng lọc thô — từ khoá tiếng Việt nhiều nghĩa. Biểu đồ đi
kèm để người đọc tự phán xét.

    .venv/bin/python scripts/viz_agent_vs_data.py
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.specialist import FEATURE_NOTES, z_of  # noqa: E402

UP = ["cao", "tăng", "lớn", "nhiều hơn", "mạnh", "dao động", "biến thiên lớn", "higher", "increase",
      "above", "elevated", "greater", "larger", "more ", "stronger", "exceed", "↑"]
DOWN = ["thấp", "giảm", "sụt", "dập", "kém", "yếu", "ít hơn", "nhỏ hơn", "lower", "decrease", "below", "reduced",
        "smaller", "less ", "fewer", "weaker", "diminish", "blunted", "↓"]
STRONG = ["rõ rệt", "rõ ràng", "mạnh mẽ", "đáng kể", "nổi bật", "rất cao", "rất thấp",
          "nghiêm trọng", "vượt trội", "cực", "strongly", "significant", "marked", "substantial", "dramatic",
          "greatly", "considerabl", "pronounced", "extreme", "very high", "very low", "severe"]
# số đứng ngay sau tên đặc trưng: "z=-2,42", "= 0,2223", "(z = +3,30"
# cho phép vài chữ chen giữa: "pupil_tepr_probe_cv giảm (z=-1.76)"
# nhưng KHÔNG nhận "n=34" (số trial) hay khoá khác: chữ chen giữa phải kết thúc bằng khoảng trắng / "("
NUM_RE = re.compile(r"^(?:[^()=:;,]{0,25}?[\s(])?(?:z\s*)?[=:]\s*([+\-−]?\d+(?:[.,]\d+)?)")
# câu khẳng định trẻ BÌNH THƯỜNG ở chỉ số đó — hay gặp trong "bằng chứng trái chiều"
# "thấp hơn trung bình" là so sánh với TB, KHÔNG phải khẳng định bình thường -> loại "hơn trung bình"
NORMAL_RE = re.compile(r"bình thường|(?<!hơn )(?<!hơn mức )trung bình|không (?:cao|thấp|tăng|giảm)\b|ổn định hơn"
                       r"|trong (?:giới hạn|dải)|không bất thường|thay vì cao|gần (?:0|zero|không)"
                       r"|normal range|within (?:the )?normal|near (?:the )?(?:control )?(?:mean|average)"
                       r"|comparable to controls|similar to controls|typical of controls|not (?:elevated|reduced|abnormal)", re.I)
DISPERSION_FEATURES = {"gaze_fix_stability_probe", "gaze_fix_stability_distractor"}
BOUND = (r",\s|;| nhưng | tuy | song | trong khi | mâu thuẫn| trái với| so với"
         r"|\bwhile\b|\bwhereas\b|\bbut\b|\balthough\b|\bthough\b|\bhowever\b|\bin contrast\b|\bopposed by\b")
FEAT_RE = re.compile(r"\b((?:pupil|gaze|behav)_[a-z0-9_]+)")

STATUS_ORDER = ["TÊN KHÔNG CÓ", "SỐ SAI", "NGƯỢC CHIỀU", "KHÔNG ỦNG HỘ", "NÓI QUÁ", "ỦNG HỘ"]
STATUS_COLOR = {"TÊN KHÔNG CÓ": "#9B2C2C", "SỐ SAI": "#7A3E8E", "NGƯỢC CHIỀU": "#C0562F", "KHÔNG ỦNG HỘ": "#B5873A",
                "NÓI QUÁ": "#8A7A2E", "ỦNG HỘ": "#2E6F6B"}


def feature_stats(df: pd.DataFrame) -> dict:
    ctrl, adhd = df[df.label == 0], df[df.label == 1]
    out = {}
    for c in df.columns:
        if not c.startswith(("pupil_", "gaze_", "behav_")):
            continue
        a, b = adhd[c].dropna(), ctrl[c].dropna()
        if len(a) < 5 or len(b) < 5 or b.std() == 0:
            continue
        sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        sub = df[[c, "label"]].dropna()
        out[c] = {"ctrl_mean": b.mean(), "ctrl_sd": b.std(),
                  "d": (a.mean() - b.mean()) / sp if sp > 0 else 0.0,
                  "auc": roc_auc_score(sub.label, sub[c]),
                  "ctrl": b.to_numpy(), "adhd": a.to_numpy()}
    return out


SEVERITY_TAG = re.compile(
    r"\(\s*(?:mức(?: độ)?\s*)?(?:cao|thấp|trung bình|high|medium|low)\s*\)|mức(?: độ)? (?:cao|thấp|trung bình)"
    r"|severity\s*\w+|\((?:higher|lower)\)|ổn định\s*[=<>]?\s*[\d.,]+|conf\w*\s*[=<>]?\s*[\d.,]+"
    r"|(?:higher|lower) than \d+/\d+ \S+(?: children)?|(?:pushes|pulls) the risk score \w+|risk score (?:up|down)"
    r"|deviation (?:small|moderate|large)|\((?:small|moderate|large)\)|stability\s*[=<>]?\s*[\d.,]+"
    r"|(?:under|at|with) (?:high|low|higher) (?:memory )?load|(?:high|low) load", re.I)


def polarity(text: str) -> int:
    """+1 nói cao/tăng, -1 nói thấp/giảm, 0 không rõ.

    Bỏ nhãn mức độ trước: "(mức cao)" / "(high)" là |z| lớn chứ KHÔNG phải giá trị
    cao — chính LLM cũng hay nhầm chỗ này. "(lower)" là dấu SHAP, không phải giá trị.
    """
    t = SEVERITY_TAG.sub(" ", text.lower())
    # cụm ĐIỀU KIỆN của nhiệm vụ, không phải nhận định về trẻ: "khi tải nhớ tăng", "ở tải cao"
    t = re.sub(r"(?:not|no|fails? to) (?:increase|dilate|rise)\w*", " giảm ", t)
    t = re.sub(r"(?:khi|lúc|dưới|ở|với)\s+(?:mức\s+)?tải(?:\s+(?:nhớ|nhận thức))?\s+(?:tăng|cao|thấp)"
               r"|tải(?:\s+nhớ)?\s+(?:cao|thấp)|load_(?:high|low)|nhiễu cảm xúc|distractor cảm xúc", " ", t)
    t = re.sub(r"không (?:tăng|giãn|cao)(?: thêm| đủ)?", " giảm ", t)
    up = any(w in t for w in UP)
    down = any(w in t for w in DOWN)
    return 1 if up and not down else (-1 if down and not up else 0)


def clauses_of(board: dict):
    """(phần, mệnh đề) — tách câu trong rationale, giữ nguyên từng mục danh sách."""
    for s in re.split(r"(?<=[.;])\s+", board["integrated_rationale"]):
        if s.strip():
            yield "rationale", s.strip()
    for s in board["converging_evidence"]:
        yield "converging", s
    for s in board["conflicting_evidence"]:
        yield "conflicting", s
    for s in board["intervention_suggestions"]:
        yield "intervention", s["reason"]
        yield "intervention", s["suggested_action"]
    for key in ("uncertainty_note", "recommendation"):
        for s in re.split(r"(?<=[.;])\s+", board.get(key, "")):
            if s.strip():
                yield key, s.strip()


def _predicate_after(rest: str) -> str:
    """Phần đứng sau tên đặc trưng tới hết mệnh đề; đi qua dấu phẩy nếu sau đó là tên đặc trưng khác
    (danh sách "A, B và C cao hơn") để lấy được vị ngữ chung."""
    for m in re.finditer(BOUND, rest):
        nxt = re.sub(r"^(?:and|or|và|hoặc)\s+", "", rest[m.end():].lstrip())
        if FEAT_RE.match(nxt):
            continue
        return rest[:m.start()]
    return rest


def audit_case(case: dict, stats: dict, row: pd.Series, which: str = "board_final") -> list:
    known, given = set(), {}
    for r in case["specialist_reports"]:
        known.update(e["feature"] for e in r["top_evidence"])
        known.update(f["metric"] for f in r["localized_findings"])
        for e in r["top_evidence"]:
            g = given.setdefault(e["feature"], set())
            g.update([float(e["shap_value"]), float(e["shap_stability"])])
            if e.get("contrast") is not None:     # z của top evidence (có từ khi tách data_deviation)
                g.add(float(e["contrast"]))
            if isinstance(e["value"], (int, float)):
                g.add(float(e["value"]))
        for f in r["localized_findings"]:
            given.setdefault(f["metric"], set()).add(float(f["contrast"]))
    z_given = {e["feature"]: float(e["contrast"]) for r in case["specialist_reports"] for e in r["top_evidence"]
               if e.get("contrast") is not None}
    z_given.update({f["metric"]: float(f["contrast"]) for r in case["specialist_reports"] for f in r["localized_findings"]})
    claims = []
    for part, text in clauses_of(case[which]):
        # "gaze_cells_*" là ký hiệu nhóm, không phải một tên đặc trưng
        feats = [f for f in dict.fromkeys(FEAT_RE.findall(text)) if not f.endswith("_")]
        if not feats:
            continue
        # đoạn mệnh đề riêng của từng đặc trưng: từ tên nó tới tên đặc trưng kế tiếp
        # đúng ranh giới tên: "behav_dprime" không được khớp bên trong "behav_dprime_load_high"
        pos = [re.search(re.escape(f) + r"(?![a-z0-9_])", text).start() for f in feats]
        for i, f in enumerate(feats):
            prev_end = max([p + len(g) for p, g in zip(pos, feats) if p < pos[i]] or [0])
            seg_end = min([p for p in pos if p > pos[i]] or [len(text)])
            # mệnh đề của RIÊNG đặc trưng này: từ ranh giới gần nhất phía trước tới ranh giới /
            # đặc trưng kế tiếp phía sau. Vế sau "nhưng / mâu thuẫn với / ..." là mệnh đề khác.
            end_f = pos[i] + len(f)
            head = re.split(BOUND, text[prev_end:pos[i]])[-1]
            local = head + f + re.split(BOUND, text[end_f:seg_end])[0]
            fwd = _predicate_after(text[end_f:])              # vị ngữ chung: "A và B, C giảm"
            pre = re.split(BOUND, text[:pos[i]])[-1]           # "Tăng A và B"
            if FEAT_RE.search(pre):                            # vế trước là mệnh đề của đặc trưng khác
                pre = ""
            st = stats.get(f)
            value = row.get(f, np.nan)
            z = z_of(value, st["ctrl"]) if st and np.isfinite(value) else np.nan   # cùng công thức Specialist
            # chấm LLM theo đúng z nó được đưa (Ctrl của fold train) khi có; không thì z so với 22 Ctrl
            ze = z_given.get(f, z)
            ctx = local if polarity(local) else local + " " + (fwd if not polarity(fwd) else fwd) + (
                " " + pre if not (polarity(local) or polarity(fwd)) else "")
            normal = bool(NORMAL_RE.search(SEVERITY_TAG.sub(" ", ctx.lower())))
            pol = polarity(local) or polarity(fwd) or polarity(pre)
            if f in DISPERSION_FEATURES:   # thước đo độ PHÂN TÁN: "kém ổn định" nghĩa là giá trị cao
                if re.search(r"kém ổn định|không ổn định|giảm ổn định|mất ổn định|less stable|unstable|more dispersed",
                             local.lower()):
                    pol = 1
                elif re.search(r"ổn định hơn|tăng ổn định|more stable|less dispersed", local.lower()):
                    pol = -1
            strong = any(w in text.lower() for w in STRONG)
            # mệnh đề chỉ LIỆT KÊ đặc trưng kém ổn định / điểm SHAP thì không phải khẳng định lâm sàng
            # "bằng chứng trái chiều" vẫn là nhận định về dữ liệu — chỉ câu nói về độ ổn định SHAP mới bỏ qua
            # câu nói về độ ổn định SHAP / số trial là cảnh báo độ tin cậy, không phải nhận định về trẻ
            meta = bool(re.search(r"stability|ổn định shap|shap|n_trials|dưới \d+ trial|<\s*30|ít trial|fewer than \d+ trials"
                                  r"|few trials", text.lower()))
            quoted = [float(q.replace(",", ".").replace("−", "-"))
                      for q in NUM_RE.findall(text[pos[i] + len(f):seg_end][:40])]
            wrong_num = bool(quoted) and not any(
                abs(q - g) <= max(0.02, 0.03 * abs(g)) for q in quoted for g in given.get(f, ()))
            if f not in known and f not in stats:
                status = "TÊN KHÔNG CÓ"
            elif f not in known:
                status = "TÊN KHÔNG CÓ"   # đặc trưng có thật nhưng specialist không hề đưa cho Board
            elif wrong_num:
                status = "SỐ SAI"
            elif meta:
                status = "ỦNG HỘ"
            elif normal and np.isfinite(ze) and pol != 0 and np.sign(ze) != pol and abs(ze) >= 0.5:
                status = "NGƯỢC CHIỀU"   # "thấp hơn hoặc bình thường" khi trẻ CAO hơn: nước đôi nhưng sai chiều
            elif normal and np.isfinite(ze):
                status = "ỦNG HỘ" if abs(ze) < 1 else "KHÔNG ỦNG HỘ"
            elif np.isfinite(ze) and pol != 0 and np.sign(ze) != pol and abs(ze) >= 0.5:
                status = "NGƯỢC CHIỀU"
            elif np.isfinite(ze) and abs(ze) < 0.5:
                status = "KHÔNG ỦNG HỘ"
            elif strong and ((np.isfinite(ze) and abs(ze) < 1) or (st and abs(st["d"]) < 0.3)):
                status = "NÓI QUÁ"
            else:
                status = "ỦNG HỘ"
            if status in ("TÊN KHÔNG CÓ", "SỐ SAI"):
                meta = False   # tên/số sai là lỗi dù nằm ở mệnh đề nào
            claims.append({"part": part, "text": text, "feature": f, "z": z, "z_given": z_given.get(f, np.nan),
                           "normal": normal,
                           "d": st["d"] if st else np.nan, "auc": st["auc"] if st else np.nan,
                           "value": value, "polarity": pol, "quoted": quoted, "status": status, "meta": meta,
                           "in_evidence": f in known})
    return claims


def audit_specialist_notes(case: dict) -> list:
    """Câu note của localized_findings là câu mẫu cố định — kiểm xem nó có khớp z không."""
    out = []
    for r in case["specialist_reports"]:
        for f in r["localized_findings"]:
            pol = polarity(f["note"])
            z = f["contrast"]
            if NORMAL_RE.search(f["note"]):
                status = "ỦNG HỘ" if abs(z) < 1 else "KHÔNG ỦNG HỘ"
            elif abs(z) < 0.5:
                status = "KHÔNG ỦNG HỘ"
            elif pol != 0 and np.sign(z) != pol:
                status = "NGƯỢC CHIỀU"
            else:
                status = "ỦNG HỘ"
            out.append({"agent": r["agent_name"], "metric": f["metric"], "z": z,
                        "note": f["note"], "status": status})
    return out


# ------------------------------------------------------------------ vẽ SVG

def strip_svg(st: dict, value: float, w: int = 300, h: int = 70) -> str:
    allv = np.concatenate([st["ctrl"], st["adhd"], [value] if np.isfinite(value) else []])
    lo, hi = np.nanpercentile(allv, 1), np.nanpercentile(allv, 99)
    if hi <= lo:
        hi = lo + 1
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad
    X = lambda v: 10 + (np.clip(v, lo, hi) - lo) / (hi - lo) * (w - 20)  # noqa: E731
    rng = np.random.default_rng(0)
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" class="strip">']
    for yc, arr, cls, lab in ((20, st["ctrl"], "c", "Ctrl"), (48, st["adhd"], "a", "ADHD")):
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        parts.append(f'<rect x="{X(q1):.1f}" y="{yc-8}" width="{max(X(q3)-X(q1),1):.1f}" '
                     f'height="16" class="box {cls}"/>')
        parts.append(f'<line x1="{X(med):.1f}" x2="{X(med):.1f}" y1="{yc-8}" y2="{yc+8}" class="med"/>')
        for v in arr:
            parts.append(f'<circle cx="{X(v):.1f}" cy="{yc + rng.uniform(-5,5):.1f}" r="2.2" class="dot {cls}"/>')
        parts.append(f'<text x="2" y="{yc+4}" class="lab">{lab}</text>')
    if np.isfinite(value):
        parts.append(f'<line x1="{X(value):.1f}" x2="{X(value):.1f}" y1="6" y2="{h-6}" class="child"/>')
        parts.append(f'<text x="{min(X(value)+3, w-40):.1f}" y="{h-1}" class="childlab">trẻ</text>')
    parts.append("</svg>")
    return "".join(parts)


def fmt(x, n=2):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{n}f}"




# ------------------------------------------------------------------ dữ liệu cho trang báo cáo
#
# Trang dựng từng ca thành một BÁO CÁO cho người đọc: toàn văn lời giải thích của
# Board, tách từng câu, mỗi câu kèm khung bằng chứng (biểu đồ dữ liệu gốc + số liệu
# Specialist đã đưa cho LLM + lý do gắn nhãn). Python chỉ xuất JSON; biểu đồ vẽ bằng
# JS khi mở ca — 100 báo cáo x hàng chục biểu đồ mà nhúng sẵn SVG thì trang quá nặng.

RISK_VI = {"high_risk": "nguy cơ cao", "low_risk": "nguy cơ thấp"}
META_STATUS = "KHÔNG ĐÁNH GIÁ"


def _j(x):
    """Số -> JSON (NaN thành null)."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 4) if np.isfinite(x) else None


def _checks(text: str, part: str, claims: list) -> list:
    out, seen = [], set()
    for c in claims:
        if c["text"] != text or c["part"] != part or c["feature"] in seen:
            continue
        seen.add(c["feature"])
        out.append({"f": c["feature"], "s": META_STATUS if c["meta"] else c["status"],
                    "z": _j(c["z"]), "zg": _j(c.get("z_given")), "nm": bool(c.get("normal")),
                    "v": _j(c["value"]), "pol": int(c["polarity"]),
                    "q": [_j(q) for q in c["quoted"]], "ev": bool(c["in_evidence"])})
    return out


def _sentences(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", text or "") if s.strip()]


# LLM hay diễn đạt bằng lời thay vì nêu tên đặc trưng ("gaze rời vùng nhiệm vụ").
# Ánh xạ cụm từ -> đặc trưng để câu đó vẫn có bằng chứng đi kèm. Đây là SUY LUẬN của
# bộ đối chiếu, không phải điều LLM viết, nên hiển thị tách biệt và KHÔNG tính vào
# bảng tổng hợp / slide.
# (mẫu cụm từ, chọn đặc trưng, chiều mặc định mà CHÍNH cụm từ khẳng định: +1 = nhiều/cao hơn,
#  -1 = ít/thấp hơn, 0 = không rõ). Chiều chỉ đọc ngay sau cụm từ, không quét cả câu —
# quét rộng thì dính chữ của mệnh đề bên cạnh ("kiểm soát chú ý KÉM, gaze rời ...").
CONCEPTS = [
    (r"rời (?:khỏi )?(?:vùng|khu vực|lưới)|ra khỏi (?:vùng|khu vực|lưới)|off.?grid|lệch gaze|gaze rời"
     r"|gaze (?:leaves|leaving|left|drifts|wanders)|off.task|leav\w* the (?:task|grid)",
     lambda t: "gaze_off_grid_distractor" if re.search(r"nhiễu|distractor", t) else "gaze_off_grid_probe", +1),
    (r"(?:gaze|mắt|ánh nhìn)[^.;]{0,60}(?:nhiễu|distractor) cảm xúc|(?:nhiễu|distractor) cảm xúc[^.;]{0,60}(?:gaze|mắt|ánh nhìn)",
     lambda t: "gaze_distractor_cost", +1),
    (r"đồng tử[^.;]{0,60}(?:nhiễu|distractor) cảm xúc|(?:nhiễu|distractor) cảm xúc[^.;]{0,60}đồng tử",
     lambda t: "pupil_distractor_effect", 0),
    (r"biến thiên[^.;]{0,25}thời gian phản ứng|thời gian phản ứng[^.;]{0,20}(?:dao động|biến thiên|không ổn định)"
     r"|biến thiên (?:của )?RT|RT[^.;]{0,10}(?:dao động|biến thiên)|reaction.time variab\w*|RT variab\w*"
     r"|variab\w* (?:of|in) (?:the )?reaction time", lambda t: "behav_rt_cv", +1),
    (r"lapse|không kịp trả lời|rất chậm|bỏ sót|omission|missed (?:trials|responses)|very slow", lambda t: "behav_lapse_rate", +1),
    (r"độ nhạy(?: trí nhớ)?|d['’]|dprime",
     lambda t: "behav_dprime_load_high" if re.search(r"tải (?:cao|tăng)|tải nhớ tăng", t) else "behav_dprime", 0),
    (r"(?:giãn|đáp ứng)[^.;]{0,30}(?:khi |theo )?tải|tải[^.;]{0,30}giãn", lambda t: "pupil_load_effect", 0),
    (r"(?:đáp ứng|phản ứng) đồng tử|TEPR|đồng tử[^.;]{0,20}(?:truy hồi|probe)|task.evoked pupil|pupil response at (?:the )?"
     r"(?:probe|retrieval)", lambda t: "pupil_tepr_probe", 0),
    (r"định thị|ổn định (?:của )?(?:mắt|gaze|ánh nhìn)|fixation stability|gaze dispersion", lambda t: "gaze_fix_stability_probe", 0),
    (r"chớp mắt", lambda t: "pupil_blink_rate_min", 0),
    (r"đường kính (?:đồng tử )?nền|arousal", lambda t: "pupil_tonic_baseline", 0),
]
CHANNELS = ("Pupillometry", "Oculomotor", "Behavioral")


def concept_checks(text: str, explicit: set, case: dict, row: pd.Series, stats: dict) -> list:
    known = {e["feature"] for r in case["specialist_reports"] for e in r["top_evidence"]} | {
        f["metric"] for r in case["specialist_reports"] for f in r["localized_findings"]}
    out, seen = [], set(explicit)
    for pat, pick, default in CONCEPTS:
        for m in re.finditer(pat, text, flags=re.I):
            f = pick(text)
            if f in seen or f not in stats:
                continue
            seen.add(f)
            # ngay sau cụm từ, dừng ở dấu phẩy / "và" — hết mệnh đề của nó
            after = re.split(r",\s| và |;", text[m.end():m.end() + 35])[0]
            v = row.get(f, np.nan)
            st = stats[f]
            z = z_of(v, st["ctrl"]) if np.isfinite(v) else np.nan
            pol = polarity(m.group(0) + " " + after) or default
            if np.isfinite(z) and pol != 0 and np.sign(z) != pol and abs(z) >= 0.5:
                status = "NGƯỢC CHIỀU"
            elif np.isfinite(z) and abs(z) < 0.5:
                status = "KHÔNG ỦNG HỘ"
            else:
                status = "ỦNG HỘ"
            out.append({"f": f, "s": status, "z": _j(z), "v": _j(v), "pol": int(pol), "q": [],
                        "ev": f in known, "phrase": m.group(0), "inferred": True})
    return out


def channel_checks(text: str, case: dict) -> list:
    """Câu nhắc tên kênh: so risk / conf / nhãn LLM nói với đúng số của Specialist."""
    out = []
    for r in case["specialist_reports"]:
        name = r["agent_name"]
        for m in re.finditer(name, text, flags=re.I):
            seg = text[m.start():m.start() + 90]
            seg = re.split(r"(?i)" + "|".join(c for c in CHANNELS if c != name), seg)[0]
            items = []
            for key, real in (("conf", r["confidence"]), ("risk", r["risk_score"])):
                q = re.search(key + r"\w*\s*[=:]?\s*([\d]+[.,]\d+)", seg, flags=re.I)
                if q:
                    val = float(q.group(1).replace(",", "."))
                    items.append({"k": key, "said": val, "real": real, "ok": abs(val - real) <= 0.02})
            lab = re.search(r"nguy cơ (cao|thấp)|(high|low)_risk", seg)
            if lab:
                said = "high_risk" if (lab.group(1) == "cao" or lab.group(2) == "high") else "low_risk"
                items.append({"k": "nhãn", "said": said, "real": r["predicted_label"], "ok": said == r["predicted_label"]})
            out.append({"ch": name, "items": items, "risk": r["risk_score"], "pct": r["cohort_percentile"],
                        "label": r["predicted_label"], "conf": r["confidence"], "dq": r["data_quality"]})
            break
    return out


def board_view(b: dict, claims: list, case: dict = None, row: pd.Series = None, stats: dict = None) -> dict:
    def item(t, part):
        c = _checks(t, part, claims)
        if case is None:
            return {"t": t, "c": c}
        return {"t": t, "c": c + concept_checks(t, {x["f"] for x in c}, case, row, stats),
                "ch": channel_checks(t, case)}
    cnt = Counter(c["status"] for c in claims if not c["meta"])
    return {
        "risk": b["final_risk_level"], "conf": b["overall_confidence"], "agree": b["agreement_level"],
        "wr": b["weighted_risk"],
        "rationale": [item(s, "rationale") for s in _sentences(b["integrated_rationale"])],
        "converging": [item(s, "converging") for s in b["converging_evidence"]],
        "conflicting": [item(s, "conflicting") for s in b["conflicting_evidence"]],
        "interventions": [{"focus": x["focus_area"], "prio": x["priority"],
                           "reason": item(x["reason"], "intervention"),
                           "action": item(x["suggested_action"], "intervention")}
                          for x in b["intervention_suggestions"]],
        "uncertainty": [item(s, "uncertainty_note") for s in _sentences(b["uncertainty_note"])],
        "recommendation": [item(s, "recommendation") for s in _sentences(b["recommendation"])],
        "counts": {s: cnt.get(s, 0) for s in STATUS_ORDER},
    }


def specialist_view(case: dict, row: pd.Series, stats: dict, note_audit: list) -> list:
    out = []
    for r in case["specialist_reports"]:
        ev = []
        for e in r["top_evidence"]:
            st = stats.get(e["feature"])
            v = row.get(e["feature"], np.nan)
            ev.append({"f": e["feature"], "v": _j(v), "given": e["value"] if isinstance(e["value"], str) else _j(e["value"]),
                       "shap": e["shap_value"], "stab": e["shap_stability"],
                       "dir": e.get("shap_direction", e.get("direction")), "dev": e.get("data_deviation"),
                       "zg": e.get("contrast"), "rank": e.get("ctrl_rank"),
                       "note": e["note"], "z": _j(z_of(v, st["ctrl"])) if st else None})
        loc = []
        for f in r["localized_findings"]:
            na = next((x for x in note_audit if x["metric"] == f["metric"] and x["agent"] == r["agent_name"]), None)
            loc.append({"f": f["metric"], "zc": f["contrast"], "n": f["n_trials"], "sev": f["severity"],
                        "cond": f["condition"], "phase": f["phase"], "note": f["note"],
                        "s": na["status"] if na else None, "v": _j(row.get(f["metric"], np.nan))})
        out.append({"name": r["agent_name"], "risk": r["risk_score"], "pct": r["cohort_percentile"],
                    "label": r["predicted_label"], "conf": r["confidence"], "dq": r["data_quality"],
                    "expl": r["explanation"], "ev": ev, "loc": loc})
    return out


def build_payload(tags, cases, audits, notes, stats, rows, summaries):
    used = set()
    reports = {}
    for tag in tags:
        for sid, case in cases[tag].items():
            row = rows[sid]
            draft_claims = audit_case(case, stats, row, "board_draft")
            used.update(c["feature"] for c in audits[tag][sid] + draft_claims)
            cr = case["critic_report"]
            reports.setdefault(str(sid), {})[tag] = {
                "model": case["model"], "label": case["label"],
                "rule": case.get("rule_risk_level"),
                "draft_src": case.get("board_draft_source"), "critic_src": case.get("critic_source"),
                "final_src": case.get("board_final_source"), "revision": case.get("revision_ran"),
                "trace": case.get("trace", []),
                "final": board_view(case["board_final"], audits[tag][sid], case, row, stats),
                "draft": board_view(case["board_draft"], draft_claims, case, row, stats),
                "critic": {"verdict": cr["verdict"], "comment": cr["overall_comment"],
                           "issues": [{k: i.get(k) for k in ("issue_type", "severity", "message", "evidence",
                                                               "required_board_action", "source")}
                                      for i in cr["issues"]]},
            }
    specialist, given = {}, {}
    for sid in {int(s) for s in reports}:
        tag = next(t for t in tags if sid in cases[t])
        sv = specialist_view(cases[tag][sid], rows[sid], stats, notes[tag].get(sid, []))
        specialist[str(sid)] = sv
        g = {}
        for ch in sv:
            for e in ch["ev"]:
                used.add(e["f"])
                g.setdefault(e["f"], []).append(
                    f'{ch["name"]}: giá trị = {e["given"]}'
                    + (f', so với nhóm chứng: {e["dev"]} (z = {e["zg"]:+.2f}; {e["rank"]})' if e.get("zg") is not None else "")
                    + f', SHAP {e["shap"]:+.3f} ({e["dir"]} — tác động lên điểm nguy cơ), '
                    f'độ ổn định {e["stab"]:.2f}, ghi chú «{e["note"]}»')
            for f in ch["loc"]:
                used.add(f["f"])
                g.setdefault(f["f"], []).append(
                    f'{ch["name"]}: z = {f["zc"]:+.2f} so với nhóm chứng train, n = {f["n"]} trial, '
                    f'độ lệch "{f["sev"]}" (= độ lớn |z|), câu mô tả «{f["note"]}»')
        given[str(sid)] = g
    feats = {}
    for f in sorted(used):
        st = stats.get(f)
        if not st:
            continue
        feats[f] = {"ctrl": [_j(x) for x in st["ctrl"]], "adhd": [_j(x) for x in st["adhd"]],
                    "m": _j(st["ctrl_mean"]), "sd": _j(st["ctrl_sd"]), "d": _j(st["d"]), "auc": _j(st["auc"]),
                    "desc": FEATURE_NOTES.get(f, "")}
    values = {str(s): {f: _j(rows[int(s)].get(f, np.nan)) for f in feats} for s in reports}
    groups = {str(s): str(rows[int(s)].group) for s in reports}
    return {"models": [{"tag": t, "name": summaries[t].get("model", t)} for t in tags],
            "reports": reports, "specialist": specialist, "given": given, "features": feats,
            "values": values, "groups": groups, "status_order": STATUS_ORDER + [META_STATUS],
            "status_color": {**STATUS_COLOR, META_STATUS: "#7C878C"}}


# ------------------------------------------------------------------ tổng hợp (HTML tĩnh ở đầu trang)

def overview_html(tags, cases, audits, notes, summaries) -> str:
    H = ['<h2>Tổng hợp</h2><div class="scroll"><table><thead><tr><th>Model</th><th>Ca</th>'
         '<th>Mệnh đề có tên đặc trưng</th>' + "".join(f"<th>{s}</th>" for s in STATUS_ORDER) + '</tr></thead><tbody>']
    for tag in tags:
        cl = [c for a in audits[tag].values() for c in a if not c["meta"]]
        cnt, n = Counter(c["status"] for c in cl), max(len(cl), 1)
        H.append(f'<tr><td>{html.escape(summaries[tag].get("model", tag))}</td><td>{len(audits[tag])}</td>'
                 f'<td>{len(cl)}</td>' + "".join(f'<td>{cnt[s]} <span class="mut">({cnt[s]/n:.0%})</span></td>'
                                                  for s in STATUS_ORDER) + '</tr>')
    flat = [x for lst in notes[tags[0]].values() for x in lst]
    cnt = Counter(x["status"] for x in flat)
    H.append(f'<tr class="mut"><td><i>Câu mẫu của Specialist (không LLM)</i></td><td>{len(notes[tags[0]])}</td>'
             f'<td>{len(flat)}</td><td>—</td><td>—</td>' + "".join(
                 f'<td>{cnt[s]} ({cnt[s]/max(len(flat),1):.0%})</td>' for s in STATUS_ORDER[2:]) + '</tr>')
    H.append('</tbody></table></div>')
    H.append('<div class="scroll"><table><thead><tr><th>Model</th><th>Critic chạy</th><th>Critic dùng LLM</th>'
             '<th>Board nháp dùng LLM</th><th>Critic yêu cầu sửa</th><th>Critic đổi nhãn (đúng / sai)</th>'
             '<th>Accuracy luật → nháp → cuối</th></tr></thead><tbody>')
    for tag in tags:
        cs = list(cases[tag].values())
        n = len(cs)
        hi = lambda c, k: c[k]["final_risk_level"] == "high_risk"  # noqa: E731
        ch = [c for c in cs if hi(c, "board_draft") != hi(c, "board_final")]
        good = sum(hi(c, "board_final") == (c["label"] == 1) for c in ch)
        acc = lambda f: sum(f(c) == (c["label"] == 1) for c in cs) / n  # noqa: E731
        H.append(f'<tr><td>{html.escape(cs[0]["model"])}</td>'
                 f'<td>{sum("critic" in c.get("trace", []) for c in cs)}/{n}</td>'
                 f'<td>{sum(c.get("critic_source") == "llm" for c in cs)}/{n}</td>'
                 f'<td>{sum(c.get("board_draft_source") == "llm" for c in cs)}/{n}</td>'
                 f'<td>{sum(c["critic_report"]["verdict"] == "revise" for c in cs)}/{n}</td>'
                 f'<td>{len(ch)} ({good} / {len(ch) - good})</td>'
                 f'<td>{acc(lambda c: c.get("rule_risk_level") == "high_risk"):.3f} → '
                 f'{acc(lambda c: hi(c, "board_draft")):.3f} → {acc(lambda c: hi(c, "board_final")):.3f}</td></tr>')
    H.append('</tbody></table></div>')
    return "".join(H)


CSS = """
:root{--bg:#FBFAF7;--bg2:#F3F0E9;--ink:#1F2A30;--muted:#5B6A72;--line:#E1DCD1;--card:#fff;
 --teal:#2E6F6B;--teal-soft:#DCEAE7;--warm:#B5673A;--warm-soft:#F6E7DD;--ctrl:#5E86A6;--adhd:#C0562F}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#171C1F;--bg2:#1E2428;--ink:#E7ECEE;
 --muted:#A3B0B6;--line:#33403F;--card:#20282B;--teal:#6FB5AE;--teal-soft:#23403D;--warm-soft:#3A2A22}}
:root[data-theme="dark"]{--bg:#171C1F;--bg2:#1E2428;--ink:#E7ECEE;--muted:#A3B0B6;--line:#33403F;
 --card:#20282B;--teal:#6FB5AE;--teal-soft:#23403D;--warm-soft:#3A2A22}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"IBM Plex Sans","Segoe UI",Roboto,sans-serif;line-height:1.6}
.wrap{max-width:1100px;margin:0 auto;padding:24px 16px 90px}
h1{font-family:Georgia,serif;font-weight:400;font-size:clamp(26px,4vw,40px);margin:0 0 8px;line-height:1.15}
h2{font-family:Georgia,serif;font-weight:400;font-size:clamp(21px,2.6vw,27px);margin:32px 0 10px}
h3{font-size:17px;margin:26px 0 8px;padding-bottom:4px;border-bottom:1px solid var(--line)}
h4{font-size:13px;letter-spacing:.8px;text-transform:uppercase;color:var(--teal);margin:14px 0 4px}
p{margin:0 0 10px}.mut{color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
thead th{background:var(--bg2)}.scroll{overflow-x:auto}
code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.86em;background:var(--bg2);padding:0 5px;border-radius:4px}
.badge{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.4px;color:#fff;padding:1px 8px;
 border-radius:9px;white-space:nowrap;vertical-align:1px}
.bar{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 0;margin:0 0 6px}
.bar .row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.bar button,.chip{font:inherit;font-size:13px;border:1px solid var(--line);background:var(--card);color:var(--ink);
 border-radius:8px;padding:3px 10px;cursor:pointer}
.bar button.on{background:var(--teal);color:#fff;border-color:var(--teal)}
.chips{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px;max-height:92px;overflow:auto}
.chip{font-size:12px;padding:1px 7px;border-left-width:4px}.chip.on{outline:2px solid var(--teal)}
.report{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:clamp(16px,3vw,34px);margin-top:14px}
.rhead{display:flex;flex-wrap:wrap;justify-content:space-between;gap:10px;align-items:baseline}
.flow{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:12px 0}
.flow .st{border:1px solid var(--line);border-radius:10px;padding:5px 11px;font-size:13px;background:var(--bg)}
.flow .st b{display:block;font-size:15px}.flow .ar{color:var(--muted)}
.banner{background:var(--warm-soft);border:1px solid #E5CDBB;border-radius:10px;padding:10px 14px;margin:10px 0;font-size:14px}
.sent{margin:0 0 14px}.sent .t{font-size:15.5px}
.sent .t mark{background:none;color:inherit;border-bottom:3px solid;padding:0 1px;font-family:ui-monospace,Menlo,monospace;font-size:.86em}
.nochk{font-size:12px;color:var(--muted);margin-top:2px}
.ev{border:1px solid var(--line);border-left:4px solid;border-radius:10px;background:var(--bg);padding:10px 12px;margin:8px 0 0 0}
.ev .top{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:baseline;font-size:13.5px}
.ev .why{font-size:13.5px;margin:6px 0}.ev .given{font-size:12.5px;color:var(--muted);margin:4px 0 0}
.ev .given li{margin:0}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:6px 14px;font-size:13px;margin:6px 0}
.kv div span{display:block;font-size:11px;letter-spacing:.6px;text-transform:uppercase;color:var(--muted)}
.iv{border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin:10px 0}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:14px}
.two>div{border:1px solid var(--line);border-radius:10px;padding:10px 14px;font-size:14px}
details{margin:10px 0}summary{cursor:pointer;font-weight:600}
svg.strip{width:100%;max-width:640px;display:block;margin-top:4px}
svg.strip text{font-size:10px;fill:var(--muted)}svg.strip .ax{stroke:var(--line)}
svg.strip .c{fill:var(--ctrl)}svg.strip .a{fill:var(--adhd)}svg.strip .box{fill-opacity:.16}
svg.strip .dot{fill-opacity:.75}svg.strip .med{stroke:var(--ink);stroke-width:1.4}
svg.strip .kid{stroke:var(--ink);stroke-width:2.4}svg.strip .kidt{fill:var(--ink);font-weight:700;font-size:11px}
@media print{.bar{display:none}.report{border:none;padding:0}}
"""

JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const f2 = x => x == null ? '—' : (x >= 0 ? '+' : '') + x.toFixed(2);
const nf = (x, n=3) => x == null ? '—' : Number(x).toFixed(n);
const RISK = {high_risk: 'nguy cơ cao', low_risk: 'nguy cơ thấp'};
const COL = D.status_color;
const badge = s => `<span class="badge" style="background:${COL[s]}">${esc(s)}</span>`;
let MODEL = D.models[0].tag, SID = null, ONLY_BAD = false;

function strip(f, kid) {
  const F = D.features[f]; if (!F) return '';
  const all = F.ctrl.concat(F.adhd, kid == null ? [] : [kid]).filter(v => v != null).sort((a,b)=>a-b);
  const q = p => all[Math.min(all.length-1, Math.max(0, Math.round(p*(all.length-1))))];
  let lo = q(0.01), hi = q(0.99); if (kid != null) { lo = Math.min(lo, kid); hi = Math.max(hi, kid); }
  if (hi <= lo) hi = lo + 1; const pad = (hi-lo)*0.06; lo -= pad; hi += pad;
  const W = 640, X = v => 52 + (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo) * (W - 70);
  let s = `<svg class="strip" viewBox="0 0 ${W} 112" role="img" aria-label="Phân bố ${esc(f)}">`;
  [[26, F.ctrl, 'c', 'Ctrl (22)'], [58, F.adhd, 'a', 'ADHD (28)']].forEach(([y, arr, cls, lab], k) => {
    const v = arr.filter(x => x != null).sort((a,b)=>a-b), Q = p => v[Math.round(p*(v.length-1))];
    s += `<rect class="box ${cls}" x="${X(Q(.25))}" y="${y-9}" width="${Math.max(1, X(Q(.75))-X(Q(.25)))}" height="18"/>`;
    s += `<line class="med" x1="${X(Q(.5))}" x2="${X(Q(.5))}" y1="${y-9}" y2="${y+9}"/>`;
    v.forEach((x, i) => { const j = ((i*7919 + k*31) % 11 - 5); s += `<circle class="dot ${cls}" cx="${X(x)}" cy="${y+j}" r="2.4"/>`; });
    s += `<text x="0" y="${y+4}">${lab}</text>`;
  });
  s += `<line class="ax" x1="52" x2="${W-18}" y1="80" y2="80"/>`;
  for (let i = 0; i <= 4; i++) { const v = lo + (hi-lo)*i/4, x = X(v);
    s += `<line class="ax" x1="${x}" x2="${x}" y1="78" y2="83"/><text x="${x}" y="95" text-anchor="middle">${+v.toPrecision(3)}</text>`; }
  if (kid != null) { const x = X(kid);
    s += `<line class="kid" x1="${x}" x2="${x}" y1="10" y2="80"/>`;
    s += `<text class="kidt" x="${Math.min(W-90, x+4)}" y="109">trẻ = ${+kid.toPrecision(4)}</text>`; }
  return s + '</svg>';
}

function why(c) {
  const F = D.features[c.f];
  if (c.inferred) {
    const base = c.s === 'NGƯỢC CHIỀU' ? `câu văn nói ${c.pol > 0 ? '"cao / tăng"' : '"thấp / giảm"'} nhưng trẻ <b>${c.z >= 0 ? 'cao hơn' : 'thấp hơn'}</b> nhóm chứng ${Math.abs(c.z).toFixed(2)} SD`
               : c.s === 'KHÔNG ỦNG HỘ' ? `trẻ chỉ lệch ${f2(c.z)} SD — trong dải bình thường của nhóm chứng`
               : `trẻ lệch ${f2(c.z)} SD so với nhóm chứng`;
    return `<i>Suy ra từ cụm từ «${esc(c.phrase)}» — LLM không nêu tên đặc trưng.</i> Đặc trưng gần nhất: ${base}.`;
  }
  if (c.s === 'TÊN KHÔNG CÓ') return F ? `Đặc trưng <code>${c.f}</code> có trong dữ liệu nhưng <b>Specialist không hề đưa nó cho LLM</b> — LLM tự lấy tên này ra.`
                                      : `Không có đặc trưng nào tên <code>${esc(c.f)}</code> trong dữ liệu — LLM viết tắt hoặc gộp tên thật rồi gán nhận định cho nó.`;
  if (c.s === 'SỐ SAI') return `Con số LLM trích (${c.q.join(', ')}) không khớp bất kỳ số nào Specialist đưa cho nó.`;
  if (c.s === 'KHÔNG ĐÁNH GIÁ') return 'Câu này nói về độ tin cậy / bằng chứng trái chiều, không phải khẳng định lâm sàng — không chấm.';
  const zz = c.zg != null ? c.zg : c.z, src = c.zg != null ? ' (z Specialist đưa cho LLM)' : '';
  const side = zz == null ? '' : (zz >= 0 ? 'cao hơn' : 'thấp hơn');
  if (c.nm) return c.s === 'ỦNG HỘ' ? `Câu nói chỉ số này bình thường; trẻ lệch ${f2(zz)} SD${src} — khớp.`
                                   : `Câu nói chỉ số này bình thường, nhưng trẻ lệch ${f2(zz)} SD${src} — không khớp.`;
  const said = c.pol > 0 ? '"cao / tăng"' : c.pol < 0 ? '"thấp / giảm"' : null;
  if (c.s === 'NGƯỢC CHIỀU') return `Câu văn nói ${said} nhưng trẻ <b>${side}</b> nhóm chứng ${Math.abs(zz).toFixed(2)} SD${src} — chiều ngược với dữ liệu.`;
  if (c.s === 'ỦNG HỘ' && !said) return `Câu văn không nêu chiều; trẻ lệch ${f2(zz)} SD${src} so với nhóm chứng — đủ lớn để coi là bất thường.`;
  if (c.s === 'KHÔNG ỦNG HỘ') return `Trẻ chỉ lệch ${f2(zz)} SD${src} so với nhóm chứng — nằm trong dải bình thường (|z| &lt; 0,5), nhưng được nêu như bằng chứng bất thường.`;
  if (c.s === 'NÓI QUÁ') return `Câu dùng từ mạnh trong khi độ lệch của trẻ (z = ${f2(c.z)}) hoặc khác biệt nhóm (d = ${f2(F && F.d)}) nhỏ.`;
  return `Khớp dữ liệu: trẻ ${side} nhóm chứng ${zz == null ? '' : Math.abs(zz).toFixed(2) + ' SD' + src}${said ? ', đúng chiều câu văn nói' : ''}.`;
}

function chbox(ch) {
  const bad = ch.items.some(i => !i.ok);
  const fmt = i => i.k === 'nhãn' ? `${RISK[i.said]} (thật: ${RISK[i.real]})` : `${i.said} (thật: ${nf(i.real, 2)})`;
  return `<div class="ev" style="border-left-color:${bad ? COL['SỐ SAI'] : 'var(--teal)'}"><div class="top">
    ${ch.items.length ? badge(bad ? 'SỐ SAI' : 'ỦNG HỘ') : ''} <b>Kênh ${esc(ch.ch)}</b>
    <span class="mut">Specialist: risk ${nf(ch.risk, 2)} · phân vị ${nf(ch.pct, 2)} · ${RISK[ch.label]} · confidence ${nf(ch.conf, 2)} · chất lượng dữ liệu ${nf(ch.dq, 2)}</span></div>`
    + (ch.items.length ? `<div class="why">LLM nói: ${ch.items.map(i => `${i.k} = ${fmt(i)} ${i.ok ? '✓' : '✗'}`).join(' · ')}</div>` : '') + '</div>';
}

function evbox(c) {
  const F = D.features[c.f], g = (D.given[SID] || {})[c.f] || [];
  let h = `<div class="ev" style="border-left-color:${COL[c.s]}${c.inferred ? ';border-left-style:dashed' : ''}"><div class="top">${badge(c.s)}${c.inferred ? ' <span class="badge" style="background:#7C878C">suy ra</span>' : ''} <code>${esc(c.f)}</code>`;
  if (F && F.desc) h += `<span class="mut">${esc(F.desc)}</span>`;
  h += '</div>';
  h += `<div class="why">${why(c)}</div>`;
  if (F) {
    h += `<div class="kv"><div><span>giá trị của trẻ</span>${c.v == null ? '—' : +c.v.toPrecision(4)}</div>`
       + `<div><span>TB ± SD nhóm chứng</span>${+F.m.toPrecision(3)} ± ${+F.sd.toPrecision(3)}</div>`
       + `<div><span>z so với 22 Ctrl</span>${f2(c.z)}</div>`
       + (c.zg != null ? `<div><span>z Specialist đưa LLM (Ctrl fold train)</span>${f2(c.zg)}</div>` : '')
       + `<div><span>Cohen's d ADHD − Ctrl</span>${f2(F.d)}</div>`
       + `<div><span>AUC riêng đặc trưng</span>${nf(Math.max(F.auc, 1-F.auc), 2)} ${F.auc >= .5 ? '(ADHD cao hơn)' : '(ADHD thấp hơn)'}</div></div>`;
    h += strip(c.f, c.v);
  }
  if (g.length) h += `<div class="given">Specialist đã đưa cho LLM:<ul>${g.map(x => `<li>${esc(x)}</li>`).join('')}</ul></div>`;
  return h + '</div>';
}

function sentence(it) {
  let t = esc(it.t);
  it.c.forEach(c => { const k = c.inferred ? esc(c.phrase) : esc(c.f);
    t = t.split(k).join(`<mark style="border-color:${COL[c.s]}${c.inferred ? ';border-bottom-style:dashed;font-family:inherit;font-size:1em' : ''}">${k}</mark>`); });
  let h = `<div class="sent"><div class="t">${t}</div>`;
  const chs = it.ch || [];
  if (!it.c.length && !chs.length) h += `<div class="nochk">Câu không nêu đặc trưng hay kênh cụ thể nào — không có dữ liệu để đối chiếu.</div>`;
  chs.forEach(ch => h += chbox(ch));
  it.c.forEach(c => h += evbox(c));
  return h + '</div>';
}

function boardBody(b) {
  let h = '<h3>2. Lập luận tổng hợp</h3>' + b.rationale.map(sentence).join('');
  h += '<h3>3. Bằng chứng hội tụ</h3>' + (b.converging.map(sentence).join('') || '<p class="mut">(trống)</p>');
  h += '<h3>4. Bằng chứng trái chiều</h3>' + (b.conflicting.map(sentence).join('') || '<p class="mut">(trống)</p>');
  h += '<h3>5. Đề xuất can thiệp</h3>' + (b.interventions.map((x, i) =>
        `<div class="iv"><h4>${i+1}. ${esc(x.focus)} · ưu tiên ${esc(x.prio)}</h4>`
        + '<p class="mut" style="margin:0">Lý do</p>' + sentence(x.reason)
        + '<p class="mut" style="margin:0">Hành động đề xuất</p>' + sentence(x.action) + '</div>').join('')
        || '<p class="mut">(không có đề xuất)</p>');
  h += '<h3>6. Bất định và giới hạn</h3>' + b.uncertainty.map(sentence).join('');
  return h;
}

function critic(r) {
  const c = r.critic, d = r.draft, f = r.final;
  let h = `<h3>7. Quá trình can thiệp của Critic</h3>`;
  h += `<p>Critic ${r.critic_src === 'llm' ? 'dùng LLM' : '<b>không gọi được LLM — chỉ chạy bộ luật</b>'} và kết luận
        <b>${c.verdict === 'revise' ? 'YÊU CẦU SỬA' : 'CHO QUA'}</b>. ${esc(c.comment)}</p>`;
  h += `<div class="scroll"><table><thead><tr><th>Nguồn</th><th>Mức</th><th>Vấn đề</th><th>Bằng chứng Critic nêu</th><th>Board phải làm</th></tr></thead><tbody>`
     + c.issues.map(i => `<tr><td>${i.source === 'rules' ? 'luật' : 'LLM'}</td><td>${esc(i.severity)}<br><span class="mut">${esc(i.issue_type)}</span></td>`
        + `<td>${esc(i.message)}</td><td>${esc(i.evidence)}</td><td>${esc(i.required_board_action)}</td></tr>`).join('') + '</tbody></table></div>';
  if (r.revision) {
    const changed = d.risk !== f.risk;
    h += `<h4>Board đã sửa gì</h4><p>Kết luận: <b>${RISK[d.risk]}</b> → <b>${RISK[f.risk]}</b>${changed ? ' — <b>Critic đã đổi nhãn</b>' : ' (giữ nguyên)'} ·
          độ tin cậy ${nf(d.conf, 2)} → ${nf(f.conf, 2)} · đồng thuận ${esc(d.agree)} → ${esc(f.agree)}.</p>`;
    h += `<div class="two"><div><h4>Lập luận — bản nháp</h4>${esc(d.rationale.map(x => x.t).join(' '))}</div>`
       + `<div><h4>Lập luận — bản cuối</h4>${esc(f.rationale.map(x => x.t).join(' '))}</div></div>`;
    h += `<details><summary>Toàn văn bản nháp kèm đối chiếu</summary>${boardBody(d)}</details>`;
  } else h += '<p>Critic cho qua — bản nháp được giữ nguyên làm báo cáo cuối.</p>';
  return h;
}

function appendix() {
  const S = D.specialist[SID] || [];
  let h = '<h3>8. Phụ lục — dữ liệu gốc của ba kênh (tầng luật, không LLM)</h3>'
        + '<p class="mut">Đây là toàn bộ bằng chứng Specialist đưa cho Board. Mọi câu của LLM phía trên phải truy được về đây.</p>';
  S.forEach(ch => {
    h += `<h4>${esc(ch.name)} · risk ${nf(ch.risk, 2)} · phân vị ${nf(ch.pct, 2)} · ${RISK[ch.label]} · confidence ${nf(ch.conf, 2)} · chất lượng dữ liệu ${nf(ch.dq, 2)}</h4>`;
    ch.ev.forEach(e => h += `<div class="ev" style="border-left-color:var(--line)"><div class="top"><code>${esc(e.f)}</code>
        <span class="mut">SHAP ${e.shap >= 0 ? '+' : ''}${e.shap.toFixed(3)} (${esc(e.dir)} = tác động lên điểm nguy cơ, không phải cao/thấp) · ổn định ${e.stab.toFixed(2)} · z trẻ ${f2(e.z)}</span></div>${strip(e.f, e.v)}</div>`);
    ch.loc.forEach(l => h += `<div class="ev" style="border-left-color:${l.s ? COL[l.s] : 'var(--line)'}"><div class="top">${l.s ? badge(l.s) : ''} <code>${esc(l.f)}</code>
        <span class="mut">${esc(l.cond)} / ${esc(l.phase)} · z ${f2(l.zc)} · n = ${l.n} trial · mức "${esc(l.sev)}"</span></div>
        <div class="why">Câu mô tả của Specialist: «${esc(l.note)}» — ${l.s === 'ỦNG HỘ' ? 'khớp dữ liệu.' : l.s === 'NGƯỢC CHIỀU' ? '<b>ngược chiều z</b>.' : '<b>|z| &lt; 0,5, trẻ bình thường ở chỉ số này</b>.'}</div>${strip(l.f, l.v)}</div>`);
  });
  return h;
}

function report() {
  const r = (D.reports[SID] || {})[MODEL];
  if (!r) { $('#report').innerHTML = '<p class="mut">Model này chưa có báo cáo cho trẻ này.</p>'; return; }
  const f = r.final, ok = (f.risk === 'high_risk') === (r.label === 1);
  const cnt = Object.entries(f.counts).filter(([, v]) => v).map(([k, v]) => `${badge(k)} ${v}`).join(' &nbsp;');
  let h = `<div class="report"><div class="rhead"><div><div class="mut">BÁO CÁO SÀNG LỌC · ${esc(r.model)}</div>
      <h2 style="margin:2px 0">Trẻ ${SID} — nhóm thật ${esc(D.groups[SID])}</h2></div>
      <div style="font-size:18px;font-weight:700;color:${ok ? 'var(--teal)' : 'var(--adhd)'}">${ok ? 'KẾT LUẬN ĐÚNG' : 'KẾT LUẬN SAI'}</div></div>`;
  h += `<div class="flow"><div class="st">Tầng luật<b>${RISK[r.rule] || '?'}</b></div><span class="ar">→</span>
      <div class="st">Board nháp (${r.draft_src === 'llm' ? 'LLM' : 'luật'})<b>${RISK[r.draft.risk]}</b></div><span class="ar">→</span>
      <div class="st">Critic (${r.critic_src === 'llm' ? 'LLM' : 'luật'})<b>${r.critic.verdict === 'revise' ? 'yêu cầu sửa' : 'cho qua'}</b></div><span class="ar">→</span>
      <div class="st">Báo cáo cuối<b>${RISK[f.risk]}</b></div></div>`;
  if (r.draft_src !== 'llm') h += '<div class="banner"><b>Board không gọi được LLM</b> ở ca này — báo cáo dưới đây do luật sinh ra, không phải lời giải thích của LLM.</div>';
  h += `<p class="mut">Đối chiếu tự động các câu có tên đặc trưng: ${cnt || 'không có câu nào nêu tên đặc trưng'}</p>`;
  h += `<h3>1. Kết luận và khuyến nghị</h3><div class="kv"><div><span>kết luận</span><b>${RISK[f.risk]}</b></div>
      <div><span>độ tin cậy</span>${nf(f.conf, 2)}</div><div><span>mức đồng thuận 3 kênh</span>${esc(f.agree)}</div>
      <div><span>điểm hợp nhất (luật)</span>${nf(f.wr, 3)}</div></div>` + f.recommendation.map(sentence).join('');
  h += boardBody(f) + critic(r) + appendix() + '</div>';
  $('#report').innerHTML = h;
}

function nav() {
  $('#models').innerHTML = D.models.map(m => `<button data-m="${m.tag}" class="${m.tag === MODEL ? 'on' : ''}">${esc(m.name)}</button>`).join('')
    + `<label style="font-size:13px;margin-left:8px"><input type="checkbox" id="bad" ${ONLY_BAD ? 'checked' : ''}> chỉ ca có câu bị gắn cờ</label>`;
  const sids = Object.keys(D.reports).map(Number).sort((a, b) => a - b).map(String);
  const chips = sids.filter(s => D.reports[s][MODEL]).map(s => {
    const r = D.reports[s][MODEL], ok = (r.final.risk === 'high_risk') === (r.label === 1);
    const bad = Object.entries(r.final.counts).filter(([k]) => k !== 'ỦNG HỘ').reduce((a, [, v]) => a + v, 0);
    if (ONLY_BAD && !bad) return '';
    return `<button class="chip ${s === SID ? 'on' : ''}" data-s="${s}" style="border-left-color:${ok ? 'var(--teal)' : 'var(--adhd)'}"
            title="${ok ? 'đúng' : 'sai'} · ${bad} câu bị gắn cờ">trẻ ${s}${bad ? ' · ' + bad : ''}</button>`;
  }).join('');
  $('#chips').innerHTML = chips;
  if (!SID || !D.reports[SID] || !D.reports[SID][MODEL]) SID = (sids.find(s => D.reports[s][MODEL]) || null);
}

document.addEventListener('click', e => {
  const m = e.target.closest('[data-m]'), s = e.target.closest('[data-s]');
  if (m) { MODEL = m.dataset.m; nav(); report(); }
  if (s) { SID = s.dataset.s; nav(); report(); try { history.replaceState(null, '', '#' + SID + '-' + MODEL); } catch (_) {} window.scrollTo({top: $('#reader').offsetTop - 8}); }
});
document.addEventListener('change', e => { if (e.target.id === 'bad') { ONLY_BAD = e.target.checked; nav(); } });
(() => { const h = (location.hash || '').slice(1).split('-'); if (h[0]) SID = h[0]; if (h[1] && D.models.some(m => m.tag === h[1])) MODEL = h[1]; nav(); report(); })();
"""


def render(tags, cases, audits, notes, stats, rows, summaries, out):
    payload = build_payload(tags, cases, audits, notes, stats, rows, summaries)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    legend = " ".join(f'<span class="badge" style="background:{c}">{s}</span>'
                      for s, c in payload["status_color"].items())
    page = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Báo cáo agent và dữ liệu</title><style>{CSS}</style></head><body><div class="wrap">
<h1>Lời giải thích của agent, đối chiếu với dữ liệu gốc</h1>
<p>Mỗi ca là toàn văn báo cáo cuối của Board (kiến trúc can thiệp MacDys), tách từng câu. Câu nào nêu tên đặc trưng
được đặt cạnh khung bằng chứng: phân bố thật của đặc trưng đó ở 22 trẻ Ctrl (xanh) và 28 trẻ ADHD (cam), vạch đen là
trẻ đang xét, cùng số liệu Specialist đã đưa cho LLM và lý do gắn nhãn. <b>z</b> = độ lệch của trẻ so với nhóm chứng
(đơn vị SD) · <b>d</b> = Cohen's d ADHD − Ctrl · <b>AUC</b> = mức tách nhóm của riêng đặc trưng.</p>
<p>{legend}</p>
<p class="mut">Nhãn tự động là sàng lọc thô bằng từ khoá tiếng Việt — biểu đồ và số liệu đi kèm để người đọc tự phán xét.
Dùng nhãn của cả 50 trẻ để vẽ là chủ ý: đây là công cụ kiểm toán, không phải đầu vào của model.</p>
{overview_html(tags, cases, audits, notes, summaries)}
<div class="bar" id="reader"><div class="row" id="models"></div><div class="chips" id="chips"></div></div>
<div id="report"></div></div>
<script type="application/json" id="data">{data}</script>
<script>{JS}</script></body></html>"""
    out.write_text(page, encoding="utf8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["nemotron", "gptoss", "glm"])
    ap.add_argument("--root", default="outputs/exp_mas_trace_macdys")
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--out", default="outputs/agent_vs_data.html")
    ap.add_argument("--suffix", default="", help="hậu tố file kiểm toán: claims_audit<suffix>.csv — không ghi đè lượt cũ")
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    stats = feature_stats(df)
    rows = {int(r.subject): r for _, r in df.iterrows()}

    cases, audits, notes, summaries = {}, {}, {}, {}
    tags = []
    for tag in args.tags:
        d = Path(args.root) / tag
        if (d / "cases.json").exists():
            cases[tag] = {int(v["subject_id"]): v for v in json.loads((d / "cases.json").read_text()).values()}
        else:
            cases[tag] = {int(json.loads(p.read_text())["subject_id"]): json.loads(p.read_text())
                          for p in sorted((d / "cases").glob("subject_*.json"))}
        if not cases[tag]:
            print(f"bỏ qua {tag}: chưa có ca nào")
            continue
        tags.append(tag)
        audits[tag] = {s: audit_case(c, stats, rows[s]) for s, c in cases[tag].items()}
        notes[tag] = {s: audit_specialist_notes(c) for s, c in cases[tag].items()}
        sp = d / "summary.json"
        summaries[tag] = json.loads(sp.read_text()) if sp.exists() else {
            "model": next(iter(cases[tag].values()))["model"]}

    flat = [dict(tag=t, subject=s, **{k: v for k, v in c.items() if k != "text"}, text=c["text"])
            for t in tags for s, a in audits[t].items() for c in a]
    pd.DataFrame(flat).to_csv(Path(args.root) / f"claims_audit{args.suffix}.csv", index=False)
    nflat = [dict(subject=s, **x) for s, lst in notes[tags[0]].items() for x in lst]
    pd.DataFrame(nflat).to_csv(Path(args.root) / f"specialist_notes_audit{args.suffix}.csv", index=False)

    render(tags, cases, audits, notes, stats, rows, summaries, Path(args.out))
    for t in tags:
        cl = [c for a in audits[t].values() for c in a if not c["meta"]]
        print(t, len(cases[t]), "ca,", len(cl), "mệnh đề:", dict(Counter(c["status"] for c in cl)))
    print("ghi:", args.out, f"({Path(args.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
