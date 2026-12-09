"""
Kiểm tra bằng luật: câu Board viết có khớp CHIỀU và ĐỘ LỚN mà Specialist đã đưa không.

Critic dùng module này để sinh issue cụ thể ("câu X nói 'tăng mạnh' nhưng Specialist báo trong
dải bình thường, z = +0,21") thay vì chỉ nhận xét chung. Chỉ dùng số liệu Specialist đã đưa cho
Board (`data_deviation`, `contrast`) — KHÔNG dùng dữ liệu gốc hay nhãn — nên Critic không có
thông tin mà hệ ngoài đời không có.

Ba loại lỗi (đo trên 150 ca Nemotron, đây là nguồn phóng đại còn lại sau khi sửa Specialist):
  direction   câu nói "cao / tăng" mà Specialist báo THẤP hơn nhóm chứng (hoặc ngược lại)
  normal      Specialist báo TRONG DẢI BÌNH THƯỜNG mà câu vẫn nêu như cao / thấp bất thường
  strength    dùng từ mạnh ("rõ rệt", "mạnh", "đáng kể"...) khi |z| < 1,5

Bộ chấm dùng cho báo cáo (scripts/viz_agent_vs_data.py) là bộ RIÊNG, đối chiếu với dữ liệu gốc
của 22 Ctrl — không import module này, để việc chấm không trùng với thứ Critic đã ép Board sửa.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

FEAT_RE = re.compile(r"\b((?:pupil|gaze|behav)_[a-z0-9_]+)")
BOUND = (r",\s|;| nhưng | tuy | song | trong khi | mâu thuẫn| trái với| so với|\bbut\b|\bwhile\b|\bwhereas\b"
         r"|\balthough\b|\bthough\b|\bhowever\b|\bin contrast\b|\bopposed by\b")
UP = re.compile(r"cao|tăng|lớn|nhiều hơn|mạnh hơn|dao động|higher|increase|above|elevated|greater|larger|more\b|"
                r"stronger|exceed|↑")
DOWN = re.compile(r"thấp|giảm|sụt|dập|kém|yếu|ít hơn|nhỏ hơn|lower|decrease|below|reduced|smaller|less\b|fewer|"
                  r"weaker|diminish|blunted|↓")
NORMAL = re.compile(r"bình thường|trong (?:giới hạn|dải)|normal range|within (?:the )?normal|near (?:the )?control mean|"
                    r"comparable to controls|similar to controls|typical of controls|gần trung bình", re.I)
STRONG = re.compile(r"rõ rệt|rõ ràng|mạnh mẽ|đáng kể|nổi bật|rất cao|rất thấp|nghiêm trọng|vượt trội|cực kỳ|"
                    r"tăng mạnh|giảm mạnh|marked|significant|substantial|strongly|severe|dramatic|greatly|considerabl|"
                    r"pronounced|extreme|very high|very low|highly elevated", re.I)
# phần KHÔNG nói về giá trị của trẻ: nhãn mức độ, tác động SHAP, điều kiện nhiệm vụ
NOISE = re.compile(r"\((?:mức|độ lệch)[^)]*\)|độ lệch (?:nhỏ|vừa|lớn)|mức (?:high|medium|low|cao|thấp|vừa)"
                   r"|(?:đẩy|kéo) điểm nguy cơ \w+|nguy cơ (?:cao|thấp)|risk_(?:up|down)|shap[^,;)]*"
                   r"|(?:khi|lúc|dưới|ở|với)\s+(?:mức\s+)?tải(?:\s+(?:nhớ|nhận thức))?\s+(?:tăng|cao|thấp)"
                   r"|tải(?:\s+nhớ)?\s+(?:cao|thấp)|load_(?:high|low)|nhiễu cảm xúc|(?:cao|thấp) hơn \d+/\d+ (?:trẻ )?\S+"
                   r"|(?:higher|lower) than \d+/\d+ (?:control )?\S+|(?:pushes|pulls) the risk score \w+|"
                   r"(?:under|at|with) (?:high|low) (?:memory )?load|(?:high|low) load|emotional distract\w*|"
                   r"deviation (?:small|moderate|large)|risk (?:up|down)\b"
                   r"|z\s*[=<>]\s*[+\-−]?[\d.,]+|ổn định\s*[=<>]\s*[\d.,]+", re.I)
# "không thay đổi rõ rệt", "không đáng kể" = phủ định, không phải dùng từ mạnh
NEG_STRONG = re.compile(r"(?:không|chưa|not|no|without)\s+(?:\S+\s+){0,3}(?:rõ rệt|rõ ràng|đáng kể|mạnh|"
                        r"significant|marked|substantial|strong)", re.I)
# chữ Trung / Nhật / Nga / Thái / Hàn trong báo cáo tiếng Việt: Nemotron chèn vào ~6% câu (65/150 ca) —
# và phần đó lọt khỏi mọi kiểm tra chiều / từ mạnh (vd. "显著低于患病组" = "thấp hơn RÕ RỆT so với nhóm bệnh").
# output phải 100% tiếng Anh -> chữ Việt có dấu cũng là lỗi ngôn ngữ (Board hay chép câu tiếng Việt)
FOREIGN = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\u0400-\u04ff\u0e00-\u0e7f\uac00-\ud7af"
                     r"ăâđêôơưĂÂĐÊÔƠƯ\u0300-\u0323\u1ea0-\u1ef9]")
# nhóm so sánh bị gọi sai: z luôn so với NHÓM CHỨNG
WRONG_REF = re.compile(r"clinical group|than (?:the )?clinical|nhóm (?:clínical|clinical|bệnh|lâm sàng)|患病|病人组|"
                       r"patient group|(?:hơn|than) (?:nhóm )?ADHD group", re.I)
DISPERSION = {"gaze_fix_stability_probe", "gaze_fix_stability_distractor"}
STRONG_MIN_Z = 1.5


def _polarity(text: str, feature: str) -> int:
    t = NOISE.sub(" ", text.lower())
    t = re.sub(r"không (?:tăng|giãn|cao)(?: thêm| đủ)?|(?:not|no|fails? to) (?:increase|dilate|rise)\w*", " giảm ", t)
    if feature in DISPERSION:   # độ PHÂN TÁN: "kém ổn định" = giá trị cao
        t = re.sub(r"kém ổn định|không ổn định|mất ổn định|less stable|unstable fixation|more dispersed", " cao ", t)
        t = re.sub(r"ổn định hơn|more stable|less dispersed", " thấp ", t)
    up, down = bool(UP.search(t)), bool(DOWN.search(t))
    return 1 if up and not down else (-1 if down and not up else 0)


def _clause(text: str, start: int, end: int) -> str:
    """Mệnh đề của một đặc trưng: từ ranh giới gần nhất phía trước tới ranh giới phía sau;
    đi qua dấu phẩy nếu sau đó là một tên đặc trưng khác (danh sách 'A, B cao hơn')."""
    head = re.split(BOUND, text[:start])[-1]
    head = FEAT_RE.split(head)[-1] if FEAT_RE.search(head) else head
    rest = text[end:]
    tail = rest
    for m in re.finditer(BOUND, rest):
        if FEAT_RE.match(re.sub(r"^(?:and|or|và|hoặc)\s+", "", rest[m.end():].lstrip())):
            continue
        tail = rest[:m.start()]
        break
    return head + text[start:end] + tail


def evidence_index(reports) -> Dict[str, Tuple[str, float]]:
    """feature -> (data_deviation, z) từ báo cáo Specialist (phát hiện định vị ưu tiên hơn top evidence)."""
    idx: Dict[str, Tuple[str, float]] = {}
    for r in reports:
        for e in r.top_evidence:
            if e.contrast is not None:
                idx[e.feature] = (e.data_deviation, float(e.contrast))
        for f in r.localized_findings:
            idx[f.metric] = (f.data_deviation, float(f.contrast))
    return idx


VI = {"higher": "HIGHER than controls", "lower": "LOWER than controls", "within_normal": "WITHIN THE NORMAL RANGE"}


def check_board_text(sentences: List[str], reports) -> List[dict]:
    """Trả danh sách lỗi: {kind, feature, sentence, deviation, z}.
    kind: direction | normal | strength | language | reference"""
    idx = evidence_index(reports)
    out, seen = [], set()
    for sent in sentences:
        if FOREIGN.search(sent):
            out.append({"kind": "language", "feature": "", "sentence": sent.strip()[:220], "deviation": "", "z": 0.0})
            continue   # câu ngoại ngữ: không đọc được chiều -> chỉ yêu cầu viết lại bằng tiếng Việt
        if WRONG_REF.search(sent):
            out.append({"kind": "reference", "feature": "", "sentence": sent.strip()[:220], "deviation": "", "z": 0.0})
        for m in FEAT_RE.finditer(sent):
            f = m.group(1)
            if f not in idx or (f, sent) in seen:
                continue
            dev, z = idx[f]
            clause = _clause(sent, m.start(), m.end())
            low = clause.lower()
            if (re.search(r"stability|n_trials|dưới \d+ trial|ít trial|fewer than \d+ trials|few trials", low)
                    or (re.search(r"shap", low) and re.search(r"ổn định|stabil", low))):
                continue   # câu nói về độ tin cậy của bằng chứng (SHAP kém ổn định, ít trial), không phải giá trị của trẻ
            pol = _polarity(clause, f)
            normal_claim = bool(NORMAL.search(low))
            kind = None
            # câu nước đôi "thấp hơn hoặc bình thường" vẫn sai chiều nếu Specialist báo CAO -> không miễn vì 'bình thường'
            if dev in ("higher", "lower") and pol and pol != (1 if dev == "higher" else -1):
                kind = "direction"
            elif dev == "within_normal" and pol and not normal_claim:
                kind = "normal"
            elif (STRONG.search(clause) and abs(z) < STRONG_MIN_Z and not normal_claim
                  and not NEG_STRONG.search(clause)):
                kind = "strength"
            if kind:
                seen.add((f, sent))
                out.append({"kind": kind, "feature": f, "sentence": sent.strip()[:220], "deviation": dev, "z": z})
    return out


def board_sentences(board) -> List[str]:
    parts = [board.integrated_rationale, board.uncertainty_note, board.recommendation,
             *board.converging_evidence, *board.conflicting_evidence,
             *(s.reason for s in board.intervention_suggestions)]
    return [s for p in parts for s in re.split(r"(?<=[.;])\s+", p or "") if s.strip()]
