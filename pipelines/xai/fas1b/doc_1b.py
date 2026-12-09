"""Bộ tách & chấm sự kiện cho báo cáo Reporter v4 của pipeline 1b (FActScore-style).

Bốn lỗi của bộ chấm cũ đã đo được, và cách bộ này xử lý:

| Lỗi cũ | Cách xử lý |
|---|---|
| Số đối chứng bị chấm như số của trẻ | mỗi cặp `(trẻ against đối chứng)` là MỘT sự kiện, phải khớp cả hai số |
| Mọi số so với mọi mã E được dẫn | gán cặp → mã bằng KHỚP GIÁ TRỊ trong phạm vi cả mục, không theo vị trí |
| Số âm mất dấu trừ; `about N%` bị coi là giá trị feature | giữ dấu; `about N%` là tỉ trọng pha, so với `seq_net_phases` |
| Feature thiếu giá trị trong C bị gán NS | gán UK (không kiểm được), báo riêng |

Hai định dạng câu của v4 (đều phải chấm được):

  A. `Mô tả — higher than 18 of 18 control children: child 148%,
      control children 67% (most between 50% and 81%) [E1].`
  B. `Mô tả: 183 units vs typical 346 units, lower than 14 of 18 [E2].`

Phạm vi gán mã là CẢ MỤC (observations/against/other_observations), không phải
một câu: v4 hay dồn mã xuống cuối đoạn (`... [E14][E15].`), nên gán theo câu sẽ
báo nhầm "không dẫn mã".

Hướng KHÔNG được suy từ "more = số lớn": có feature đảo nghĩa (`gaze_levy_alpha_pdf`
thấp = nhiều cú nhảy dài). Vì vậy hướng được so với chính bảng `DIRECTION` của
Reporter (C giữ `phrases`), và chỉ chấm khi câu có từ so sánh rõ ràng.

Nhãn: S / NS / UK. f = S/(S+NS) là precision CÓ ĐIỀU KIỆN trên phần kiểm được;
UK báo riêng, kèm cận bảo thủ S/(S+NS+UK). Điểm này đo mức khớp với nguồn bằng
chứng của chính ca — KHÔNG đo "đúng chẩn đoán" và không có gold lâm sàng.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------- biểu thức

CITE = re.compile(r"\[(E\d+)\]")

NUM = r"-?\d+(?:[.,]\d+)?"
UNIT = r"(?:%|units?|px|ms|milliseconds?|blinks per minute|per minute|turns?)"

# "98 units vs typical 346 units"; cho phép vài chữ đệm ("53 units after answering against 158")
PAIR = re.compile(
    rf"(?P<c>{NUM})\s*{UNIT}?(?:\s+[a-z]{{2,}}){{0,4}}\s*"
    r"(?:against|vs\.?|versus|compared with)\s*"
    r"(?:typical\s+)?"
    rf"(?P<t>{NUM})\s*{UNIT}?",
    re.I,
)
# dạng A: "child 148%, control children 67%"
PAIR2 = re.compile(
    rf"child\s+(?P<c>{NUM})\s*{UNIT}?\s*,\s*"
    rf"control(?:\s+children)?\s+(?P<t>{NUM})\s*{UNIT}?",
    re.I,
)
RANGE = re.compile(rf"most between\s+({NUM})\s*{UNIT}?\s+and\s+({NUM})", re.I)
RANK = re.compile(
    r"(higher|lower)\s+than\s+(?:all\s+|any\s+|most\s+)?(\d+)\s*(?:of|/)?\s*(\d+)?",
    re.I,
)
PHASE_NUM = re.compile(rf"about\s+({NUM})\s*%")

PHASE_HINT = {
    "feedback": ("after answering", "after the answer", "post-answer", "answer period", "feedback"),
    "distractor": ("distracting picture", "distractor"),
    "delay": ("pause after the dots", "post-dot pause", "short pause", "after the dots"),
    "encoding": ("memoris", "encoding", "viewing the dots", "while the dots"),
    "probe": ("recall phase", "recalling", "answer time", "while answering", "at retrieval", "recall"),
}

# chỉ từ SO SÁNH; tính từ trần ("short pause", "high peak") là tên feature, không phải hướng
CMP_UP = (
    "more", "higher", "highest", "greater", "greatest", "larger", "largest",
    "bigger", "biggest", "stronger", "strongest", "faster", "fastest",
    "longer", "longest", "wider", "widest", "increased", "rose", "rises",
    "exceeds", "above", "further", "farther",
)
CMP_DOWN = (
    "less", "lower", "lowest", "smaller", "smallest", "fewer", "fewest",
    "weaker", "weakest", "shorter", "shortest", "narrower", "narrowest",
    "reduced", "decreased", "blunted", "below", "closer",
)
# tính từ mà "more/less" đảo nghĩa tuỳ feature (steady/regular/slow…) -> không đoán
AMBIG = (
    "slow", "stead", "stable", "regular", "consistent", "efficient", "accurate",
    "better", "quick", "rapid", "frequent", "often", "even",
)
HEDGE = ("barely", "hardly", "slightly", "somewhat", "roughly", "nearly", "almost")
EQUIV = re.compile(
    r"changed little|about as much|about the same|similar|comparable|no different|"
    r"did not differ|roughly the same|as much as|within the usual range|usual range",
    re.I,
)
PLURAL_PHASE = re.compile(r"these phases|both phases|two phases|the phases", re.I)

LINK_POS = re.compile(
    r"matches? the pattern (?:often |sometimes )?seen in ADHD|ADHD[- ]like|"
    r"points? (?:toward|to|towards) ADHD|push(?:es|ing|ed)?[^.;]{0,40}(?:toward|to|towards) ADHD|"
    r"consistent with ADHD|more ADHD", re.I)
LINK_DEV = re.compile(r"looks? like typically developing children|typical(?:ly)? developing|"
                      r"points? away from ADHD|against ADHD", re.I)
LINK_NONE = re.compile(r"no clear link|not clearly? link|neither links?|does not clearly link|"
                       r"no clear (?:link|relationship)|unrelated to ADHD|not specific", re.I)
LINK_HEDGE = re.compile(r"\bmay\b|\bmight\b|\bcould\b|suggest\w*|possibl", re.I)
MODEL_WORD = re.compile(r"\bmodel\b|\bscore\b|\bcontribution\b", re.I)
MODEL_TALK = re.compile(r"\bmodel\b|\bscore\b|\bcontribution\b|pushing", re.I)

SECTION_FIELDS = ("observations", "against", "other_observations")
CONTENT_KINDS = ("cite", "pair", "direction", "range", "rank", "phase", "link")

PTS_CLASS = {"higher_risk": "POS", "lower_risk": "DEV", "unclear": "NONE"}


# ---------------------------------------------------------------- tiện ích

def num(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(s))
    return float(m.group(0).replace(",", ".")) if m else None


def decimals(s: str) -> int:
    m = re.search(r"-?\d+[.,](\d+)", s)
    return len(m.group(1)) if m else 0


def dist(printed: str, expected: Optional[float]) -> Optional[float]:
    """Khoảng cách chuẩn hoá theo dung sai của số đã in; ≤ 1 là khớp."""
    if expected is None:
        return None
    p = num(printed)
    if p is None:
        return None
    tol = 0.5 * 10 ** (-decimals(printed)) + 1e-9
    return min(abs(p - c) / tol for c in (expected, expected / 100, expected * 100))


def sentence_spans(text: str) -> List[Tuple[int, int]]:
    spans, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z][a-z])", text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def span_of(spans: List[Tuple[int, int]], pos: int) -> Tuple[int, int]:
    for a, b in spans:
        if a <= pos < b:
            return a, b
    return spans[-1]


def clauses_with_span(text: str, spans) -> List[Tuple[str, int, int]]:
    out = []
    for a, b in spans:
        sent, pos = text[a:b], 0
        for part in re.split(r"(;\s+|,\s+(?=and\s))", sent):
            if not (part.startswith(";") or part.startswith(", and")) and part.strip():
                out.append((part, a + pos, a + pos + len(part)))
            pos += len(part)
    return out


def _word_is(word: str, table) -> bool:
    return any(word == t or word.startswith(t) for t in table)


def cue_of(window: str) -> Optional[str]:
    """Cực của từ so sánh trong cửa sổ; None nếu mơ hồ/không có."""
    if EQUIV.search(window):
        return None
    words = re.findall(r"[a-z']+", window.lower())
    if not words:
        return None
    if any(_word_is(w, AMBIG) or _word_is(w, HEDGE) for w in words):
        return None
    up = any(_word_is(w, CMP_UP) for w in words)
    down = any(_word_is(w, CMP_DOWN) for w in words)
    if up and not down:
        return "UP"
    if down and not up:
        return "DOWN"
    return None


def eval_claim(window: str) -> bool:
    """Câu có khẳng định hướng bằng từ đánh giá phụ thuộc feature (steadier,
    more regular, more slowly…) — có mức độ nhưng không quy ra cao/thấp được."""
    words = re.findall(r"[a-z']+", window.lower())
    has_eval = any(_word_is(w, AMBIG) for w in words)
    has_degree = bool(re.search(r"\b(more|less|than|most)\b|\w+er\b", window.lower()))
    return has_eval and has_degree


def phrase_cue(phrase: Optional[str]) -> Optional[str]:
    """Cực của mệnh đề có từ so sánh rõ trong câu mô tả của Reporter.

    Câu mô tả có thể gồm nhiều mệnh đề ("less steady … : more larger shifts");
    mệnh đề đánh giá mơ hồ bị bỏ qua, chỉ lấy mệnh đề có từ so sánh rõ.
    """
    if not phrase:
        return None
    for part in re.split(r"[,;:]", phrase):
        cue = cue_of(part)
        if cue is not None:
            return cue
    return None


def expected_pole(item: Dict[str, Any]) -> Optional[int]:
    """1 nếu giá trị trẻ cao hơn trung vị đối chứng, 0 nếu thấp hơn, None nếu bằng."""
    c, t = item.get("child"), item.get("typical")
    if c is None or t is None:
        return None
    if abs(c - t) <= 1e-9:
        return None
    return 1 if c > t else 0


def pairs_of(text: str) -> List[Tuple[int, int, str, str, str]]:
    hits = [(m.start(), m.end(), m.group("c"), m.group("t"), "pair")
            for m in PAIR.finditer(text)]
    hits += [(m.start(), m.end(), m.group("c"), m.group("t"), "pair2")
             for m in PAIR2.finditer(text)]
    return sorted(hits)


def pair_hits(pc: str, pt: str, cites: List[str], C: Dict[str, Any]) -> List[str]:
    hits = []
    for eid in cites:
        item = C.get(eid)
        if not item:
            continue
        dc = dist(pc, item.get("child"))
        dt = dist(pt, item.get("typical"))
        if dc is not None and dt is not None and dc <= 1.0 and dt <= 1.0:
            hits.append(eid)
    return hits


def link_class(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    s = s.lower()
    if s.startswith("matches"):
        return "POS"
    if s.startswith("looks"):
        return "DEV"
    if s.startswith("no clear"):
        return "NONE"
    return None


# ---------------------------------------------------------------- hướng

def _direction(text: str, st: int, en: int, src: str, s0: int, s1: int,
               prev_end: int, item: Optional[Dict[str, Any]]) -> Optional[Tuple[str, str]]:
    """Trả (nhãn, lý do) nếu câu THỰC SỰ có mệnh đề hướng; None nếu chỉ là mô tả.

    FActScore tách "atomic fact": một câu chỉ tạo fact hướng khi nó khẳng định
    cao/thấp hơn. Câu chỉ nêu giá trị ("pupil widened unevenly at answer time")
    không sinh fact hướng, không được đẩy vào mẫu số.
    """
    if item is None:
        return None

    # cửa sổ: từ đầu câu/cặp trước, cắt tại dấu ngăn mệnh đề; bỏ mệnh đề nói về mô hình
    wstart = max(s0, prev_end)
    for sep in (":", ";", "—", "–"):
        j = text.rfind(sep, wstart, st)
        if j >= 0:
            wstart = j + 1
    window = RANK.sub(" ", RANGE.sub(" ", text[wstart:st]))
    parts = re.split(r"(,\s+|;\s+)", window)
    window = " ".join(p for p in parts if not MODEL_TALK.search(p))
    cue = cue_of(window)

    rank = None
    if src == "pair2":                       # thứ hạng đứng TRƯỚC số: "... control children: child X, ..."
        found = list(RANK.finditer(text, s0, st))
        rank = found[-1] if found else None
    else:                                    # thứ hạng đứng NGAY SAU cặp: "x vs y, lower than k of n"
        found = list(RANK.finditer(text, en, min(en + 40, s1)))
        rank = found[0] if found else None

    pole = expected_pole(item)
    if pole is None:
        return "UK", "hai giá trị trong C bằng nhau"
    if rank is not None:
        described = 1 if rank.group(1).lower() == "higher" else 0
        if described == pole:
            return "S", ""
        return "NS", f"in {rank.group(0)}, C: trẻ {'cao' if pole else 'thấp'} hơn đối chứng"
    if cue is None:
        if eval_claim(window):
            return "UK", "từ đánh giá phụ thuộc đặc trưng (steady/regular/slow…)"
        return None

    phr = item.get("phrases")
    c0, c1 = phrase_cue(phr[0]) if phr else None, phrase_cue(phr[1]) if phr else None
    described = None
    if c1 and cue == c1 and c0 != c1:
        described = 1
    elif c0 and cue == c0 and c1 != c0:
        described = 0
    if described is None:
        return "UK", "hướng của feature không diễn đạt bằng cặp từ so sánh đối lập"
    if described == pole:
        return "S", ""
    return "NS", f"câu nói {cue}, C: trẻ {'cao' if pole else 'thấp'} hơn đối chứng"


# ---------------------------------------------------------------- tách sự kiện

def _claims_of_text(text: str, C: Dict[str, Any], seq: List[Dict[str, Any]],
                    section: str, idx: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    text = str(text or "")
    if not text.strip():
        return out
    cites = list(dict.fromkeys(CITE.findall(text)))
    spans = sentence_spans(text)

    for eid in cites:
        ok = eid in C and bool(C[eid].get("feature"))
        out.append({"section": section, "idx": idx, "kind": "cite", "eid": eid,
                    "feature": C[eid]["feature"] if eid in C else None,
                    "label": "S" if ok else "NS",
                    "why": "" if ok else "mã E không có trong gói bằng chứng của ca",
                    "text": text[:160]})

    # --- cặp (trẻ, đối chứng) + hướng
    pairs = pairs_of(text)
    for i, (st, en, pc, pt, src) in enumerate(pairs):
        hits = pair_hits(pc, pt, cites, C)
        if not cites:
            label, why, eid = "NS", "không dẫn mã E nào trong mục", None
        elif not hits:
            label, why, eid = "NS", "không mã E nào trong mục khớp cả hai số", None
        else:
            label, why, eid = "S", "", hits[0]
        item = C.get(eid) if eid else None
        out.append({"section": section, "idx": idx, "kind": "pair", "eid": eid,
                    "feature": item["feature"] if item else None,
                    "printed": f"{pc} / {pt}",
                    "expected": (f"{item.get('child_str')} / {item.get('typical_str')}"
                                 if item else None),
                    "label": label, "why": why, "text": text[st:en][:160]})

        s0, s1 = span_of(spans, st)
        prev_end = pairs[i - 1][1] if i and pairs[i - 1][0] >= s0 else s0
        dclaim = _direction(text, st, en, src, s0, s1, prev_end, item)
        if dclaim is not None:
            dlabel, dwhy = dclaim
            out.append({"section": section, "idx": idx, "kind": "direction",
                        "eid": eid, "feature": item["feature"] if item else None,
                        "label": dlabel, "why": dwhy,
                        "text": text[max(s0, prev_end):en][-110:]})

    # --- khoảng p10–p90
    for m in RANGE.finditer(text):
        hits = []
        for eid in cites:
            item = C.get(eid) or {}
            dlo = dist(m.group(1), num(item.get("p10_str")))
            dhi = dist(m.group(2), num(item.get("p90_str")))
            if dlo is not None and dhi is not None and dlo <= 1.0 and dhi <= 1.0:
                hits.append(eid)
        if not cites:
            label, why, eid = "NS", "không dẫn mã E nào trong mục", None
        elif not hits:
            label, why, eid = "NS", "không mã E nào trong mục có p10–p90 khớp", None
        else:
            label, why, eid = "S", "", hits[0]
        item = C.get(eid) if eid else None
        out.append({"section": section, "idx": idx, "kind": "range", "eid": eid,
                    "feature": item["feature"] if item else None,
                    "label": label, "why": why, "text": m.group(0)[:160]})

    # --- thứ hạng
    for m in RANK.finditer(text):
        d, k = m.group(1).lower(), int(m.group(2))
        n = int(m.group(3)) if m.group(3) else None
        hits = []
        for eid in cites:
            rk = (C.get(eid) or {}).get("rank")
            if rk and rk[0] == d and rk[1] == k and (n is None or rk[2] == n):
                hits.append(eid)
        if not cites:
            label, why, eid = "NS", "không dẫn mã E nào trong mục", None
        elif not hits:
            label, why, eid = "NS", "không mã E nào trong mục có thứ hạng này", None
        else:
            label, why, eid = "S", "", hits[0]
        item = C.get(eid) if eid else None
        out.append({"section": section, "idx": idx, "kind": "rank", "eid": eid,
                    "feature": item["feature"] if item else None,
                    "label": label, "why": why, "text": m.group(0)[:160]})

    # --- tỉ trọng pha của mô hình
    for a, b in spans:
        sent = text[a:b]
        nums: List[Tuple[int, str]] = []
        for m in PHASE_NUM.finditer(sent):
            nums.append((m.start(), m.group(1)))
            tail = sent[m.end():m.end() + 16]
            m2 = re.match(r"\s*(?:and|,)\s*(\d+(?:[.,]\d+)?)\s*%", tail)
            if m2:                            # "about 30% and 27% of its contribution"
                nums.append((m.end() + m2.start(1), m2.group(1)))
        if not nums:
            continue
        mentions = []
        for phase, pats in PHASE_HINT.items():
            for pat in pats:
                for m in re.finditer(re.escape(pat), sent.lower()):
                    mentions.append((m.start(), m.end(), phase, len(pat)))
        mentions.sort(key=lambda x: (x[0], -x[3]))
        kept: List[Tuple[int, int, str, int]] = []
        for m in mentions:
            if kept and m[0] < kept[-1][1]:
                continue
            kept.append(m)
        # Danh sách pha có thể xuất hiện trước danh sách số:
        # "... changes during memorisation and recall, about 29% and 41%".
        # Câu thường đã nhắc lại các pha ở mệnh đề trước, nên không yêu cầu toàn
        # câu chỉ có đúng n mention; lấy n mention PHÂN BIỆT gần nhất trước số 1.
        ordered_mentions: List[Tuple[int, int, str, int]] = []
        if len(nums) >= 2:
            seen_phase = set()
            for mention in reversed([x for x in kept if x[1] <= nums[0][0]]):
                if mention[2] not in seen_phase:
                    ordered_mentions.append(mention)
                    seen_phase.add(mention[2])
                if len(ordered_mentions) == len(nums):
                    break
            ordered_mentions.reverse()
        # Chỉ coi là danh sách song song nếu các tên pha nằm trong một cụm
        # ngắn, nối bằng "and", không chen số. Nếu không, mỗi số phải ghép với
        # mention gần nhất của chính nó ("answer 39% and memorising 28%").
        list_span = (sent[ordered_mentions[0][0]:nums[0][0]]
                     if ordered_mentions else "")
        ordered = (
            len(ordered_mentions) == len(nums)
            and len(nums) >= 2
            and len(list_span) <= 100
            and " and " in list_span.lower()
            and not re.search(r"\d|%", list_span)
        )
        for j, (pos, val_text) in enumerate(nums):
            if ordered:
                phase = ordered_mentions[j][2]
            elif PLURAL_PHASE.search(sent[:pos]):
                phase = None
            else:
                before = [x for x in kept if x[1] <= pos]
                phase = max(before, key=lambda x: x[1])[2] if before else None
                # Dạng Reporter: "about 41% came from how the pupil changed
                # after answering". Tên pha đứng SAU số; nếu có cấu trúc
                # "came from" và mention trước số kế tiếp, ưu tiên mention đó.
                next_pos = nums[j + 1][0] if j + 1 < len(nums) else len(sent)
                after = [x for x in kept if pos < x[0] < next_pos]
                bridge_end = min(next_pos, pos + 120)
                bridge = sent[pos:bridge_end].lower()
                if after and re.search(r"\bcame from\b|\bcomes from\b|\bfrom how\b", bridge):
                    phase = min(after, key=lambda x: x[0])[2]
            shares = [s.get("share") for s in seq if s.get("phase") == phase]
            val = num(val_text)
            if PLURAL_PHASE.search(sent[:pos]) and phase is None:
                allsh = [s.get("share") for s in seq if s.get("share") is not None]
                if val is None or not allsh:
                    label, why = "UK", "không có tỉ trọng pha để đối chiếu"
                else:
                    label = "S" if any(abs(val - 100 * sh) <= 1.0 for sh in allsh) else "NS"
                    why = "" if label == "S" else f"in {val}%, C={[round(100 * x, 2) for x in allsh]}%"
            elif not shares or val is None:
                label, why = "UK", f"không khớp pha nào của mô hình (đoán {phase})"
            else:
                label = "S" if any(abs(val - 100 * sh) <= 1.0 for sh in shares) else "NS"
                why = "" if label == "S" else f"in {val}%, C={[round(100 * s, 2) for s in shares]}% ({phase})"
            out.append({"section": section, "idx": idx, "kind": "phase", "eid": None,
                        "feature": None, "label": label, "why": why,
                        "text": sent[max(0, pos - 60):pos + 20][:160]})

    # --- phát biểu liên hệ với ADHD
    for cl, c0, _ in clauses_with_span(text, spans):
        pos = bool(LINK_POS.search(cl))
        dev = bool(LINK_DEV.search(cl))
        none = bool(LINK_NONE.search(cl))
        if not (pos or dev or none):
            continue
        if MODEL_WORD.search(cl):
            out.append({"section": section, "idx": idx, "kind": "model_dir", "eid": None,
                        "feature": None, "label": "UK",
                        "why": "nói về hướng điểm của mô hình; C không có điểm mô hình của trẻ đối chứng",
                        "text": cl[:160]})
            continue
        sent = text[span_of(spans, c0)[0]:span_of(spans, c0)[1]]
        ids = [i for i in CITE.findall(cl)] or [i for i in CITE.findall(sent)]
        cls = [link_class(C[i].get("link")) for i in ids if i in C]
        cls = [x for x in cls if x]
        conflict = any(PTS_CLASS.get(C[i].get("points_to")) != link_class(C[i].get("link"))
                       for i in ids if i in C and C[i].get("points_to"))
        said = "POS" if pos else "DEV" if dev else "NONE"
        if LINK_HEDGE.search(cl):
            label, why = "UK", "câu có rào đón"
        elif not cls or len(set(cls)) > 1:
            label, why = "UK", "nhiều mã khác hướng hoặc thiếu hướng"
        elif conflict:
            label, why = "UK", "nguồn bằng chứng tự mâu thuẫn (link ≠ points_to)"
        elif said == cls[0]:
            label, why = "S", ""
        else:
            label, why = "NS", f"câu nói {said}, gói bằng chứng ghi {cls[0]}"
        out.append({"section": section, "idx": idx, "kind": "link",
                    "eid": ",".join(ids) or None,
                    "feature": None, "label": label, "why": why,
                    "source_conflict": conflict, "text": cl[:160]})
    return out


def claims_of_report(report: Dict[str, Any], C: Dict[str, Any],
                     seq: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sự kiện của phần thân báo cáo (quan sát, phản chứng, quan sát khác)."""
    out: List[Dict[str, Any]] = []
    for section in SECTION_FIELDS:
        for i, item in enumerate(report.get(section) or []):
            if isinstance(item, dict):
                text = item.get("text", "")
            elif isinstance(item, str):
                text = item
            else:
                continue
            out += _claims_of_text(text, C, seq, section, i)
    return out


def score(claims: List[Dict[str, Any]], kinds=None) -> Dict[str, Any]:
    sub = [c for c in claims if kinds is None or c["kind"] in kinds]
    tot = {lab: sum(c["label"] == lab for c in sub) for lab in ("S", "NS", "UK")}
    den, allrel = tot["S"] + tot["NS"], tot["S"] + tot["NS"] + tot["UK"]
    return {
        "n": len(sub), **tot,
        "f_conditional": tot["S"] / den if den else None,
        "uk_share_of_relevant": tot["UK"] / allrel if allrel else None,
        "conservative_bound": tot["S"] / allrel if allrel else None,
    }
