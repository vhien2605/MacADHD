"""Hậu xử lý TẤT ĐỊNH + câu do mã dựng (số, mã, cờ độ tin cậy, mạng đồng tử, câu khuôn mẫu). Chữ lấy từ spec_overlay. stdlib."""
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from pipelines.xai.fas1b.r6.reporter_v7_repair.reporter_v7.pack import CITE, SLOT, SPLIT, Item, Unit, nums


@dataclass
class Sentence:
    text: str
    source: str   # llm | code | template


def split_sentences(text: str) -> List[str]:
    return [s for s in SPLIT.split((text or "").strip()) if s.strip()]


def strip_codes(text, codes):
    """Code removal only; keep its audit distinct from citation insertion."""
    return " ".join(re.sub(r"\s+([.,;])", r"\1",
                          CITE.sub(lambda m: m.group(0) if m[1] in codes else "", s)).strip()
                    for s in split_sentences(text))


def _append_cites(sentence, codes):
    # Put inserted cites before terminal punctuation, so the pinned splitter
    # cannot join the next code-authored sentence into this authored sentence.
    tail = sentence[-1:] if sentence[-1:] in (".", "!", "?") else ""
    body = sentence[:-1].rstrip() if tail else sentence.rstrip()
    return body + " " + "".join("[" + code + "]" for code in codes) + tail


# A cite that follows a terminal mark (N1), and a cite-only tail (N2). Used only before attach_codes.
_CITE_AFTER_PUNCT = re.compile(r"([.!?])((?:\s*\[E\d+\])+)(?=\s*(?:[A-Z]|$))")
_TRAIL_CITES = re.compile(r"(?:\s*\[E\d+\])+$")


def normalize_llm_text(text):
    """N1: a cite after a sentence's terminal mark moves before the mark ("x. [E3] Y" -> "x [E3]. Y").
    N2: a sentence that ends without a terminal mark (after its cites) gets '.' appended.
    Sentence ends then coincide with SPLIT, so no code-authored sentence is joined to an LLM one."""
    text = _CITE_AFTER_PUNCT.sub(lambda m: " " + m[2].strip() + m[1], text or "")
    out = []
    for sent in split_sentences(text):
        body = _TRAIL_CITES.sub("", sent).rstrip()
        if body and body[-1] not in ".!?":
            sent = sent.rstrip() + "."
        out.append(sent)
    return " ".join(out)


def attach_codes(text, codes):
    sentences = split_sentences(text) or [""]
    for index, sent in enumerate(sentences):
        if not CITE.search(sent):
            sentences[index] = _append_cites(sent, codes).strip()
    used = {code for sent in sentences for code in CITE.findall(sent)}
    missing = [code for code in codes if code not in used]
    if missing:
        sentences[-1] = _append_cites(sentences[-1], missing).strip()
    return " ".join(sentences)


def normalize_codes(text: str, codes: List[str], pack_ids: set) -> Tuple[str, List[str], List[str]]:
    """(1) mã KHÔNG có trong gói → trả về danh sách để báo F1 (mã vẫn bị bỏ khỏi câu); (2) mã trong gói nhưng ngoài unit → bỏ (L3a, owner=code);
    (3) mỗi câu phải có ≥1 mã của unit, mã unit chưa có ở đâu → thêm vào câu cuối. Trả (text, mã_không_trong_gói, mã_ngoài_unit)."""
    ghost = [c for c in CITE.findall(text) if c not in pack_ids]
    foreign = [c for c in CITE.findall(text) if c in pack_ids and c not in codes]
    sents = []
    for s in split_sentences(text):
        s = CITE.sub(lambda m: m.group(0) if m.group(1) in codes else "", s)
        s = re.sub(r"\s+([.,;])", r"\1", s).strip()
        sents.append(s)
    if not sents:
        sents = [""]
    used = {c for s in sents for c in CITE.findall(s)}
    for i, s in enumerate(sents):
        if not CITE.search(s):
            sents[i] = (s.rstrip() + " " + "".join(f"[{c}]" for c in codes)).strip()
    used = {c for s in sents for c in CITE.findall(s)}
    miss = [c for c in codes if c not in used]
    if miss:
        sents[-1] = sents[-1].rstrip() + "".join(f"[{c}]" for c in miss)
    return " ".join(sents), ghost, foreign


def slot_value(it: Item, attr: str):
    if attr == "child":
        return it.child
    if attr == "typical":
        return it.typical_short or None
    if attr == "rank":
        return it.comparison if it.comparison and it.comparison != "—" else None
    return None


def substitute_slots(text: str, codes: List[str], items: Dict[str, Item]):
    """{E3.child} {E3.typical} {E3.rank} → giá trị của gói. Trả (text, lỗi_slot[(code,attr,lý do)])."""
    bad = []

    def sub(m):
        c, a = m.group(1), m.group(2)
        it = items.get(c)
        if it is None:
            bad.append((c, a, "code not in pack")); return ""
        if c not in codes:
            bad.append((c, a, "code not in this unit")); return ""
        if a not in ("child", "typical", "rank"):
            bad.append((c, a, "unknown slot")); return ""
        v = slot_value(it, a)
        if v is None:
            bad.append((c, a, "no such value for this item")); return ""
        return v
    return SLOT.sub(sub, text), bad


def own_numbers(it: Item) -> set:
    return nums(" ".join(filter(None, [it.child, it.typical, it.comparison])))


def insert_missing_numbers(text: str, codes: List[str], items: Dict[str, Item]) -> Tuple[str, List[str]]:
    """Mã được dẫn mà câu chứa nó không có số nào của chính mục đó → chèn '(child vs typical)' (hoặc xếp hạng) ngay trước mã."""
    done, out = [], []
    for s in split_sentences(text):
        have = nums(s)
        for c in dict.fromkeys(CITE.findall(s)):
            it = items.get(c)
            if not it or have & own_numbers(it):
                continue
            val = f"{it.child} vs typical {it.typical_short}" if it.child and it.typical else it.comparison
            s = re.sub(r"\s*\[" + c + r"\]", f" ({val}) [{c}]", s, count=1)
            done.append(c)
        out.append(s)
    return " ".join(out), done


def reliability_sentences(unit_items: List[Item], ov: dict) -> List[str]:
    rs, out = ov["reliability_sentences"], []
    for it in unit_items:
        if not it.flagged:
            continue
        r = it.reliability
        m = re.search(r"only (\d+) turns", r)
        if "not stable" in r:
            t = rs["not_stable"]
        elif m:
            t = rs["few_turns"].format(n=m.group(1))
        else:
            t = rs["other"]
        out.append(t[:-1] + f" [{it.id}].")
    return out


def model_sentences(unit_items: List[Item], section: str, ov: dict) -> List[str]:
    ms, out = ov["model_sentences"], []
    for it in unit_items:
        if not it.model_reliance:
            continue
        head, _, why = it.model_reliance.partition("; ")
        if section == "converging_evidence":
            t = ms["converging"].format(head=head, why=why)
        else:
            way = ms["way_more"] if "toward ADHD more" in head else ms["way_less"]
            w = ms["why_unclear"] if why.startswith("neither") else (why[len(ms["why_shape_prefix"]):] if why.startswith(ms["why_shape_prefix"]) else why)
            t = ms["plain"].format(way=way, why=w)
        out.append(t[:-1] + f" [{it.id}].")
    return out


def template_claim(unit: Unit, items: Dict[str, Item], ov: dict) -> List[str]:
    """Câu khuôn mẫu cho từng mã của unit (mỗi mã một câu, kèm số và mã của chính nó) — dùng cho source=template."""
    out = []
    for c in unit.codes:
        it = items[c]
        if it.child and it.typical:
            nums_txt = ov["templates"]["numbers_with_child"].format(child=it.child, typical=it.typical_short, cmp=it.comparison)
        elif it.comparison and it.comparison != "—":
            nums_txt = ov["templates"]["numbers_rank_only"].format(cmp=it.comparison)
        else:
            nums_txt = ov["templates"]["numbers_no_data"]
        f = it.finding[:1].upper() + it.finding[1:]
        out.append(ov["templates"]["claim"].format(finding_cap=f, numbers=nums_txt)[:-1] + f" [{c}].")
    return out
