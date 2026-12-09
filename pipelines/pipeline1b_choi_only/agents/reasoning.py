"""
Board suy ra đặc trưng nào làm nguy cơ ↑ hay ↓ — đọc từ câu chữ của báo cáo.

Dùng chung cho luật Critic (critic.reasoning_direction_issues), thước đo câu 2 của slide 11
(scripts/exp_reasoning_direction.py) và thẻ slide 11 — ba nơi phải đọc cùng một cách.

Đơn vị là MỆNH ĐỀ, không phải cả câu hay cả mục: Board hay viết câu hai vế
  «lower pupil_tepr_probe_cv (z=-1.12) points to lower risk, whereas pupil_load_effect (z=-0.72) points to
   higher risk»
Đọc theo mục (câu nằm trong conflicting_evidence -> mọi đặc trưng trong câu đều "chống kết luận") thì vế
đầu bị gán sai chiều — chính lỗi đã làm luật Critic báo nhầm và Board lật nhãn 2 trẻ Ctrl.
"""

from __future__ import annotations

import re
from typing import Optional

# ranh giới mệnh đề, chỉ tính NGOÀI ngoặc
_BOUNDARY = re.compile(r";\s+|\.\s+|,?\s+whereas\s+|,?\s+while\s+|,\s+but\s+|\s+but\s+|,\s+however,?\s+|"
                       r",\s+although\s+|,\s+yet\s+", re.I)
_H = r"[-‑–\s]?"   # gạch nối thường / không ngắt / en dash
RISK_UP = re.compile(
    r"push\w*[^.;]*?\bup\b|rais\w* (?:the )?risk|risk" + _H + r"(?:raising|increasing)|"
    r"(?:higher|increased|elevated|greater) (?:ADHD[- ]?)?risk|risk (?:is )?(?:up|higher|increase\w*|elevat\w*)|"
    r"increas\w* (?:the )?(?:ADHD )?risk|toward\w* (?:higher|increased|elevated) risk|ADHD[-‑– ]?like", re.I)
RISK_DOWN = re.compile(
    r"pull\w*[^.;]*?\bdown\b|lower\w* (?:the )?risk\b(?! level)|risk" + _H + r"(?:lowering|reducing)|"
    r"(?:lower|reduced|decreased|less) (?:ADHD[- ]?)?risk|risk (?:is )?(?:down|lower|reduc\w*|decreas\w*)|"
    r"reduc\w* (?:the )?(?:ADHD )?risk|decreas\w* (?:the )?risk|toward\w* (?:lower|reduced) risk|"
    r"not[-‑– ]ADHD[-‑– ]?like|opposite to the (?:typical )?ADHD", re.I)


_FEAT = re.compile(r"\b(?:pupil|gaze|behav)_[a-z0-9_]+")


def _outside_parens_spans(text: str):
    """Các khoảng [a, b) của text nằm ngoài ngoặc tròn."""
    spans, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            if depth == 0:
                spans.append((start, i))
            depth += 1
        elif ch == ")" and depth:
            depth -= 1
            if depth == 0:
                start = i + 1
    spans.append((start, len(text)))
    return spans


def clause_of(text: str, feature: str) -> str:
    """Mệnh đề chứa `feature`: cắt câu tại các ranh giới (; . whereas while but …) nằm ngoài ngoặc."""
    m = re.search(re.escape(feature) + r"(?![a-z0-9_])", text)
    if not m:
        return text
    cuts = [0]
    for a, b in _outside_parens_spans(text):
        for bm in _BOUNDARY.finditer(text, a, b):
            cuts += [bm.start(), bm.end()]
    cuts.append(len(text))
    cuts = sorted(set(cuts))
    i = m.start()
    lo = max(c for c in cuts if c <= i)
    hi = min(c for c in cuts if c > i)
    # "X is higher than controls, but opposite to the ADHD pattern, pulling risk down": vế sau không nêu
    # đặc trưng nào khác thì vẫn là của X — gộp tiếp chừng nào mệnh đề chưa nói chiều nguy cơ
    while stated_dir(text[lo:hi]) is None and hi < len(text):
        nxt = min((c for c in cuts if c > hi), default=len(text))
        seg = text[hi:nxt]
        if _FEAT.search(seg) or re.match(r"\.\s", text[hi:hi + 2]):
            break
        hi = nxt
    return text[lo:hi].strip(" ,;.")


def stated_dir(clause: str) -> Optional[int]:
    """Chiều nguy cơ mệnh đề NÓI RÕ: +1 / −1 / None (không nói, hoặc nói cả hai)."""
    up, down = bool(RISK_UP.search(clause)), bool(RISK_DOWN.search(clause))
    # "not ADHD-like" chứa "ADHD-like": khi đã khớp mẫu phủ định thì bỏ khớp khẳng định của chính cụm đó
    if down and re.search(r"not[-‑– ]ADHD[-‑– ]?like", clause, re.I) and not RISK_UP.search(
            re.sub(r"not[-‑– ]ADHD[-‑– ]?like", "", clause, flags=re.I)):
        up = False
    if up != down:
        return 1 if up else -1
    return None


def risk_dir(part: str, clause: str, final_level: str) -> Optional[int]:
    """Board suy ra đặc trưng làm nguy cơ ↑ (+1) hay ↓ (−1): theo mệnh đề nếu nói rõ, không thì theo mục
    ('converging' = ủng hộ kết luận cuối, 'conflicting' = ngược kết luận cuối). None = không suy ra."""
    d = stated_dir(clause)
    if d is not None:
        return d
    final = 1 if final_level == "high_risk" else -1
    return {"converging": final, "conflicting": -final}.get(part)
