"""
Tổng kết biểu hiện của trẻ theo các DẤU HIỆU SINH LÝ đã được nghiên cứu bên ngoài (phần tổng kết của báo cáo bác sĩ).

Gom các mục bằng chứng [E#] của trẻ thành biểu hiện (construct trong data/literature/mechanisms.json), xếp biểu hiện vào
nhóm dấu hiệu sinh lý ('signs'), rồi nói bằng lời thường nghiên cứu biết gì về dấu hiệu đó và chiều nhóm ADHD trong chính
dataset (data/processed/mechanism_concordance.csv). Báo cáo KHÔNG trích dẫn bài báo; nguồn của từng câu nằm ở 'refs' /
'references' trong bảng để truy vết. Tất định: LLM không thêm cơ chế. Đây là diễn giải theo nghiên cứu ở cấp nhóm,
không phải chẩn đoán cơ chế cho từng trẻ.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MECH = os.environ.get("MASADHD_MECHANISMS", str(ROOT / "data/literature/mechanisms.json"))
CONCORD = os.environ.get("MASADHD_MECH_CONCORDANCE", str(ROOT / "data/processed/mechanism_concordance.csv"))

ADHD_LINK = "matches the pattern often seen in ADHD"
TYPICAL_LINK = "looks like typically developing children"
EFFORT_PHASES = {"probe", "encoding", "delay"}
SHAPE_REASON = "the curve shape fits"
DATA_SHORT = {"fits": "also seen in this dataset's ADHD group", "trend": "only a weak lean in this dataset's ADHD group",
              "not_shown": "not clearly seen in this dataset's ADHD group", "opposite": "the reverse in this dataset's ADHD group"}


@lru_cache(maxsize=1)
def _mech() -> dict:
    return json.loads(Path(MECH).read_text(encoding="utf8"))


@lru_cache(maxsize=1)
def _concord() -> Dict[str, str]:
    p = Path(CONCORD)
    if not p.exists():
        return {}
    d = pd.read_csv(p)
    return dict(zip(d.feature, d.verdict))


def _get(e, k):
    return e.get(k) if isinstance(e, dict) else getattr(e, k, None)


def _construct_of(e) -> Optional[str]:
    """construct của một mục bằng chứng; mục Choi theo lý do của mô hình (hình dạng -> arousal_instability)."""
    f = _get(e, "feature")
    if f.startswith("choiphase_"):
        if SHAPE_REASON in (_get(e, "model_reliance") or ""):
            return "arousal_instability"
        return "effort_response" if f.split("_", 1)[1] in EFFORT_PHASES else None
    return next((c["id"] for c in _mech()["constructs"] if f in c["features"]), None)


def _concord_key(e) -> str:
    f = _get(e, "feature")
    if not f.startswith("choiphase_"):
        return f
    phase, why = f.split("_", 1)[1], _get(e, "model_reliance") or ""
    if SHAPE_REASON in why:
        return f"choiphase_{phase}·{'wiggle' if 'ups and downs' in why or 'steadier' in why else 'rise'}"
    return f"choiphase_{phase}·level"


def _data_verdict(verdicts: List[str]) -> str:
    """Chiều nhóm của các chỉ số trẻ có: fits nếu ≥ một nửa khớp có ý nghĩa."""
    if not verdicts:
        return "not_shown"
    if sum(v == "fits" for v in verdicts) * 2 >= len(verdicts):
        return "fits"
    for v in ("trend", "opposite"):
        if v in verdicts:
            return v
    return "not_shown"


def build_profile(pack, cited: Optional[set] = None) -> List[dict]:
    """Một mục cho mỗi biểu hiện có bằng chứng được dẫn. `cited` = các mã [E#] có trong báo cáo (None = mọi mục)."""
    cons = {c["id"]: c for c in _mech()["constructs"]}
    verd = _concord()
    groups: Dict[str, dict] = {}
    for e in pack:
        eid = _get(e, "id")
        if cited is not None and eid not in cited:
            continue
        cid, link = _construct_of(e), _get(e, "link")
        if cid is None or link not in (ADHD_LINK, TYPICAL_LINK) or cons[cid]["evidence"] == "contested":
            continue
        g = groups.setdefault(cid, {"adhd": [], "typical": []})
        g["adhd" if link == ADHD_LINK else "typical"].append((eid, _concord_key(e)))
    out = []
    for cid, g in groups.items():
        c = cons[cid]
        status = "adhd" if g["adhd"] and not g["typical"] else "typical" if not g["adhd"] else "mixed"
        out.append({"construct": cid, "status": status, "evidence": c["evidence"],
                    "manifestation": c["manifestation"]["typical" if status == "typical" else "adhd"],
                    "codes": [i for i, _ in g["adhd"] + g["typical"]], "research": c["research"],
                    "data": _data_verdict([verd.get(k, "not_shown") for _, k in g["adhd"]]),
                    "refs": c["refs"]})
    return out


def _codes(it: dict) -> str:
    return "".join(f"[{i}]" for i in it["codes"])


DATA_NOTE = {"trend": "only a weak lean", "not_shown": "no clear group difference", "opposite": "the reverse"}


def summary_lines(items: List[dict]) -> List[str]:
    """Phần tổng kết: một dòng cho mỗi dấu hiệu sinh lý trẻ có biểu hiện kiểu ADHD, một dòng đối chiếu nhóm ADHD của
    dataset, rồi một dòng 'trông như trẻ Ctrl'."""
    by_id = {it["construct"]: it for it in items}
    lines, shown = [], []
    for s in _mech()["signs"]:
        its = [by_id[c] for c in s["constructs"] if c in by_id and by_id[c]["status"] != "typical"]
        if not its:
            continue
        shown += its
        what = "; ".join(f"{it['manifestation']}{', though some measures look typical' if it['status'] == 'mixed' else ''} "
                         f"{_codes(it)}" for it in its)
        why = "; ".join(it["research"] for it in its)
        lines.append(f"{s['name']}: {what}. {why[0].upper()}{why[1:]}.")
    if shown:
        odd = [f"{it['manifestation'].split(' (')[0]} ({DATA_NOTE[it['data']]})" for it in shown if it["data"] != "fits"]
        if not odd:
            lines.append("In this dataset, children with ADHD as a group show each of these patterns.")
        elif len(odd) < len(shown):
            lines.append("In this dataset, children with ADHD as a group show these patterns, except " + "; ".join(odd) + ".")
        else:
            lines.append("In this dataset, children with ADHD as a group do not clearly show these patterns: " + "; ".join(odd) + ".")
    typ = [it for it in items if it["status"] == "typical"]
    if typ:
        lines.append("Looks typical on: " + "; ".join(f"{it['manifestation']} {_codes(it)}" for it in typ) + ".")
    return lines


def sources(items: List[dict]) -> List[str]:
    """Nguồn của các câu đã dùng — để truy vết trong khoá luận, KHÔNG in vào báo cáo."""
    R = _mech()["references"]
    used = sorted({r for it in items if it["status"] != "typical" for r in it["refs"]}, key=lambda r: int(r[1:]))
    return [R[r]["cite"] for r in used]
