"""Gói bằng chứng → Item + claim unit (dựng TẤT ĐỊNH; LLM không tạo/sửa claim). stdlib."""
import re
from pipelines.xai.fas1b.r6.g2fix_contract.canonical import sha1_obj
from dataclasses import dataclass, field
from typing import Dict, List, Optional

CITE = re.compile(r"\[(E\d+)\]")
SLOT = re.compile(r"\{(E\d+)\.(\w+)\}")
NUM = re.compile(r"\d+(?:[.,]\d+)?")
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
STRENGTH_RANK = {"rõ": 0, "vừa": 1, "nhẹ": 2}


@dataclass
class Item:
    id: str
    domain: str
    meaning: str
    finding: str
    child: Optional[str]
    typical: Optional[str]
    comparison: str
    link: str
    strength: str
    reliability: str
    n_trials: Optional[int]
    feature: str
    points_to: str
    added: bool
    in_model: bool
    model_reliance: Optional[str]
    idx: int = 0
    exp_pol: str = "none"      # expected_polarity (cực của FINDING), gán bởi build_units

    @property
    def direction(self) -> str:   # spec claim.direction: từ đầu của comparison; không có → none
        m = re.match(r"\s*(higher|lower) than", self.comparison or "")
        return m.group(1) if m else "none"

    @property
    def typical_short(self) -> str:
        return (self.typical or "").split(" (")[0]

    @property
    def flagged(self) -> bool:
        return (self.reliability or "normal") != "normal"


def items_from_dicts(pack: List[dict]) -> List[Item]:
    out = []
    for i, e in enumerate(pack):
        out.append(Item(id=e["id"], domain=e["domain"], meaning=e.get("meaning", ""), finding=e.get("finding", ""), child=e.get("child"),
                        typical=e.get("typical"), comparison=e.get("comparison", ""), link=e.get("link", ""), strength=e.get("strength", "nhẹ"),
                        reliability=e.get("reliability", "normal"), n_trials=e.get("n_trials"), feature=e.get("feature", ""),
                        points_to=e.get("points_to", "unclear"), added=bool(e.get("added", False)), in_model=bool(e.get("in_model", True)),
                        model_reliance=e.get("model_reliance"), idx=i))
    return out


def nums(text: str) -> set:
    return {n.replace(",", ".") for n in NUM.findall(SLOT.sub("", CITE.sub("", text or "")))}


def sha1(obj) -> str:
    """Object hash only: byte and text hashes use explicitly distinct APIs."""
    return sha1_obj(obj)


def conclusion_side(risk_level: str) -> str:
    return {"high_risk": "higher_risk", "low_risk": "lower_risk"}.get(risk_level, "none")


@dataclass
class Unit:
    uid: str
    section: str          # converging_evidence | conflicting_evidence | other_observations
    group: str
    points_to: str
    direction: str
    codes: List[str]
    order_key: tuple = (9, 0)
    expected_polarity: str = "none"

    @property
    def key(self):
        return (self.section, self.group, self.points_to, self.direction, self.expected_polarity)


def section_of(it: Item, side: str) -> str:
    if it.added:
        return "other_observations"
    return "converging_evidence" if it.points_to == side else "conflicting_evidence"


def build_units(items: List[Item], risk_level: str, max_codes: int = 3, polarity=None) -> List[Unit]:
    """spec sections.placement + grouping: gom theo (section, group, points_to, direction), ≤ max_codes mã/unit, giữ thứ tự gói."""
    side = conclusion_side(risk_level)
    for it in items:
        it.exp_pol = polarity(it.finding) if polarity else "none"
    buckets: Dict[tuple, List[Item]] = {}
    for it in items:
        k = (section_of(it, side), it.domain, it.points_to, it.direction, it.exp_pol)
        buckets.setdefault(k, []).append(it)
    units, n = [], 0
    for k, its in buckets.items():
        for j in range(0, len(its), max_codes):
            ch = its[j:j + max_codes]
            n += 1
            units.append(Unit(uid=f"U{n}", section=k[0], group=k[1], points_to=k[2], direction=k[3], expected_polarity=k[4], codes=[i.id for i in ch],
                              order_key=(min(STRENGTH_RANK.get(i.strength, 2) for i in ch), ch[0].idx)))
    sec_order = {"converging_evidence": 0, "conflicting_evidence": 1, "other_observations": 2}
    units.sort(key=lambda u: (sec_order[u.section], u.order_key))
    for i, u in enumerate(units, 1):   # đánh số lại theo thứ tự hiển thị (ổn định, tất định)
        u.uid = f"U{i}"
    return units
