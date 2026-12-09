"""Validator v6: L1 hợp đồng, L2 claim vs gói, L3 nhất quán cấu trúc↔văn bản. Luật/lớp/mức lấy từ spec JSON.
Độc lập với cham_1b/doc_1b/nguon_1b (không import). stdlib."""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from pipelines.xai.fas1b.r6.reporter_v7_repair.reporter_v7.pack import CITE, SLOT, NUM, SPLIT, Item, nums

SEVERITY = {"F": "S1", "Fa": "S2", "Cv": "S2", "P": "S3"}
NEG = re.compile(r"\b(not|no|never|without)\b|n't")
RISK = re.compile(r"\b(toward|towards|to)?\s*(higher|lower|greater|more|less)\s+(risk|likelihood|chance|probability|confidence)\b"
                  r"|\b(risk|confidence|likelihood)\s+(is |was |being )?(higher|lower)\b")   # spec strip_before_matching + dạng M3-D
PAREN = re.compile(r"\([^()]*\)")


@dataclass
class Err:
    rule_id: str
    cls: str
    severity: str
    unit: str
    code: str
    evidence: str
    blocking: bool
    owner: str

    @property
    def key(self):
        return (self.rule_id, self.unit, self.code)

    def as_dict(self):
        return {"rule_id": self.rule_id, "class": self.cls, "severity": self.severity, "unit": self.unit, "code": self.code,
                "evidence": self.evidence[:120], "blocking": self.blocking, "owner": self.owner}


class Validator:
    def __init__(self, spec, res, direction_table=None):
        self.spec, self.res = spec, res
        from pipelines.xai.fas1b.r6.reporter_v7_repair.reporter_v7.resources import load_direction_table
        from pipelines.xai.fas1b.r6.reporter_v7_repair.reporter_v7.f3 import F3
        self.f3 = F3(res, direction_table if direction_table is not None else load_direction_table())
        self.R = spec.rules()
        self.up = re.compile(res["UP"]); self.dn = re.compile(res["DOWN"]); self.rank = re.compile(res["RANK"])
        self.nonen = re.compile(res["NON_ENGLISH"])
        mech = spec.sem["mechanism_Fa2"]
        self.mech_block = [re.compile(p, re.I) for p in mech["blocking_patterns"]]
        self.bare_model = re.compile(r"\bmodels?\b", re.I)
        self.diag = [re.compile(p, re.I) for p in spec.sem["diagnosis_Fa4"]["patterns"]]
        self.jargon = [re.compile(p, re.I if p.startswith(r"\bfeature") else 0) for p in res["JARGON"]] + \
                      [re.compile(r"\b(alpha|gamma|DFA|MSD|classifier|risk_up)\b", re.I), re.compile(r"coefficient of variation", re.I)]
        self.task_nums = set(res["TASK_NUMBERS"]); self.cohort_nums = set(res["COHORT_NUMBERS"])
        self.max_codes = spec.rules()["P4"]["params"]["value"]

    # ------------------------------------------------------------------ helpers
    def E(self, rid, unit, code, ev) -> Err:
        r = self.R[rid]
        return Err(rid, r["class"], SEVERITY[r["class"]], unit, code, ev, bool(r.get("blocking")), r["owner"])

    def W(self, rid, unit, code, ev) -> Err:   # cảnh báo (không chặn) của một luật
        r = self.R.get(rid, {"class": "P", "owner": "none"})
        return Err(rid, r["class"], SEVERITY[r["class"]], unit, code, ev, False, r.get("owner", "none"))

    def scale_digits(self, it: Item) -> set:
        return nums(self.res["SCALE"].get(it.feature, ""))

    def item_numbers(self, it: Item) -> set:
        own = " ".join(filter(None, [it.child, it.typical, it.comparison, str(it.n_trials or ""), it.model_reliance, it.reliability]))
        return nums(own) | self.scale_digits(it)

    def allowed(self, cited: List[Item], conf: str, mode: str) -> set:
        """spec semantics.number_rule_N."""
        conf_n = nums(conf)
        if mode == "rationale":
            return set(conf_n)
        if mode == "cited" and cited:
            out = set(self.task_nums) | conf_n
            for it in cited:
                out |= self.item_numbers(it)
            return out
        return set(self.task_nums) | set(self.cohort_nums) | conf_n

    @staticmethod
    def _num_eq(a: str, b: str) -> bool:
        if a == b:
            return True
        try:
            return abs(float(a) - float(b)) <= 1e-9
        except ValueError:
            return False

    def bad_numbers(self, text: str, allowed: set) -> List[str]:
        return sorted({n for n in nums(text) if not any(self._num_eq(n, a) for a in allowed)})

    def poles(self, text: str):
        t = PAREN.sub(" ", RISK.sub(" ", self.rank.sub(" ", SLOT.sub(" ", CITE.sub("", text or "").lower()))))
        return bool(self.up.search(t)), bool(self.dn.search(t)), bool(NEG.search(t))

    # ------------------------------------------------------------------ kiểm văn bản của một unit claim (đã post-process)
    def check_claim(self, uid: str, text: str, llm_direction: Optional[str], unit_dir: str, cited: List[Item], conf: str,
                    typed_digits_ok: bool = True) -> (List[Err], List[Err]):
        errs, warns = [], []
        ids = ",".join(i.id for i in cited)
        if llm_direction not in ("higher", "lower", "none"):
            errs.append(self.E("F5", uid, ids, f"direction field {llm_direction!r}"))
        elif llm_direction != unit_dir:
            errs.append(self.E("F3", uid, ids, f"field direction {llm_direction} != pack {unit_dir}"))
        bad = self.bad_numbers(text, self.allowed(cited, conf, "cited"))
        if bad:
            errs.append(self.E("F2", uid, ids, f"{bad} in “{text[:60]}”"))
        m = self.nonen.search(text)
        if m:
            errs.append(self.E("F4", uid, ids, m.group(0)))
        for p in self.mech_block:
            m = p.search(CITE.sub("", text))
            if m:
                errs.append(self.E("Fa2", uid, ids, m.group(0))); break
        # F3 draft5 (r6_f3.f3_block; phạm vi: câu LLM của mục thường). Sentence nhiều mã: chặn khi bị chặn theo MỌI mã được dẫn (thận trọng).
        if unit_dir in ("higher", "lower"):
            side = 1 if unit_dir == "higher" else 0
            for sent in SPLIT.split(text):
                by = {i.id: i for i in cited}
                cs = [c for c in dict.fromkeys(CITE.findall(sent)) if c in by]
                if not cs:
                    continue
                if all(self.f3.block(sent, by[c].feature, side) for c in cs):
                    errs.append(self.E("F3", uid, ",".join(cs), ("[risk-phrase] " if RISK.search(sent.lower()) else "") + f"“{sent[:60]}”"))
                elif any(self.f3.warn_ambiguous(sent, by[c].feature, side) for c in cs):
                    warns.append(self.W("F3", uid, ",".join(cs), "ambiguous / negation"))
        warns += self.soft(uid, ids, text)
        return errs, warns

    def soft(self, uid, ids, text) -> List[Err]:
        w = []
        t = CITE.sub("", text)
        if self.bare_model.search(t):
            w.append(self.W("Fa2", uid, ids, "bare 'model'"))
        for p in self.diag:
            m = p.search(t)
            if m:
                w.append(self.W("Fa4", uid, ids, m.group(0)))
        for p in self.jargon:
            m = p.search(t)
            if m:
                w.append(self.W("P3", uid, ids, m.group(0))); break
        m = re.search(r"\b(\w+) \1\b", t, re.I)
        if m:
            w.append(self.W("P2", uid, ids, m.group(0)))
        for s in SPLIT.split(text):
            if len(set(CITE.findall(s))) > self.max_codes:
                w.append(self.W("P4", uid, ids, s[:60]))
        if SLOT.search(text) is None and not nums(text):
            pass
        return w

    # ------------------------------------------------------------------ trường tự do
    def check_field(self, name: str, text, conf: str, pack_ids: set, cited_items: Dict[str, Item]) -> (List[Err], List[Err]):
        errs, warns = [], []
        if not isinstance(text, str):
            return [self.E("F5", name, "", f"{name} not a string")], warns
        for c in CITE.findall(text):
            if c not in pack_ids:
                errs.append(self.E("F1", name, c, f"code {c} not in pack"))
        m = self.nonen.search(text)
        if m:
            errs.append(self.E("F4", name, "", m.group(0)))
        if name == "integrated_rationale":
            bad = self.bad_numbers(text, self.allowed([], conf, "rationale"))
        elif name in ("uncertainty_note", "recommendation"):
            bad = self.bad_numbers(text, self.allowed([], conf, "uncited"))
        else:
            cited = [cited_items[c] for c in CITE.findall(text) if c in cited_items]
            bad = self.bad_numbers(text, self.allowed(cited, conf, "cited" if cited else "uncited"))
        if bad:
            errs.append(self.E("G3" if name in ("integrated_rationale", "uncertainty_note", "recommendation") else "F2", name, "", f"{bad} in “{text[:60]}”"))
        for p in self.mech_block:
            m = p.search(CITE.sub("", text))
            if m:
                errs.append(self.E("Fa2", name, "", m.group(0))); break
        warns += self.soft(name, "", text)
        return errs, warns

    def check_intervention(self, k: int, iv, conf, pack_ids, items_by_id):
        name = f"intervention_{k}"
        if not isinstance(iv, dict):
            return [self.E("F5", name, "", "not an object")], []
        errs, warns = [], []
        if iv.get("priority") not in ("high", "medium", "low"):
            errs.append(self.E("F5", name, "", f"priority {iv.get('priority')!r}"))
        for key in ("focus_area", "reason", "suggested_action"):
            v = iv.get(key)
            if not isinstance(v, str):
                errs.append(self.E("F5", name, "", f"{key} not a string")); continue
            e, w = self.check_field(name, v, conf, pack_ids, items_by_id)
            errs += e; warns += w
        return errs, warns
