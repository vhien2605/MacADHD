"""Prompt SINH từ spec (prompt.*) + overlay; không có chuỗi mệnh lệnh viết tay ở đây. stdlib."""
import json
from typing import Dict, List, Optional

from pipelines.xai.fas1b.r6.reporter_v7_repair.reporter_v7.pack import Item, Unit


def conclusion_line(spec, risk_level: str, conf: str, agreement: str) -> str:
    level = {"high_risk": "HIGH RISK", "low_risk": "LOW RISK"}.get(risk_level, risk_level)
    return spec.data["prompt"]["fixed_conclusion_line"].format(LEVEL=level, conf=conf, agreement=agreement)


def pack_rows(spec, res, items: List[Item], only: Optional[List[str]] = None) -> str:
    lab = spec.overlay["labels"]
    rows = []
    for it in items:
        if only is not None and it.id not in only:
            continue
        val_child = it.child or lab["pack_row_missing"]
        typ = it.typical_short or lab["pack_row_missing"]
        scale = res["SCALE"].get(it.feature)
        cols = [f"[{it.id}]", it.domain, it.meaning, f"FINDING: {it.finding}", f"child: {val_child}", f"control typical: {typ}",
                f"rank: {it.comparison}", f"vs control children: {it.direction}", f"supports: {it.points_to}",
                f"strength: {res['STRENGTH_EN'][it.strength]}", f"reliability: {it.reliability}"]
        if scale and it.child:
            cols.append(lab["pack_scale"].format(scale=scale))
        rows.append(" | ".join(cols))
    return "\n".join(rows)


def unit_rows(spec, units: List[Unit]) -> str:
    row = spec.overlay["labels"]["unit_row"]
    return "\n".join(row.format(uid=u.uid, section=u.section, codes=" ".join(f"[{c}]" for c in u.codes), direction=u.direction) for u in units)


def board_text(spec, board: dict) -> str:
    pol = spec.data["prompt"]["board_text_policy"]
    parts = []
    for k in pol["include"]:
        v = board.get(k)
        if k == "intervention_suggestions":
            v = "\n".join(f"  - focus: {i.get('focus_area')} | reason: {i.get('reason')} | action: {i.get('suggested_action')} | priority: {i.get('priority')}"
                          for i in (v or [])) or "  (none)"
            parts.append(f"{k}:\n{v}")
        else:
            parts.append(f"{k}: {v}")
    return "\n".join(parts)


def contract_skeleton(spec, uids: List[str], n_interventions: int) -> str:
    c = spec.data["output_contract"]["llm_returns"]
    claim = c["claims"]["<unit_id>"]
    sk = {"claims": {u: dict(claim) for u in uids}, "integrated_rationale": c["integrated_rationale"],
          "uncertainty_note": c["uncertainty_note"], "recommendation": c["recommendation"],
          "intervention_suggestions": [c["intervention_suggestions"][0]] * max(1, n_interventions)}
    return json.dumps(sk, ensure_ascii=False, indent=1)


def arm_line(spec, line: dict, arm: str) -> str:
    return spec.overlay["arm_overrides"].get(arm, {}).get(line["id"], line["text"])


def render_prompt(spec, res, board: dict, items: List[Item], units: List[Unit], risk_level: str, conf: str, arm: str = "S3"):
    """Trả (system, user). Mọi dòng mệnh lệnh = spec.prompt.lines (L3 có thể bị overlay thay ở arm S1a)."""
    P = spec.data["prompt"]; lab = spec.overlay["labels"]
    parts = [res["TASK"], "", conclusion_line(spec, risk_level, conf, board.get("agreement_level", "")), ""]
    parts += [arm_line(spec, l, arm) for l in P["lines"]]
    parts += ["", lab["pack_header"], pack_rows(spec, res, items), "", lab["units_header"], unit_rows(spec, units), "",
              lab["board_header"], board_text(spec, board), "", lab["contract_header"],
              contract_skeleton(spec, [u.uid for u in units], len(board.get("intervention_suggestions") or []))]
    return P["system"], "\n".join(parts)


def render_retry(spec, res, items: List[Item], units_by_uid: Dict[str, Unit], parts_info: Dict[str, dict], arm: str = "S3") -> (str, str):
    """parts_info[part_id] = {"old": str, "errors": [str]}; unit → kèm hàng gói + dòng unit; kèm các dòng mệnh lệnh của spec."""
    ov = spec.overlay["retry_request"]; P = spec.data["prompt"]
    uids = [p for p in parts_info if p in units_by_uid]
    codes = [c for p in uids for c in units_by_uid[p].codes]
    rows = [ov["header"], ""] + [arm_line(spec, l, arm) for l in P["lines"]] + [""]
    if codes:
        rows += [spec.overlay["labels"]["pack_header"], pack_rows(spec, res, items, only=list(dict.fromkeys(codes))), "",
                 spec.overlay["labels"]["units_header"], unit_rows(spec, [units_by_uid[p] for p in uids]), ""]
    for pid, info in parts_info.items():
        ev = " // ".join(pack_rows(spec, res, items, only=[c]) for c in units_by_uid[pid].codes) if pid in units_by_uid else spec.overlay["labels"]["pack_row_missing"]
        rows.append(ov["unit_row"].format(uid=pid, evidence_rows=ev, old=json.dumps(info["old"], ensure_ascii=False), errors="; ".join(info["errors"])))
    rows += ["", ov["footer"]]
    return P["system"], "\n".join(rows)
