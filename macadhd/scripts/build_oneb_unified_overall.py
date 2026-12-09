"""Replace slides 14–20 of the overall deck with one coherent Rojas 1b run.

Run from macadhd/ after exp_mas_trace and run_clinical_reports have completed.
The three Board columns use the same subject/fold/seed and vary only by LLM.
The gaze/pupil slides use one model's clinical report from its own Board trace.
"""

from __future__ import annotations

import html
import hashlib
import json
import os
import re
from pathlib import Path

from scripts import slide_case_gaze as gaze
from scripts import slide_case_pupil as pupil

ROOT = Path(os.getenv("ONEB_ROOT", "outputs/oneb_unified_20261206"))
DECK = Path(os.getenv("ONEB_DECK", "../reports/slide_va_baocao/slide tổng hợp overall.html"))
REPORT = "clinical_reports_oneb.json"
VIS_MODEL = os.getenv("ONEB_VIS_MODEL", "gptoss")
MODELS = (
    ("nemotron35", "Nemotron 3.5 Super · 120B"),
    ("gptoss", "GPT-OSS · 120B"),
    ("glm53flash", "GLM · 5.3 Flash"),
)
CHILDREN = tuple(tuple(int(x) for x in p.split(":")) for p in os.getenv("ONEB_CHILDREN", "3:2,18:17,30:46").split(","))
SUBJECTS = {f"{sid:02d}" for sid, _ in CHILDREN}
# ONEB_KEEP_BOARD=1: giữ nguyên slide 14 (so sánh 3 LLM trên trẻ #3) — chỉ được khi Board final #3 của run mới trùng nguyên văn
KEEP_BOARD = os.getenv("ONEB_KEEP_BOARD") == "1"


def field(value: object) -> str:
    return html.escape(str(value), quote=True)


def board_column(tag: str, title: str) -> str:
    run = ROOT / tag
    summary = json.loads((run / "summary.json").read_text())
    cases = json.loads((run / "cases.json").read_text())
    assert summary["seed"] == 40 and set(cases) == {"03", "18", "30"}, (tag, summary, cases.keys())
    assert all(cases[k]["board_final_source"] == "llm" for k in cases), tag
    c = cases["03"]
    assert c["bucket"] == cases["03"]["bucket"] and c["seed"] == 40
    b = c["board_final"]
    out = [f'<article class="report"><h3>{field(title)}</h3>',
           f'<p class="meta">Rojas #3 · seed 40 · fold {c["bucket"]} · '
           f'<b>{field(b["final_risk_level"])}</b> · confidence {b["overall_confidence"]:.2f} '
           f'· risk {b["weighted_risk"]:.4f} · agreement {field(b["agreement_level"])}</p>']
    for name in ("integrated_rationale", "converging_evidence", "conflicting_evidence",
                 "intervention_suggestions", "uncertainty_note", "recommendation"):
        out.append(f"<h4>{name}</h4>")
        value = b[name]
        if name == "intervention_suggestions":
            for item in value:
                out.append('<div class="intervention" lang="en">' +
                           "".join(f'<p><span class="key">{field(k)}:</span> {field(v)}</p>'
                                   for k, v in item.items()) + "</div>")
        elif isinstance(value, list):
            out.append('<ul lang="en">' + "".join(f"<li>{field(v)}</li>" for v in value) + "</ul>")
        else:
            out.append(f'<p lang="en">{field(value)}</p>')
    return "".join(out) + "</article>"


def board_slide() -> str:
    columns = "".join(board_column(tag, title) for tag, title in MODELS)
    return (f'<section class="slide"><div class="section">Experiment and Results</div>'
            f'<h2>Board final · Ba LLM, cùng ca Rojas #3 · nguyên văn đầy đủ</h2>'
            f'<p class="full-three-note">Pipeline 1b Choi · seed 40 · cùng fold và dữ liệu; '
            f'ba LLM với cấu hình giải mã tương thích từng endpoint. '
            f'Nguồn: macadhd/{ROOT}/{{nemotron35,gptoss,glm53flash}}/cases.json. '
            f'Đây là so sánh giải thích trên một ca, không phải chỉ số kiểm định.</p>'
            f'<div class="full-three">{columns}</div><span class="page">14 / 22</span></section>')


def visual_slide(sid: int, index: int, kind: str) -> str:
    assert kind in ("gaze", "pupil")
    module = gaze if kind == "gaze" else pupil
    block = module.build(index, f"UNIFIED_{kind.upper()}_{sid}")
    block = re.search(r'<section class="slide">.*?</section>', block, flags=re.S).group()
    block = block.replace('<section class="slide">',
                          f'<section class="slide vp-inline {"vp-pupil" if kind == "pupil" else ""}" '
                          f'id="oneb-{kind}-{sid}" data-child="{sid}">', 1)
    block = block.replace("</section>", '<span class="page">0 / 22</span></section>', 1)
    # cùng kiểu tiêu đề với các slide thực nghiệm chuẩn (section + h2); CSS đồng bộ nằm ở <style> của deck
    title = (f"Virtual Product · mắt của trẻ #{sid} — đối chiếu trên bảng ô chấm và đường đi thật" if kind == "gaze"
             else f"Virtual Product · đồng tử của trẻ #{sid} — đối chiếu trên đồ thị đồng tử thật")
    block = re.sub(r'<p class="eyebrow">.*?</p>\s*<p class="sub-h">.*?</p>',
                   f'<div class="section">Experiment and Results</div><h2>{title}</h2>', block, count=1, flags=re.S)
    block = block.replace("<span>0 / 0</span>", "<span></span>")
    return block


def main() -> None:
    assert VIS_MODEL in {tag for tag, _ in MODELS}
    run = ROOT / VIS_MODEL
    cases = json.loads((run / "cases.json").read_text())
    reports = json.loads((run / REPORT).read_text())
    assert set(cases) == set(reports) == SUBJECTS
    baseline = {sid: (case["seed"], case["bucket"], case["label"], case["rule_risk_level"])
                for sid, case in cases.items()}
    for tag, _ in (() if KEEP_BOARD else MODELS):
        other = json.loads((ROOT / tag / "cases.json").read_text())
        assert set(other) == set(baseline), tag
        assert {sid: (case["seed"], case["bucket"], case["label"], case["rule_risk_level"])
                for sid, case in other.items()} == baseline, f"{tag}: inconsistent subjects/folds/rule"
    assert all(cases[k]["board_final_source"] == "llm" and
               reports[k]["source"] == "llm" and not reports[k]["check_errors"]
               for k in cases), "Do not publish fallback or failed reports as 1b LLM results"
    os.environ["MASADHD_VIS_TRACE_ROOT"] = str(ROOT)
    os.environ["MASADHD_VIS_TAG"] = VIS_MODEL
    os.environ["MASADHD_VIS_REPORT_NAME"] = REPORT

    deck = DECK.read_text()
    starts = list(re.finditer(r'<section class="slide', deck))
    assert len(starts) == 22, len(starts)
    if KEEP_BOARD:
        old14 = deck[starts[13].start():starts[14].start()]
        b = cases["03"]["board_final"]
        assert "Board final · Ba LLM" in old14 and field(b["integrated_rationale"]) in old14, "Board #3 của run mới khác slide 14"
        assert all(field(v) in old14 for v in b["converging_evidence"] + b["conflicting_evidence"]), "Board #3 khác slide 14"
        new = [old14.rstrip()]
    else:
        new = [board_slide()]
    for sid, index in CHILDREN:
        new.extend((visual_slide(sid, index, "gaze"), visual_slide(sid, index, "pupil")))
    head = deck[:starts[13].start()]
    tail = deck[starts[20].start():]
    updated = head + "\n".join(new) + "\n" + tail
    assert len(re.findall(r'<section class="slide', updated)) == 22
    for slide in new[1:]:
        ids = set(re.findall(r'\bid="([^"]+)"', slide))
        targets = re.findall(r'\bdata-to="([^"]+)"', slide)
        assert targets and all(t in ids for t in targets), (targets, ids)
    DECK.write_text(updated)
    inputs = ([run / "cases.json"] if KEEP_BOARD else [ROOT / tag / "cases.json" for tag, _ in MODELS]) + [run / REPORT]
    provenance = run / "clinical_reports_oneb_provenance.json"
    if provenance.exists():
        inputs.append(provenance)
    manifest = {
        "pipeline": "pipeline1b_choi_only",
        "dataset": "Rojas-Líbano et al. 2019",
        "seed": 40,
        "subjects": list(baseline),
        "board_comparison_subject": "03",
        "visual_report_model": VIS_MODEL,
        "slide_numbers": list(range(14, 21)),
        "files": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "board_slide_kept_from_previous_deck": KEEP_BOARD,
        "gaze_replay": "macadhd/outputs/case_replay/gaze_{" + ",".join(f"{i:02d}" for _, i in CHILDREN) + "}.json",
        "pupil_replay": "macadhd/" + os.getenv("CASE_PUPIL_OUT", "outputs/case_replay/pupil_traces.json"),
    }
    (ROOT / "deck_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("Updated slides 14–20:", DECK)


if __name__ == "__main__":
    main()
