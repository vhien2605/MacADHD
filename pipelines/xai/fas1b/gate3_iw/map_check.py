"""Gate 3 thí điểm Importance-weighted Evidence Coverage — BƯỚC 1 (dev2, 01/12/2026), CHƯA tính w.
(a) Bảng ánh xạ item -> cột mô hình theo kênh trên 50 ca v4; (b) xác nhận import read-only `eraser_1b.py` (30fff6a0) dựng lại được fold,
hàm điểm (kiểm lệch > 1e-3 so với trace), median trẻ chứng trong fold train, và tập mục được dẫn theo Gate 2 (`_cited_features`).
Không sửa eraser_1b; không tính Δ_i / w_i / A_w; chỉ CPU. Đầu ra: out_map/map_table.csv, out_map/map_summary.json.
Chạy: macadhd/.venv/bin/python -B pipelines/xai/fas1b/gate3_iw/map_check.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAS = HERE.parent
sys.path.insert(0, str(FAS))
import eraser_1b as E  # noqa: E402  (import read-only; đặt MASADHD_PUPIL_SEQ="" như Gate 2)
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold  # noqa: E402

PINS = {FAS / "eraser_1b.py": "30fff6a0", FAS / "doc_1b.py": "0326be89", FAS / "nguon_1b.py": "a902804c",
        E.TRACE / "clinical_reports_nemotron_cov_v4.json": "25b56f1a", E.TRACE / "cases.json": "3aaef7fa"}
CHANNEL = {"Pupil": "Pupillometry", "Eye": "Oculomotor", "Memory": "Behavioral"}


def main() -> None:
    for p, want in PINS.items():
        got = hashlib.sha1(p.read_bytes()).hexdigest()[:8]
        assert got == want, (str(p), got, want)
    reports = json.loads((E.TRACE / "clinical_reports_nemotron_cov_v4.json").read_text())
    cases_json = json.loads((E.TRACE / "cases.json").read_text())
    src = E.N.build()
    cases = src["cases"]
    df, y, groups = E.load_features(str(E.PIPE / "data" / "processed" / "features_v2_nowisc.csv"))
    rows, integrity, ncols = [], [], {}
    seen_cases = set()
    for b, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=40).split(df.index.to_numpy(), y, groups), 1):
        df_tr, y_tr = df.iloc[tr], y[tr]
        inner = [i for i, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
        agents = {n: E.fit_agent(df_tr, y_tr, n, inner) for n in E.AGENT_ORDER}
        norms = df_tr[df_tr.group == "Ctrl"]
        ref_all = {n: E._ref_values(df_tr, norms, [c for c in a.columns if c != "age"]) for n, a in agents.items()}
        for n, a in agents.items():
            ncols.setdefault(n, set()).update(c for c in a.columns if c != "age")
        for pos in te:
            sid = f"{int(df.loc[pos].subject):02d}"
            if sid not in reports:
                continue
            seen_cases.add(sid)
            values = df.loc[pos].to_dict()
            cited = set(E._cited_features(cases[sid])) if sid in cases else None
            trace = cases_json.get(sid)
            for name, a in agents.items():
                p0 = E._predict(a, values, [], ref_all[name])
                rep = next((r for r in (trace or {}).get("specialist_reports", []) if r["agent_name"] == name), None)
                if rep is not None:
                    want = rep.get("feature_model_score")
                    if want is None:
                        want = rep.get("risk_score")
                    if want is not None:
                        integrity.append({"subject": sid, "agent": name, "abs_diff": abs(p0 - float(want))})
            cols = {n: {c for c in a.columns if c != "age"} for n, a in agents.items()}
            for e in reports[sid]["evidence"]:
                ch = CHANNEL[e["domain"].split()[0]]
                eligible = bool(e.get("in_model")) and not e.get("added")
                feat = e["feature"]
                if not eligible:
                    reason = "added (không thuộc mô hình)" if e.get("added") else "in_model=False"
                    mapped = False
                elif feat.startswith("choiphase_"):
                    reason, mapped = "mục mạng pha (không phải cột mô hình đặc trưng)", False
                elif feat in cols[ch]:
                    reason, mapped = "ánh xạ được", True
                else:
                    reason, mapped = "cột không có trong mô hình của kênh (in_model nhưng không là cột)", False
                rows.append({"subject": sid, "bucket": b, "id": e["id"], "feature": feat, "channel": ch, "source": reports[sid]["source"],
                             "in_model": bool(e.get("in_model")), "added": bool(e.get("added")), "eligible_in_model_not_added": eligible,
                             "mapped_to_model_column": mapped, "reason": reason,
                             "cited_by_gate2": (feat in cited) if cited is not None else None})
    assert len(seen_cases) == 50, len(seen_cases)
    out = HERE / "out_map"
    out.mkdir(exist_ok=True)
    with (out / "map_table.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (int(r["subject"]), r["id"])))
    elig = [r for r in rows if r["eligible_in_model_not_added"]]
    by = defaultdict(Counter)
    for r in rows:
        by[r["channel"]][(r["eligible_in_model_not_added"], r["mapped_to_model_column"], r["reason"])] += 1
    summary = {
        "pins": {Path(p).name: h for p, h in PINS.items()},
        "import_eraser_1b": {"ok": True, "functions_used": ["_cited_features", "_ref_values", "_predict", "_m", "fit_agent (từ agents.specialist qua eraser_1b)", "load_features"],
                            "fold_rebuild": "StratifiedGroupKFold(5, shuffle, seed 40) + StratifiedKFold(5, shuffle, 0) trong fold train, như eraser_1b.run()",
                            "note": "fold/agents được dựng lại trong script này theo đúng đoạn code của eraser_1b.run(); run() không phơi bày hàm dựng fold riêng"},
        "integrity_p0_vs_trace": {"n": len(integrity), "max_abs_diff": max(r["abs_diff"] for r in integrity),
                                  "n_over_1e-3": sum(r["abs_diff"] > 1e-3 for r in integrity),
                                  "cases_agents_over_1e-3": [(r["subject"], r["agent"], round(r["abs_diff"], 6)) for r in integrity if r["abs_diff"] > 1e-3]},
        "n_items": len(rows), "n_cases": len(seen_cases),
        "eligible_in_model_not_added": len(elig),
        "eligible_mapped": sum(r["mapped_to_model_column"] for r in elig),
        "eligible_not_mapped": sum(not r["mapped_to_model_column"] for r in elig),
        "by_channel": {ch: {"eligible": sum(v for (e_, m, rs), v in c.items() if e_),
                            "eligible_mapped": sum(v for (e_, m, rs), v in c.items() if e_ and m),
                            "eligible_not_mapped": sum(v for (e_, m, rs), v in c.items() if e_ and not m),
                            "not_eligible": sum(v for (e_, m, rs), v in c.items() if not e_),
                            "reasons": {f"{rs}": v for (e_, m, rs), v in c.items()}} for ch, c in by.items()},
        "by_channel_source_eligible_mapped": {f"{ch}|{src_}": sum(1 for r in elig if r["channel"] == ch and r["source"] == src_ and r["mapped_to_model_column"])
                                              for ch in CHANNEL.values() for src_ in ("llm", "template")},
        "gate2_cited_set": {"definition": "eraser_1b._cited_features: feature của mã E trong observations/against/other_observations; chỉ cột có trong model của tác tử mới bị can thiệp",
                            "cited_items": sum(1 for r in rows if r["cited_by_gate2"]),
                            "cited_and_eligible_mapped": sum(1 for r in elig if r["mapped_to_model_column"] and r["cited_by_gate2"]),
                            "cited_but_not_eligible_mapped": sum(1 for r in rows if r["cited_by_gate2"] and not (r["eligible_in_model_not_added"] and r["mapped_to_model_column"])),
                            "eligible_mapped_not_cited": sum(1 for r in elig if r["mapped_to_model_column"] and not r["cited_by_gate2"])},
        "model_columns_per_agent": {n: sorted(c) for n, c in ncols.items()},
        "scope_cells": {"behavior_cases_eligible_mapped": len({r["subject"] for r in elig if r["channel"] == "Behavioral" and r["mapped_to_model_column"]}),
                        "gaze_cases_13_49": {r["subject"]: [(x["id"], x["feature"], x["mapped_to_model_column"], x["eligible_in_model_not_added"]) for x in rows if x["subject"] == r["subject"] and x["channel"] == "Oculomotor"]
                                              for r in rows if r["subject"] in ("13", "49") and r["channel"] == "Oculomotor"}},
    }
    (out / "map_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print("ghi", out)


if __name__ == "__main__":
    main()
