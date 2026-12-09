"""Chạy bộ chấm FActScore-style 1b trên 50 báo cáo Nemotron v4 (seed 40).

    macadhd/.venv/bin/python -B pipelines/xai/fas1b/cham_1b.py [--out DIR]

Theo công thức đã ghi trong `reports/Căn cứ học thuật chấm giải thích.md`:

    f(y) = |A_y|^-1 * sum_{a in A_y} 1[a được nguồn C hỗ trợ]

`A_y` là TOÀN BỘ atomic fact liên quan trong thân báo cáo. Fact liên quan mà C
không hỗ trợ (NS) hoặc không kiểm được vì thiếu artifact (UK) đều KHÔNG được
lặng lẽ bỏ khỏi mẫu số: điểm chính là `S/(S+NS+UK)` (UK tính là not-supported,
đúng tinh thần FActScore). `S/(S+NS)` chỉ là phân tích nhạy cảm có điều kiện,
báo kèm, không thay điểm chính.

`cite` (mã E có tồn tại) và `model_dir` (hướng điểm mô hình) không phải atomic
fact về ca, nên báo riêng: `cite` là kiểm toàn vẹn trích dẫn; `model_dir` là NA
vì C không có điểm mô hình của trẻ đối chứng.

Ghi: claims.csv (từng atomic fact), per_case.csv, summary.json.
Không đọc nhãn bệnh, không gọi API, không ghi văn bản báo cáo ra ngoài thư mục cục bộ.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import doc_1b as D  # noqa: E402
import nguon_1b as N  # noqa: E402

# Atomic fact về ca. `cite`/`model_dir` báo riêng (xem docstring).
FACT_KINDS = ("pair", "direction", "range", "rank", "phase", "link")


def _f(claims: List[Dict[str, Any]], kinds: Sequence[str]) -> Dict[str, Any]:
    sub = [c for c in claims if c["kind"] in kinds]
    s = sum(c["label"] == "S" for c in sub)
    ns = sum(c["label"] == "NS" for c in sub)
    uk = sum(c["label"] == "UK" for c in sub)
    n, den = len(sub), s + ns
    return {
        "n": n, "S": s, "NS": ns, "UK": uk,
        "score": s / n if n else None,                 # FActScore: UK = not supported
        "conditional": s / den if den else None,       # phân tích nhạy cảm
        "uk_share": uk / n if n else None,
    }


def _boot(per_child: Dict[str, List[Dict[str, Any]]], kinds: Sequence[str],
          key: str = "score", reps: int = 2000, seed: int = 0) -> Dict[str, Any]:
    ids = sorted(per_child)
    if not ids:
        return {"lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = rng.choice(ids, size=len(ids), replace=True)
        v = _f([c for i in pick for c in per_child[i]], kinds)[key]
        if v is not None:
            vals.append(v)
    if not vals:
        return {"lo": None, "hi": None, "reps": 0}
    return {"lo": float(np.percentile(vals, 2.5)),
            "hi": float(np.percentile(vals, 97.5)), "reps": len(vals)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=__import__("os").environ.get("FAS1B_OUT", str(HERE / "out")))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    src = N.build()
    cases = src["cases"]
    per_child: Dict[str, List[Dict[str, Any]]] = {}
    rows = []
    for sid in sorted(cases, key=int):
        c = cases[sid]
        claims = D.claims_of_report(c["report"], c["C"], c["seq"])
        per_child[sid] = claims
        for cl in claims:
            rows.append({"subject": sid, **{k: cl.get(k) for k in
                         ("section", "idx", "kind", "eid", "feature", "printed", "expected",
                          "label", "why", "source_conflict")},
                         "text": cl.get("text", "")})

    with (out / "claims.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    per_case = []
    for sid, claims in per_child.items():
        m = _f(claims, FACT_KINDS)
        per_case.append({"subject": sid, **{k: m[k] for k in ("n", "S", "NS", "UK", "score", "conditional")}})
    with (out / "per_case.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_case[0]))
        w.writeheader()
        w.writerows(per_case)

    all_claims = [v for claims in per_child.values() for v in claims]
    kinds = sorted({c["kind"] for c in all_claims})
    fact = _f(all_claims, FACT_KINDS)
    scores = [r["score"] for r in per_case if r["score"] is not None]
    link_claims = [c for c in all_claims if c["kind"] == "link"]
    summary = {
        "scope": "50 báo cáo Nemotron v4, trace 1b seed 40; chỉ observations/against/other_observations",
        "method": {
            "formula": "FActScore f(y)=|A_y|^-1 sum 1[supported_C(a)]; UK tính là not-supported",
            "source": "gói bằng chứng dựng lại của đúng ca (nguon_1b.py), không đọc số trong báo cáo",
            "atomic_fact_types": list(FACT_KINDS),
            "excluded_from_score": {
                "cite": "kiểm mã E có tồn tại — báo riêng, không phải fact về ca",
                "model_dir": "hướng điểm mô hình — C không có điểm mô hình của trẻ đối chứng → NA",
            },
            "not_scored": "câu chỉ mô tả, không khẳng định hướng/thứ hạng/khoảng/pha/liên hệ → không sinh fact",
        },
        "n_cases": len(cases),
        "excluded": src["excluded"],
        "factscore_style": fact,
        "bootstrap_score_by_child": _boot(per_child, FACT_KINDS, "score"),
        "bootstrap_conditional_by_child": _boot(per_child, FACT_KINDS, "conditional"),
        "per_child_mean_score": float(np.mean(scores)) if scores else None,
        "per_child_median_score": float(np.median(scores)) if scores else None,
        "citation_integrity": _f(all_claims, ("cite",)),
        "model_direction_na": _f(all_claims, ("model_dir",)),
        "by_kind": {k: _f(all_claims, (k,)) for k in kinds},
        "by_section": {s: _f([c for c in all_claims if c["section"] == s], FACT_KINDS)
                       for s in sorted({c["section"] for c in all_claims})},
        "source_link_conflicts": {
            "link_claims_flagged": sum(bool(c.get("source_conflict")) for c in link_claims),
            "link_claims_total": len(link_claims),
            "evidence_items_conflicting": sum(
                1 for c in cases.values() for e in c["C"].values()
                if e.get("points_to") and D.PTS_CLASS.get(e.get("points_to")) != D.link_class(e.get("link"))),
            "evidence_items_total": sum(len(c["C"]) for c in cases.values()),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
