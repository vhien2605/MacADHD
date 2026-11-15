"""
Đối chiếu chiều y văn (data/literature/mechanisms.json) với chính 50 trẻ của dataset (28 off-ADHD vs 22 Ctrl).

Với mỗi đặc trưng của mỗi construct: trung vị hai nhóm, AUC (ADHD > Ctrl), Mann-Whitney p, và kết luận
  fits      cùng chiều y văn, p < 0,05
  trend     cùng chiều, p >= 0,05 nhưng |AUC − 0,5| >= 0,1
  not_shown không thấy khác biệt
  opposite  ngược chiều, p < 0,05
Đây là so sánh MÔ TẢ cấp nhóm trên toàn bộ trẻ (không dùng để dự đoán, không chạm benchmark). Đặc trưng của mạng Choi
lấy từ data/processed/pupil_phase_signal.csv (mức, đã trừ nghỉ) và pupil_phase_shape.csv (hình dạng trên đầu vào z).

    .venv/bin/python scripts/mechanism_concordance.py   # -> data/processed/mechanism_concordance.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

MECH = Path("data/literature/mechanisms.json")
OUT = Path("data/processed/mechanism_concordance.csv")


def verdict(auc: float, p: float, expect: str) -> str:
    same = (auc > 0.5) == (expect == "higher")
    if p < 0.05:
        return "fits" if same else "opposite"
    return "trend" if same and abs(auc - 0.5) >= 0.1 else "not_shown"


def compare(x: pd.Series, adhd: pd.Series) -> tuple[float, float, float, float]:
    a, c = x[adhd].dropna(), x[~adhd].dropna()
    u, p = mannwhitneyu(a, c)
    return float(a.median()), float(c.median()), float(u / (len(a) * len(c))), float(p)


def main() -> None:
    mech = json.loads(MECH.read_text(encoding="utf8"))
    feats = pd.read_csv("data/processed/features_v2_nowisc.csv")
    feats = feats[feats.group.isin(["off-ADHD", "Ctrl"])]
    sig = pd.read_csv("data/processed/pupil_phase_signal.csv")
    sig = sig[sig.group.isin(["off-ADHD", "Ctrl"])]
    shape = pd.read_csv("data/processed/pupil_phase_shape.csv").merge(sig[["subject", "group"]], on="subject")
    rows = []
    for c in mech["constructs"]:
        fdir = c.get("feature_direction", {})
        items = [("feature", f, feats, f, fdir.get(f, c["adhd_direction"])) for f in c["features"] if f in feats]
        for phase, feat in c["choi"]:
            if feat == "level":
                items.append(("choi", f"choiphase_{phase}·level", sig, f"pupil_phase_{phase}_all", c["adhd_direction"]))
            else:
                items.append(("choi", f"choiphase_{phase}·{feat}", shape, f"{phase}__{feat}", c["adhd_direction"]))
        for kind, name, df, col, expect in items:
            ma, mc, auc, p = compare(df[col], df.group.eq("off-ADHD"))
            rows.append({"construct": c["id"], "evidence": c["evidence"], "kind": kind, "feature": name,
                         "expect_adhd": expect, "adhd_median": round(ma, 4), "ctrl_median": round(mc, 4),
                         "auc": round(auc, 3), "p": round(p, 4), "verdict": verdict(auc, p, expect)})
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out.to_string(index=False))
        print()
        print(out.groupby("construct").verdict.value_counts().unstack(fill_value=0))


if __name__ == "__main__":
    main()
