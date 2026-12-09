"""Benchmark tầng luật (không LLM) trên BASELINE MỚI: Pupil 37 đặc trưng · Gaze chỉ 5 số mũ Lévy (Papanikolaou 2024) · LR ·
Behavioral 34 đặc trưng (không WISC) — data/processed/features_v2_nowisc.csv. Hợp nhất ĐÚNG như hệ thật
(agents/board.py · rule_based_baseline): phân vị trong điểm OOF của nhóm tham chiếu train -> trung bình 3 kênh -> ngưỡng 0,5.
20 seed (40–59), 5-fold theo Subject.

  (1) từng kênh riêng (ngưỡng Youden trên OOF train của kênh)
  (2) thuật toán lõi: thay bộ phân lớp của Pupil + Behavioral (Gaze giữ Lévy · LR theo thiết kế) — 13 thuật toán
      của scripts/exp_ml_compare.py, cùng siêu tham số
  (3) cách ghép: 3 Specialist (sum rule) so với "gộp thẳng" — một model trên toàn bộ đặc trưng của 3 kênh

    .venv/bin/python scripts/exp_levy_baseline.py      # -> outputs/exp_levy_baseline/{per_seed,summary}.csv
"""

from __future__ import annotations

import os
os.environ["MASADHD_NORM"] = "percentile"   # trước khi import _bench

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from agents.specialist import QC_COLS  # noqa: E402
import scripts.exp_lit_methods as L  # noqa: E402
from scripts.exp_ml_compare import MODELS  # noqa: E402

OUT = Path("outputs/exp_levy_baseline")
df = pd.read_csv("data/processed/features_v2_nowisc.csv")
df = df[df.label.notna()].reset_index(drop=True)
y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
pre = lambda p: [c for c in df.columns if c.startswith(p) and c not in QC_COLS]  # noqa: E731
PUPIL, LEVY = pre("pupil_"), pre("gaze_levy_")
BEHAV = [c for c in pre("behav_") if not c.startswith("behav_wisc_")]


def _register():
    """Thêm 13 thuật toán vào bảng bộ phân lớp — gọi trong từng tiến trình con (joblib nạp lại module)."""
    for name, make in MODELS.items():
        L.CLFS[name] = make
cfg = lambda cols, clf: dict(cols=cols, fixed=list(range(len(cols))), pools=[], clf=clf)  # noqa: E731


def chan(cols, clf, seed):
    _register()
    return L.run_channel(df[cols].to_numpy(float), y, groups, seed, cfg(cols, clf))


def system(folds3):
    """Phân vị OOF -> trung bình 3 kênh -> ngưỡng 0,5 (như rule_based_baseline)."""
    s = np.zeros(len(y))
    for k in range(5):
        fs = [f[k] for f in folds3]
        s[fs[0]["te"]] = np.round(np.mean(np.column_stack([f["pct_te"] for f in fs]), axis=1), 4)
    lab = (s >= 0.5).astype(int)
    return accuracy_score(y, lab), f1_score(y, lab), roc_auc_score(y, s)


def one(seed):
    out = []
    add = lambda kind, name, m: out.append(dict(seed=seed, kind=kind, name=name, acc=m[0], f1=m[1], auc=m[2]))  # noqa: E731
    gaze = chan(LEVY, "lr", seed)
    for alg in MODELS:
        p, b = chan(PUPIL, alg, seed), chan(BEHAV, alg, seed)
        add("system", alg, system([p, gaze, b]))
        add("flat", alg, L.channel_metrics(y, chan(PUPIL + LEVY + BEHAV, alg, seed)))
        if alg == "RandomForest":
            add("channel", "Pupillometry · RF", L.channel_metrics(y, p))
            add("channel", "Behavioral · RF", L.channel_metrics(y, b))
    add("channel", "Oculomotor · Lévy · LR", L.channel_metrics(y, gaze))
    print("seed", seed, "xong", flush=True)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame([r for rs in Parallel(n_jobs=10)(delayed(one)(s) for s in range(40, 60)) for r in rs])
    R.to_csv(OUT / "per_seed.csv", index=False)
    ref = R[(R.kind == "system") & (R.name == "RandomForest")].set_index("seed").sort_index()
    rows = []
    for (kind, name), g in R.groupby(["kind", "name"], sort=False):
        g = g.set_index("seed").sort_index()
        row = dict(kind=kind, name=name)
        for k in ("acc", "f1", "auc"):
            row[k], row[k + "_sd"] = g[k].mean(), g[k].std()
        if kind in ("system", "flat") and not (kind == "system" and name == "RandomForest"):
            d = g.auc - ref.auc
            row["d_auc"] = d.mean()
            row["p_auc"] = wilcoxon(g.auc, ref.auc).pvalue if (d != 0).any() else 1.0
            row["wins_auc"] = int((d > 0).sum())
            row["d_acc"] = (g.acc - ref.acc).mean()
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary.csv", index=False)
    print(S.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
