"""
Thử áp cách làm của Liu et al. (2024) (paper_reimpl/06_liu_2024) cho Oculomotor agent, cùng giao thức với
scripts/exp_paper_pupil.py: 50 trẻ của features_v2_nowisc.csv, 5 bucket StratifiedGroupKFold theo Subject, mỗi seed
một cách xáo; mọi bước fit chỉ trên bucket train. Đo AUC / accuracy / F1 (ngưỡng 0,5) của RIÊNG kênh ánh mắt.
  current      Oculomotor agent hiện tại: 5 số mũ Lévy + tuổi, LR (make_model)
  liu          200 biến của Liu (paper_reimpl/06_liu_2024/data/features.csv), lọc Mann-Whitney p < 0,05 TRONG fold,
               XGBoost theo phụ lục của bài
  current⊕liu  trung bình cộng xác suất current và liu

    .venv/bin/python scripts/exp_paper_gaze.py --seeds 40-43,60-62
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.specialist import feature_columns, make_model   # noqa: E402

OUT = Path("outputs/exp_paper_gaze")
# Multimedia Appendix 1 của bài (trùng paper_reimpl/06_liu_2024/src/evaluate.py)
XGB_PARAMS = dict(learning_rate=0.1, reg_alpha=0.05, reg_lambda=0.05, n_estimators=100, max_depth=6,
                  subsample=1.0, min_child_weight=1, gamma=0.0, importance_type="gain")


def mw_select(X: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    keep = []
    for j in range(X.shape[1]):
        a, b = X[y == 1, j], X[y == 0, j]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 3 or len(b) < 3 or np.ptp(np.r_[a, b]) == 0:
            continue
        if mannwhitneyu(a, b).pvalue < alpha:
            keep.append(j)
    return np.array(keep, dtype=int)


def liu_fit_predict(Xtr, ytr, Xte, seed: int) -> np.ndarray:
    cols = mw_select(Xtr, ytr)
    if cols.size == 0:
        return np.full(len(Xte), ytr.mean())
    clf = XGBClassifier(**XGB_PARAMS, random_state=seed, n_jobs=1, eval_metric="logloss")
    return clf.fit(Xtr[:, cols], ytr).predict_proba(Xte[:, cols])[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features_v2_nowisc.csv")
    ap.add_argument("--liu", default="../paper_reimpl/06_liu_2024/data/features.csv")
    ap.add_argument("--seeds", default="40-43,60-62")
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    liu = pd.read_csv(args.liu)
    liu = liu[liu.group != "on-ADHD"]
    lcols = [c for c in liu.columns if c not in ("session", "subject", "group", "label", "valid_frac", "n_trials")]
    L = df[["subject"]].merge(liu[["subject"] + lcols], on="subject", how="left")[lcols].to_numpy(dtype=float)
    y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
    cur = feature_columns(df, "Oculomotor")
    Xc = df[cur].to_numpy(dtype=float)
    print(f"{len(y)} trẻ, current {len(cur)} cột, liu {len(lcols)} biến")

    seeds = [s for part in args.seeds.split(",") for s in
             (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])]
    rows = []
    for seed in seeds:
        P = {"current": np.zeros(len(y)), "liu": np.zeros(len(y))}
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df.index.to_numpy(), y, groups):
            P["current"][te] = make_model("Oculomotor").fit(Xc[tr], y[tr]).predict_proba(Xc[te])[:, 1]
            P["liu"][te] = liu_fit_predict(L[tr], y[tr], L[te], seed)
        P["current⊕liu"] = (P["current"] + P["liu"]) / 2
        for v, p in P.items():
            yhat = (p >= 0.5).astype(int)
            rows.append({"seed": seed, "variant": v, "auc": roc_auc_score(y, p),
                         "acc": accuracy_score(y, yhat), "f1": f1_score(y, yhat)})
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "per_seed.csv", index=False)

    base = r[r.variant == "current"].set_index("seed")
    out = ["# Oculomotor agent: hiện tại vs cách của Liu (2024)", "",
           f"50 trẻ, 5 bucket theo Subject, seed {args.seeds}. Mean ± SD qua seed.", "",
           "| Biến thể | AUC | Accuracy | F1 | ΔAUC | thắng |", "|---|---|---|---|---|---|"]
    for v, g in r.groupby("variant", sort=False):
        g = g.set_index("seed")
        d = g.auc - base.auc.loc[g.index]
        out.append(f"| {v} | {g.auc.mean():.3f} ± {g.auc.std():.3f} | {g.acc.mean():.3f} ± {g.acc.std():.3f} | "
                   f"{g.f1.mean():.3f} ± {g.f1.std():.3f} | {d.mean():+.3f} | {(d > 0).sum()}/{len(d)} |")
    (OUT / "results.md").write_text("\n".join(out) + "\n", encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
