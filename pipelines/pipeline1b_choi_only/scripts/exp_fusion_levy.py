"""Nhánh chẩn đoán không LLM: thử các cách GỘP output 3 Specialist trên baseline Lévy (Pupil 37 · RF, Gaze 5 Lévy · LR,
Behavioral 34 · RF, không WISC). Mọi trọng số / ngưỡng chỉ học trên fold train (điểm OOF nội bộ của trẻ train) — tập
test không chạm. 5-fold theo Subject.

  sum_0.5      hiện tại: trung bình 3 phân vị, ngưỡng 0,5 (agents/board.py · rule_based_baseline)
  sum_youden   trung bình 3 phân vị, ngưỡng Youden trên OOF train
  w_auc        trọng số kênh ∝ (AUC OOF train − 0,5), ngưỡng 0,5
  w_auc_youden như trên, ngưỡng Youden
  stack_lr     Logistic Regression trên 3 phân vị OOF của train (stacking), ngưỡng 0,5 trên xác suất
  median       trung vị 3 phân vị, ngưỡng 0,5
  vote         đa số 3 nhãn kênh (mỗi kênh ngưỡng Youden trên OOF train); điểm AUC = sum

    .venv/bin/python scripts/exp_fusion_levy.py --seeds 40 41 42 43 44 --jobs 5
"""

from __future__ import annotations

import os
os.environ["MASADHD_NORM"] = "percentile"

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from agents.specialist import QC_COLS  # noqa: E402
import scripts.exp_lit_methods as L  # noqa: E402

OUT = Path("outputs/exp_fusion_levy")
df = pd.read_csv("data/processed/features_v2_nowisc.csv")
df = df[df.label.notna()].reset_index(drop=True)
y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
pre = lambda p: [c for c in df.columns if c.startswith(p) and c not in QC_COLS]  # noqa: E731
CH = {"pupil": (pre("pupil_"), "rf"), "gaze": (pre("gaze_levy_"), "lr"),
      "behav": ([c for c in pre("behav_") if not c.startswith("behav_wisc_")], "rf")}
METHODS = ["sum_0.5", "sum_youden", "w_auc", "w_auc_youden", "stack_lr", "median", "vote"]


def youden(yy, s):
    fpr, tpr, thr = roc_curve(yy, s)
    return float(thr[int(np.argmax(tpr - fpr))])


def channel_fold(X, tr, te, clf):
    """Điểm OOF nội bộ của train, phân vị của train (OOF) và của test theo nhóm tham chiếu OOF — như run_channel."""
    c = dict(fixed=list(range(X.shape[1])), pools=[], clf=clf)
    y_tr = y[tr]
    oof = np.full(len(tr), np.nan)
    for a, h in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y_tr):
        oof[h] = L.pipeline(c).fit(X[tr][a], y_tr[a]).predict_proba(X[tr][h])[:, 1]
    ref = np.sort(oof)
    raw_te = L.pipeline(c).fit(X[tr], y_tr).predict_proba(X[te])[:, 1]
    return L.normalize(ref, oof), L.normalize(ref, raw_te), youden(y_tr, oof), oof, raw_te


def one(seed):
    score = {m: np.zeros(len(y)) for m in METHODS}
    lab = {m: np.zeros(len(y), int) for m in METHODS}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, groups):
        P_tr, P_te, chlab = [], [], []
        w = []
        for cols, clf in CH.values():
            p_tr, p_te, thr, oof, raw_te = channel_fold(df[cols].to_numpy(float), tr, te, clf)
            P_tr.append(p_tr); P_te.append(p_te)
            chlab.append((raw_te >= thr).astype(int))
            w.append(max(roc_auc_score(y[tr], oof) - 0.5, 0.01))
        P_tr, P_te, w = np.column_stack(P_tr), np.column_stack(P_te), np.array(w) / sum(w)
        y_tr = y[tr]
        s_tr, s_te = P_tr.mean(1), P_te.mean(1)
        score["sum_0.5"][te], lab["sum_0.5"][te] = s_te, s_te >= 0.5
        score["sum_youden"][te], lab["sum_youden"][te] = s_te, s_te >= youden(y_tr, s_tr)
        ws_tr, ws_te = P_tr @ w, P_te @ w
        score["w_auc"][te], lab["w_auc"][te] = ws_te, ws_te >= 0.5
        score["w_auc_youden"][te], lab["w_auc_youden"][te] = ws_te, ws_te >= youden(y_tr, ws_tr)
        st = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(P_tr, y_tr).predict_proba(P_te)[:, 1]
        score["stack_lr"][te], lab["stack_lr"][te] = st, st >= 0.5
        md = np.median(P_te, 1)
        score["median"][te], lab["median"][te] = md, md >= 0.5
        score["vote"][te], lab["vote"][te] = s_te, np.column_stack(chlab).sum(1) >= 2
    return [dict(seed=seed, method=m, acc=accuracy_score(y, lab[m]), f1=f1_score(y, lab[m]), auc=roc_auc_score(y, score[m]))
            for m in METHODS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[40, 41, 42, 43, 44])
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame([r for rs in Parallel(n_jobs=a.jobs)(delayed(one)(s) for s in a.seeds) for r in rs])
    R.to_csv(OUT / "per_seed.csv", index=False)
    S = R.groupby("method", sort=False)[["acc", "f1", "auc"]].agg(["mean", "std"]).round(3)
    print(S.to_string())
    print("\nacc từng seed:\n", R.pivot(index="method", columns="seed", values="acc").loc[METHODS].to_string())


if __name__ == "__main__":
    main()
