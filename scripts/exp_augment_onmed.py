"""
Hướng 1: thêm 17 phiên on-medication vào TẬP TRAIN.

T1 hiện vứt bỏ 17 phiên on-med. Nhưng 17 trẻ đó vẫn là trẻ ADHD, nên về nguyên
tắc chúng là mẫu dương hợp lệ — đưa vào train nâng số phiên ADHD từ 28 lên 45
mà không cần thêm trẻ mới.

Không rò rỉ vì: phiên on-med chỉ được nạp cho những trẻ THUỘC FOLD TRAIN.
Nếu trẻ đó nằm trong fold test thì cả hai phiên của em đều bị giữ ngoài.

Rủi ro đã biết trước: đo ở T2 cho thấy trạng thái on-med nằm GIỮA off-med và
nhóm chứng (ví dụ TEPR probe 154 → 247 → 342). Thêm chúng như mẫu dương có thể
làm nhoè ranh giới, nên thử nhiều mức sample_weight.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import AGENTS, QC_COLS, RF_PARAMS

NAMES = ["Pupillometry", "Oculomotor", "Behavioral"]
PRIOR = {"Pupillometry": 0.85, "Oculomotor": 0.55, "Behavioral": 1.00}


def cols_of(df, agent):
    pre = AGENTS[agent]
    return [c for c in df.columns if c.startswith(pre) and c not in QC_COLS]


def make_rf():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(**RF_PARAMS)),
    ])


def run(df_t1, df_on, y, groups, seed, w_onmed):
    """Một lượt xoay vòng; w_onmed=0 nghĩa là không dùng phiên on-med."""
    P = np.zeros((len(y), 3))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, te in cv.split(df_t1.index.to_numpy(), y, groups):
        train_subjects = set(groups[tr])
        # chỉ lấy phiên on-med của trẻ NẰM TRONG fold train
        extra = df_on[df_on.subject.isin(train_subjects)] if w_onmed > 0 else df_on.iloc[:0]

        for j, agent in enumerate(NAMES):
            cols = cols_of(df_t1, agent)
            X_tr = df_t1[cols].to_numpy(float)[tr]
            y_tr = y[tr]
            sw = np.ones(len(tr))
            if len(extra):
                X_tr = np.vstack([X_tr, extra[cols].to_numpy(float)])
                y_tr = np.r_[y_tr, np.ones(len(extra), dtype=int)]  # on-med vẫn là ADHD
                sw = np.r_[sw, np.full(len(extra), w_onmed)]
            m = make_rf()
            m.fit(X_tr, y_tr, clf__sample_weight=sw)
            P[te, j] = m.predict_proba(df_t1[cols].to_numpy(float)[te])[:, 1]

    prior = np.array([PRIOR[n] for n in NAMES])
    conf = np.abs(P - 0.5) * 2
    w = prior[None, :] * (0.5 + 0.5 * conf)
    fused = (P * w).sum(1) / w.sum(1)

    pred = np.zeros(len(y), dtype=int)
    for tr, te in cv.split(df_t1.index.to_numpy(), y, groups):
        fpr, tpr, thr = roc_curve(y[tr], fused[tr])
        pred[te] = (fused[te] >= thr[int(np.argmax(tpr - fpr))]).astype(int)

    return (accuracy_score(y, pred), f1_score(y, pred), roc_auc_score(y, fused),
            {n: roc_auc_score(y, P[:, j]) for j, n in enumerate(NAMES)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()

    df_all = pd.read_csv(args.features)
    df_t1 = df_all[df_all.label.notna()].reset_index(drop=True)
    df_on = df_all[df_all.group == "on-ADHD"].reset_index(drop=True)
    y = df_t1.label.astype(int).to_numpy()
    groups = df_t1.subject.to_numpy()

    print(f"T1: {len(df_t1)} phiên ({(y==0).sum()} Ctrl / {(y==1).sum()} ADHD)")
    print(f"Bổ sung khả dụng: {len(df_on)} phiên on-medication\n")

    hdr = f"{'sample_weight':<16}{'ACC':>15}{'F1':>15}{'AUC':>15}   AUC từng agent (P/O/B)"
    print(hdr); print("-" * (len(hdr) + 8))

    store = {}
    for w in [0.0, 0.25, 0.5, 1.0]:
        A, F, U, per = [], [], [], []
        for seed in range(args.seeds):
            a, f, u, pa = run(df_t1, df_on, y, groups, seed, w)
            A.append(a); F.append(f); U.append(u); per.append(pa)
        store[w] = np.array(U)
        pm = {n: np.mean([p[n] for p in per]) for n in NAMES}
        label = "0 (không dùng)" if w == 0 else f"{w}"
        print(f"{label:<16}{np.mean(A):>9.3f} ±{np.std(A):<5.3f}{np.mean(F):>9.3f} ±{np.std(F):<5.3f}"
              f"{np.mean(U):>9.3f} ±{np.std(U):<5.3f}   "
              f"{pm['Pupillometry']:.3f} / {pm['Oculomotor']:.3f} / {pm['Behavioral']:.3f}")

    base = store[0.0]
    print()
    for w in [0.25, 0.5, 1.0]:
        d = store[w] - base
        p = wilcoxon(store[w], base).pvalue if d.std() > 0 else 1.0
        print(f"w={w}: ΔAUC {d.mean():+.4f}  thắng {(d>0).sum()}/{len(d)} seed  p={p:.3f}")


if __name__ == "__main__":
    main()
