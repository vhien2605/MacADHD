"""
Hướng 2: chấm điểm TỪNG TRIAL rồi mới tổng hợp lên cấp trẻ.

Cách hiện tại lấy trung bình 160 trial thành một con số rồi mới đưa vào model.
Trung bình xoá mất độ tản mạn — mà tài liệu ADHD coi sự không ổn định giữa các
lần làm (IIV) là dấu hiệu tách nhóm mạnh hơn cả hiệu suất trung bình.

Ở đây: RF học trên từng trial -> mỗi trial có một xác suất -> tổng hợp phân bố
160 xác suất đó bằng trung bình, ĐỘ LỆCH CHUẨN, độ lệch phân bố, tứ phân vị.

Hai biến thể tổng hợp:
  mean  : chỉ lấy trung bình xác suất trial (tương đương cách cũ, để đối chứng)
  stack : model tầng hai học trên toàn bộ thống kê phân bố (mean/sd/skew/...)

Chống rò rỉ: chia fold theo Subject ở cả hai tầng; thống kê phân bố của tập
train được lấy out-of-fold BÊN TRONG tập train (nested), không lấy từ model đã
nhìn thấy chính trial đó.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import AGENTS, QC_COLS, RF_PARAMS

NAMES = ["Pupillometry", "Oculomotor", "Behavioral"]
PRIOR = {"Pupillometry": 0.85, "Oculomotor": 0.55, "Behavioral": 1.00}

# RF cấp trial: nhiều mẫu hơn 200 lần nên cho phép cây sâu hơn cấp phiên
TRIAL_RF = dict(RF_PARAMS)
TRIAL_RF.update(n_estimators=200, max_depth=8, min_samples_leaf=20, n_jobs=-1)

COND_COLS = ["cond_load", "cond_distractor", "cond_probe_present", "trial_pos"]


def trial_cols(df, agent):
    pre = AGENTS[agent]
    return [c for c in df.columns if c.startswith(pre) and c not in QC_COLS] + COND_COLS


def make_trial_rf():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(**TRIAL_RF)),
    ])


def aggregate(prob, sess_id):
    """160 xác suất trial của một phiên -> vector thống kê phân bố."""
    out, keys = {}, None
    for s in np.unique(sess_id):
        p = prob[sess_id == s]
        stats = {
            "mean": p.mean(),
            "sd": p.std(),                        # <- IIV: điểm mấu chốt của hướng này
            "skew": skew(p) if p.size > 2 else 0.0,
            "q25": np.quantile(p, 0.25),
            "q50": np.quantile(p, 0.50),
            "q75": np.quantile(p, 0.75),
            "frac_hi": float((p > 0.5).mean()),
            "frac_vhi": float((p > 0.7).mean()),
        }
        keys = list(stats)
        out[s] = [stats[k] for k in keys]
    return out, keys


def agent_session_scores(tr_df, te_df, agent, seed, mode):
    """Trả (score_train_oof, score_test) ở cấp phiên cho một agent."""
    cols = trial_cols(tr_df, agent)
    y_tr_trial = tr_df.label.to_numpy(int)
    g_tr = tr_df.subject.to_numpy()

    # xác suất trial out-of-fold TRONG tập train (để tầng hai không nhìn thấy chính nó)
    oof = np.zeros(len(tr_df))
    inner = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
    for a, b in inner.split(tr_df, y_tr_trial, g_tr):
        m = make_trial_rf()
        m.fit(tr_df[cols].to_numpy(float)[a], y_tr_trial[a])
        oof[b] = m.predict_proba(tr_df[cols].to_numpy(float)[b])[:, 1]

    full = make_trial_rf()
    full.fit(tr_df[cols].to_numpy(float), y_tr_trial)
    p_te = full.predict_proba(te_df[cols].to_numpy(float))[:, 1]

    A_tr, keys = aggregate(oof, tr_df.session_id.to_numpy())
    A_te, _ = aggregate(p_te, te_df.session_id.to_numpy())

    if mode == "mean":
        i = keys.index("mean")
        return {s: v[i] for s, v in A_tr.items()}, {s: v[i] for s, v in A_te.items()}

    sess_tr = sorted(A_tr)
    X = np.array([A_tr[s] for s in sess_tr])
    y = np.array([tr_df.loc[tr_df.session_id == s, "label"].iloc[0] for s in sess_tr], int)
    meta = Pipeline([("sc", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))])
    meta.fit(X, y)
    sess_te = sorted(A_te)
    p2 = meta.predict_proba(np.array([A_te[s] for s in sess_te]))[:, 1]
    return ({s: v for s, v in zip(sess_tr, meta.predict_proba(X)[:, 1])},
            {s: v for s, v in zip(sess_te, p2)})


def run(trials, sess, y, groups, seed, mode):
    P = np.zeros((len(sess), 3))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, te in cv.split(sess, y, groups):
        tr_ids = set(sess.session_id.to_numpy()[tr])
        te_ids = set(sess.session_id.to_numpy()[te])
        tr_df = trials[trials.session_id.isin(tr_ids)]
        te_df = trials[trials.session_id.isin(te_ids)]
        for j, agent in enumerate(NAMES):
            _, s_te = agent_session_scores(tr_df, te_df, agent, seed, mode)
            for pos in te:
                P[pos, j] = s_te[sess.session_id.iloc[pos]]

    prior = np.array([PRIOR[n] for n in NAMES])
    w = prior[None, :] * (0.5 + 0.5 * np.abs(P - 0.5) * 2)
    fused = (P * w).sum(1) / w.sum(1)

    pred = np.zeros(len(y), int)
    for tr, te in cv.split(sess, y, groups):
        fpr, tpr, thr = roc_curve(y[tr], fused[tr])
        pred[te] = (fused[te] >= thr[int(np.argmax(tpr - fpr))]).astype(int)

    return (accuracy_score(y, pred), f1_score(y, pred), roc_auc_score(y, fused),
            {n: roc_auc_score(y, P[:, j]) for j, n in enumerate(NAMES)},
            max(accuracy_score(y, (fused >= t).astype(int)) for t in np.unique(fused)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", default="data/processed/trials.csv")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--modes", default="mean,stack")
    args = ap.parse_args()

    tdf = pd.read_csv(args.trials)
    tdf = tdf[tdf.label.notna()].copy()
    tdf["label"] = tdf.label.astype(int)
    # một trẻ off-med chỉ có 1 phiên trong T1 nên session_id = subject là đủ
    tdf["session_id"] = tdf.subject

    sess = (tdf.groupby("session_id")
              .agg(subject=("subject", "first"), label=("label", "first"))
              .reset_index())
    y = sess.label.to_numpy(int)
    groups = sess.subject.to_numpy()
    print(f"T1: {len(sess)} phiên ({(y==0).sum()} Ctrl / {(y==1).sum()} ADHD), "
          f"{len(tdf)} trial\n")

    hdr = f"{'Tổng hợp':<22}{'ACC':>15}{'F1':>15}{'AUC':>15}{'ACC trần':>10}   AUC agent (P/O/B)"
    print(hdr); print("-" * (len(hdr) + 6))
    store = {}
    for mode in args.modes.split(","):
        A, F, U, T, per = [], [], [], [], []
        for seed in range(args.seeds):
            a, f, u, pa, t = run(tdf, sess, y, groups, seed, mode)
            A.append(a); F.append(f); U.append(u); T.append(t); per.append(pa)
            print(f"   ..{mode} seed {seed}: AUC {u:.3f}", flush=True)
        store[mode] = np.array(U)
        pm = {n: np.mean([p[n] for p in per]) for n in NAMES}
        print(f"{mode:<22}{np.mean(A):>9.3f} ±{np.std(A):<5.3f}{np.mean(F):>9.3f} ±{np.std(F):<5.3f}"
              f"{np.mean(U):>9.3f} ±{np.std(U):<5.3f}{np.mean(T):>10.3f}   "
              f"{pm['Pupillometry']:.3f} / {pm['Oculomotor']:.3f} / {pm['Behavioral']:.3f}",
              flush=True)

    print("\nĐối chứng cấp phiên (hệ hiện tại): ACC 0,752  F1 0,741  AUC 0,849  trần 0,808")
    if len(store) == 2:
        a, b = store["stack"], store["mean"]
        print(f"stack - mean: ΔAUC {(a-b).mean():+.4f}  thắng {(a>b).sum()}/{len(a)}  "
              f"p={wilcoxon(a,b).pvalue:.3f}")


if __name__ == "__main__":
    main()
