"""
Có thật cần cả 4 thống kê tản mạn không?

22 đại lượng x 4 thống kê = 88 cột. Con số 4 là do tôi chọn, không có căn cứ.
Script này bỏ từng họ thống kê ra rồi đo lại, để biết cái nào thực sự đóng góp.
Cấu hình gộp giữ nguyên bản đang dùng: phân vị theo nhóm tham chiếu + sum rule.
"""
from __future__ import annotations
import argparse, sys, warnings
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from agents.specialist import AGENTS, QC_COLS, RF_PARAMS

NAMES = ["Pupillometry", "Oculomotor", "Behavioral"]
STATS = ("sd", "cv", "skew", "iqr")


def cols_of(df, agent, keep):
    pre = AGENTS[agent]
    out = []
    for c in df.columns:
        if not c.startswith(pre) or c in QC_COLS or c.startswith("n_trials"):
            continue
        suf = c.rsplit("_", 1)[-1]
        if suf in STATS and suf not in keep:
            continue
        out.append(c)
    return out


def make_rf():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", RandomForestClassifier(**RF_PARAMS))])


def run(df, y, g, seed, keep):
    n = len(y); fused = np.zeros(n); pred = np.zeros(n, int)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, te in cv.split(df, y, g):
        P_te = np.zeros((len(te), 3)); P_tr = np.zeros((len(tr), 3))
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
        for j, a in enumerate(NAMES):
            X = df[cols_of(df, a, keep)].to_numpy(float)
            m = make_rf(); m.fit(X[tr], y[tr]); P_te[:, j] = m.predict_proba(X[te])[:, 1]
            for ia, ib in inner.split(X[tr], y[tr], g[tr]):
                mi = make_rf(); mi.fit(X[tr][ia], y[tr][ia])
                P_tr[ib, j] = mi.predict_proba(X[tr][ib])[:, 1]
        R_te = np.zeros_like(P_te); R_tr = np.zeros_like(P_tr)
        for j in range(3):                       # phân vị theo nhóm tham chiếu = tập train
            ref = np.sort(P_tr[:, j])
            R_tr[:, j] = np.searchsorted(ref, P_tr[:, j], "right") / len(ref)
            R_te[:, j] = np.searchsorted(ref, P_te[:, j], "right") / len(ref)
        f_te, f_tr = R_te.mean(1), R_tr.mean(1)  # sum rule
        fused[te] = f_te
        fpr, tpr, thr = roc_curve(y[tr], f_tr)
        pred[te] = (f_te >= thr[int(np.argmax(tpr - fpr))]).astype(int)
    return accuracy_score(y, pred), f1_score(y, pred), roc_auc_score(y, fused)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=40)
    args = ap.parse_args()
    df = pd.read_csv("data/processed/features.csv")
    df = df[df.label.notna()].reset_index(drop=True)
    y = df.label.astype(int).to_numpy(); g = df.subject.to_numpy()
    seeds = range(args.seed_start, args.seed_start + args.seeds)

    cfgs = [("không có thống kê nào (chỉ tầng 1)", ())]
    cfgs += [(f"chỉ {s}", (s,)) for s in STATS]
    cfgs += [(f"bỏ {s}", tuple(x for x in STATS if x != s)) for s in STATS]
    cfgs += [("đủ cả 4 (đang dùng)", STATS)]

    print(f"seed {seeds.start}-{seeds.stop-1}\n")
    print(f"{'Cấu hình':<34}{'n_feat':>7}{'ACC':>9}{'F1':>9}{'AUC':>9}")
    print("-" * 68)
    res = {}
    for lab, keep in cfgs:
        nf = sum(len(cols_of(df, a, keep)) for a in NAMES)
        M = np.array([run(df, y, g, s, keep) for s in seeds]); res[lab] = M
        print(f"{lab:<34}{nf:>7}{M[:,0].mean():>9.3f}{M[:,1].mean():>9.3f}{M[:,2].mean():>9.3f}", flush=True)
    base = res["đủ cả 4 (đang dùng)"]
    print("\nSo cặp với 'đủ cả 4':")
    for lab, M in res.items():
        if lab == "đủ cả 4 (đang dùng)": continue
        line = f"  {lab:<32}"
        for i, nm in [(0, "ACC"), (2, "AUC")]:
            d = M[:, i] - base[:, i]
            p = wilcoxon(M[:, i], base[:, i]).pvalue if d.std() > 0 else 1.0
            line += f"  {nm} {d.mean():+.3f} (p={p:.3f})"
        print(line)


if __name__ == "__main__":
    main()
