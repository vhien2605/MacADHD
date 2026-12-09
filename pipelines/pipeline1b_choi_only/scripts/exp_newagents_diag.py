"""Chẩn đoán: vì sao hệ mới (Gaze Lévy·LR + WISC) tăng AUC mà accuracy/F1 không tăng ở hệ thật
(phân vị + ngưỡng 0,5). 20 seed: sensitivity/specificity, phân vị trung bình của kênh Gaze theo nhóm,
và accuracy nếu ngưỡng chọn bằng Youden trên train thay cho 0,5 cố định."""
import os
os.environ["MASADHD_NORM"] = "percentile"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, warnings
from joblib import Parallel, delayed
from sklearn.metrics import roc_curve
warnings.filterwarnings("ignore")
from agents.specialist import QC_COLS
from scripts.exp_lit_methods import run_channel

df = pd.read_csv("data/processed/features_v2.csv"); df = df[df.label.notna()].reset_index(drop=True)
y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
cfg = lambda cols, clf="rf": dict(cols=cols, fixed=list(range(len(cols))), pools=[], clf=clf)
pre = lambda p: [c for c in df.columns if c.startswith(p) and c not in QC_COLS]
C = {"P0": cfg(pre("pupil_")), "G0": cfg([c for c in pre("gaze_") if not c.startswith("gaze_levy_")]),
     "G3": cfg(pre("gaze_levy_"), "lr"), "B0": cfg([c for c in pre("behav_") if not c.startswith("behav_wisc_")]),
     "B1": cfg(pre("behav_"))}
SYS = {"old": ("P0", "G0", "B0"), "new": ("P0", "G3", "B1")}


def one(seed):
    res = {k: run_channel(df[c["cols"]].to_numpy(float), y, groups, seed, c) for k, c in C.items()}
    rows = []
    for name, keys in SYS.items():
        s, lab_y = np.zeros(len(y)), np.zeros(len(y), int)
        for k in range(5):
            fs = [res[c][k] for c in keys]
            te, tr = fs[0]["te"], fs[0]["tr"]
            s_te = np.round(np.mean(np.column_stack([f["pct_te"] for f in fs]), 1), 4)
            s_tr = np.round(np.mean(np.column_stack([f["pct_tr"] for f in fs]), 1), 4)
            fpr, tpr, thr = roc_curve(y[tr], s_tr); t = thr[np.argmax(tpr - fpr)]
            s[te], lab_y[te] = s_te, (s_te >= t).astype(int)
        lab = (s >= 0.5).astype(int)
        # trần trên: ngưỡng tốt nhất chọn GIAN LẬN trên chính tập test — không ngưỡng thật nào vượt được
        oracle = max(((s >= t).astype(int) == y).mean() for t in np.unique(np.r_[s, 0, 1]))
        g = np.zeros(len(y))
        for f_ in res[keys[1]]:
            g[f_["te"]] = f_["pct_te"]
        rows.append(dict(seed=seed, sys=name, acc=(lab == y).mean(), sens=lab[y == 1].mean(), spec=1 - lab[y == 0].mean(),
                         acc_youden=(lab_y == y).mean(), acc_oracle=oracle, gaze_pct_adhd=g[y == 1].mean(), gaze_pct_ctrl=g[y == 0].mean(),
                         fused_adhd=s[y == 1].mean(), fused_ctrl=s[y == 0].mean(), n_near=int(((s > .4) & (s < .6)).sum())))
    return rows


R = pd.DataFrame([r for rs in Parallel(n_jobs=8)(delayed(one)(s) for s in range(40, 60)) for r in rs])
R.to_csv("outputs/exp_newagents/diag_per_seed.csv", index=False)
print(R.groupby("sys").mean(numeric_only=True).drop(columns="seed").round(3).T.to_string())
