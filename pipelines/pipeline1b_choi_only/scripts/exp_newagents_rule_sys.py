"""Như exp_newagents_rule.py nhưng hợp nhất ĐÚNG như hệ thật (agents/board.py · rule_based_baseline):
phân vị trong điểm OOF của nhóm tham chiếu train (cohort_percentile) -> trung bình 3 kênh -> ngưỡng CỐ ĐỊNH 0,5."""
import os
os.environ["MASADHD_NORM"] = "percentile"   # trước khi import _bench
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, warnings
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
warnings.filterwarnings("ignore")
from agents.specialist import QC_COLS
from scripts.exp_lit_methods import run_channel

df = pd.read_csv("data/processed/features_v2.csv"); df = df[df.label.notna()].reset_index(drop=True)
y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
cfg = lambda cols, clf="rf": dict(cols=cols, fixed=list(range(len(cols))), pools=[], clf=clf)
pre = lambda p: [c for c in df.columns if c.startswith(p) and c not in QC_COLS]
C = {"P0": cfg(pre("pupil_")), "G0": cfg([c for c in pre("gaze_") if not c.startswith("gaze_levy_")]),
     "G3": cfg(pre("gaze_levy_"), "lr"),
     "G4": cfg(pre("gaze_")),   # flow 3: gaze cũ (fixation, saccade…) + Lévy, RF
     "B0": cfg([c for c in pre("behav_") if not c.startswith("behav_wisc_")]),
     "B1": cfg(pre("behav_"))}
SYS = {"old": ("G0", "B0"), "gaze": ("G3", "B0"), "behav": ("G0", "B1"), "new": ("G3", "B1"),
       "levyold": ("G4", "B1"),
       "levyold_b0": ("G4", "B0")}   # Lévy + gaze cũ, Behavioral cũ (không WISC) — so riêng kênh gaze với "old" / "gaze"       # = MASADHD_GAZE=levyold + WISC (features_v2), so sánh với "new" (chỉ Lévy)


def fused(res, keys):
    s = np.zeros(len(y))
    for k in range(5):
        fs = [res[c][k] for c in keys]
        s[fs[0]["te"]] = np.round(np.mean(np.column_stack([f["pct_te"] for f in fs]), axis=1), 4)
    return s


def one(seed):
    res = {k: run_channel(df[c["cols"]].to_numpy(float), y, groups, seed, c) for k, c in C.items()}
    out = []
    for k, (g, b) in SYS.items():
        s = fused(res, ["P0", g, b]); lab = (s >= 0.5).astype(int)
        out.append(dict(seed=seed, config=f"MAS {k}", acc=accuracy_score(y, lab), f1=f1_score(y, lab), auc=roc_auc_score(y, s)))
    return out


R = pd.DataFrame([r for rs in Parallel(n_jobs=10)(delayed(one)(s) for s in range(40, 60)) for r in rs])
out = Path("outputs/exp_newagents"); R.to_csv(out / "rule_sys_per_seed.csv", index=False)
ref = R[R.config == "MAS old"].set_index("seed").sort_index(); rows = []
for c in R.config.unique():
    m = R[R.config == c].set_index("seed").sort_index(); row = dict(config=c)
    for k in ("acc", "f1", "auc"):
        row[k], row[k + "_sd"] = m[k].mean(), m[k].std()
        if c != "MAS old":
            row[f"d_{k}"] = (m[k] - ref[k]).mean(); row[f"p_{k}"] = wilcoxon(m[k], ref[k]).pvalue if (m[k] != ref[k]).any() else 1.0
    if c != "MAS old":
        row["wins_auc"] = f"{int((m.auc > ref.auc).sum())}/20"; row["wins_acc"] = f"{int((m.acc > ref.acc).sum())}/20"
    rows.append(row)
S = pd.DataFrame(rows); S.to_csv(out / "rule_sys_summary.csv", index=False)
print(S.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nseed 40:", R[R.seed == 40].set_index("config")[["acc", "f1", "auc"]].round(3).to_dict("index"))
