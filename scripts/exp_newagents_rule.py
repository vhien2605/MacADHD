"""Tầng luật, 20 seed (40-59): hệ cũ vs hệ mới (Pupil cũ + Gaze chỉ Lévy·LR + Behavioral cũ + WISC)
và từng thay đổi riêng lẻ — cùng khung đo scripts/exp_lit_methods.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd, warnings
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
warnings.filterwarnings("ignore")
from agents.specialist import QC_COLS
from scripts.exp_lit_methods import run_channel, channel_metrics, system_metrics

df = pd.read_csv("data/processed/features_v2.csv"); df = df[df.label.notna()].reset_index(drop=True)
y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
cfg = lambda cols, clf="rf": dict(cols=cols, fixed=list(range(len(cols))), pools=[], clf=clf)
pre = lambda p: [c for c in df.columns if c.startswith(p) and c not in QC_COLS]
C = {"P0": cfg(pre("pupil_")), "G0": cfg([c for c in pre("gaze_") if not c.startswith("gaze_levy_")]),
     "G3": cfg(pre("gaze_levy_"), "lr"), "B0": cfg([c for c in pre("behav_") if not c.startswith("behav_wisc_")]),
     "B1": cfg(pre("behav_"))}
SYS = {"old": ("G0", "B0"), "gaze": ("G3", "B0"), "behav": ("G0", "B1"), "new": ("G3", "B1")}


def one(seed):
    res = {k: run_channel(df[c["cols"]].to_numpy(float), y, groups, seed, c) for k, c in C.items()}
    rows = [dict(seed=seed, config=k, **dict(zip(("acc", "f1", "auc"), channel_metrics(y, res[k])))) for k in C]
    rows += [dict(seed=seed, config=f"MAS {k}", **dict(zip(("acc", "f1", "auc"),
                  system_metrics(y, [res["P0"], res[g], res[b]])))) for k, (g, b) in SYS.items()]
    return rows


R = pd.DataFrame([r for rs in Parallel(n_jobs=10)(delayed(one)(s) for s in range(40, 60)) for r in rs])
out = Path("outputs/exp_newagents"); out.mkdir(parents=True, exist_ok=True); R.to_csv(out / "rule_per_seed.csv", index=False)
ref = R[R.config == "MAS old"].set_index("seed").sort_index()
rows = []
for c in R.config.unique():
    m = R[R.config == c].set_index("seed").sort_index(); row = dict(config=c)
    for k in ("acc", "f1", "auc"):
        row[k], row[k + "_sd"] = m[k].mean(), m[k].std()
        if c.startswith("MAS") and c != "MAS old":
            row[f"d_{k}"] = (m[k] - ref[k]).mean(); row[f"p_{k}"] = wilcoxon(m[k], ref[k]).pvalue
    if c.startswith("MAS") and c != "MAS old":
        row["wins_auc"] = f"{int((m.auc > ref.auc).sum())}/20"
    rows.append(row)
S = pd.DataFrame(rows); S.to_csv(out / "rule_summary.csv", index=False)
print(S.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
seed40 = R[R.seed == 40].set_index("config")[["acc", "f1", "auc"]]; print("\nseed 40:\n", seed40.round(3).to_string())
