"""
Thử đưa WISC vào Behavioral agent — cùng khung đo với scripts/exp_lit_methods.py
(5-fold StratifiedGroupKFold theo Subject x 20 seed 40-59, RF như hiện tại).

  B0  Behavioral (cũ)          34 đặc trưng hành vi từ task
  B1  Behavioral (cũ + WISC)   + 22 chỉ số WISC-III
MAS: Pupil (cũ) + Gaze (cũ) + B0 / B1 — chỉ Behavioral thay đổi.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd, warnings
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
warnings.filterwarnings("ignore")
from agents.specialist import QC_COLS
from scripts.exp_lit_methods import run_channel, channel_metrics, system_metrics

base = pd.read_csv("data/processed/features.csv")
wisc = pd.read_csv("data/processed/wisc.csv")
W = [c for c in wisc.columns if c not in ("subject", "group", "Age", "WISC", "Gender")]
wisc = wisc.rename(columns={c: f"wisc_{c}" for c in W}); W = [f"wisc_{c}" for c in W]
df = base.merge(wisc[["subject", "group"] + W], on=["subject", "group"])
df = df[df.label.notna()].reset_index(drop=True)
y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()


def cfg(cols):
    return dict(cols=cols, fixed=list(range(len(cols))), pools=[], clf="rf")


behav0 = [c for c in base.columns if c.startswith("behav_")]
C = {"P0": cfg([c for c in base.columns if c.startswith("pupil_") and c not in QC_COLS]),
     "G0": cfg([c for c in base.columns if c.startswith("gaze_") and c not in QC_COLS]),
     "B0": cfg(behav0), "B1": cfg(behav0 + W)}


def one(seed):
    res = {k: run_channel(df[c["cols"]].to_numpy(float), y, groups, seed, c) for k, c in C.items()}
    rows = [dict(seed=seed, config=k, level="agent", **dict(zip(("acc", "f1", "auc"), channel_metrics(y, res[k]))))
            for k in ("B0", "B1")]
    rows += [dict(seed=seed, config=k, level="mas",
                  **dict(zip(("acc", "f1", "auc"), system_metrics(y, [res["P0"], res["G0"], res[k]]))))
             for k in ("B0", "B1")]
    return rows


R = pd.DataFrame([r for rs in Parallel(n_jobs=14)(delayed(one)(s) for s in range(40, 60)) for r in rs])
out = Path("outputs/exp_wisc_behav"); out.mkdir(parents=True, exist_ok=True)
R.to_csv(out / "per_seed.csv", index=False)
rows = []
for lvl in ("agent", "mas"):
    r0 = R[(R.level == lvl) & (R.config == "B0")].set_index("seed").sort_index()
    r1 = R[(R.level == lvl) & (R.config == "B1")].set_index("seed").sort_index()
    for name, m in (("B0", r0), ("B1", r1)):
        row = dict(level=lvl, config=name)
        for k in ("acc", "f1", "auc"):
            row[k], row[k + "_sd"] = m[k].mean(), m[k].std()
            if name == "B1":
                row[f"d_{k}"] = (r1[k] - r0[k]).mean()
                row[f"p_{k}"] = wilcoxon(r1[k], r0[k]).pvalue if (r1[k] != r0[k]).any() else 1.0
        if name == "B1":
            row["wins_auc"] = f"{int((r1.auc > r0.auc).sum())}/20"
        rows.append(row)
S = pd.DataFrame(rows); S.to_csv(out / "summary.csv", index=False)
pd.set_option("display.width", 250)
print(S.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
