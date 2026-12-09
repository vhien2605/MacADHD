"""Phân tích để tăng Acc/F1 của hệ mới (Pupil cũ + Gaze Lévy·LR + Behavioral cũ+WISC), tầng luật như hệ thật.

  A. Trẻ bị đoán sai lặp lại qua 20 seed (40-59): loại lỗi (bỏ sót ADHD / báo nhầm Ctrl), agent nào kéo sai
  B. Các luật gộp 3 agent — mọi tham số học CHỈ trên tập train của fold:
       mean (hệ thật) · median · max · trọng số theo AUC của agent trên train · stacking LR trên điểm OOF ·
       "2/3 agent đồng ý" (bỏ phiếu) · mean + ngưỡng Youden
"""
import os
os.environ["MASADHD_NORM"] = "percentile"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, warnings
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
warnings.filterwarnings("ignore")
from agents.specialist import QC_COLS
from scripts.exp_lit_methods import run_channel

df = pd.read_csv("data/processed/features_v2.csv"); df = df[df.label.notna()].reset_index(drop=True)
y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
cfg = lambda cols, clf="rf": dict(cols=cols, fixed=list(range(len(cols))), pools=[], clf=clf)
pre = lambda p: [c for c in df.columns if c.startswith(p) and c not in QC_COLS]
C = {"Pupil": cfg(pre("pupil_")), "Gaze": cfg(pre("gaze_levy_"), "lr"), "Behav": cfg(pre("behav_"))}
CH = list(C)


def youden(yt, s):
    fpr, tpr, thr = roc_curve(yt, s); return thr[np.argmax(tpr - fpr)]


def one(seed):
    res = {k: run_channel(df[c["cols"]].to_numpy(float), y, groups, seed, c) for k, c in C.items()}
    n = len(y); score = {r: np.zeros(n) for r in RULES}; lab = {r: np.zeros(n, int) for r in RULES}
    pct = {ch: np.zeros(n) for ch in CH}
    for k in range(5):
        fs = {ch: res[ch][k] for ch in CH}; te, tr = fs["Pupil"]["te"], fs["Pupil"]["tr"]
        P_te = np.column_stack([fs[ch]["pct_te"] for ch in CH]); P_tr = np.column_stack([fs[ch]["pct_tr"] for ch in CH])
        for j, ch in enumerate(CH):
            pct[ch][te] = P_te[:, j]
        ytr = y[tr]
        # trọng số = AUC − 0,5 của từng agent trên train (điểm in-sample đã chuẩn hoá — giống thông tin Board có)
        w = np.array([max(roc_auc_score(ytr, P_tr[:, j]) - 0.5, 1e-3) for j in range(3)]); w /= w.sum()
        stack = LogisticRegression(C=1.0).fit(P_tr, ytr)
        out = {
            "mean (hệ thật)": (P_te.mean(1), 0.5),
            "median": (np.median(P_te, 1), 0.5),
            "max": (P_te.max(1), None),
            "trọng số AUC train": (P_te @ w, 0.5),
            "stacking LR": (stack.predict_proba(P_te)[:, 1], 0.5),
            "bỏ phiếu ≥2/3 agent": ((P_te >= 0.5).mean(1), 0.5),
            "mean + Youden train": (P_te.mean(1), youden(ytr, P_tr.mean(1))),
        }
        out["max"] = (out["max"][0], youden(ytr, P_tr.max(1)))
        for r, (s, t) in out.items():
            score[r][te] = s; lab[r][te] = (s >= t).astype(int)
    rows = []
    for r in RULES:
        L = lab[r]
        rows.append(dict(seed=seed, rule=r, acc=(L == y).mean(), f1=f1_score(y, L), auc=roc_auc_score(y, score[r]),
                         sens=L[y == 1].mean(), spec=1 - L[y == 0].mean()))
    per_kid = pd.DataFrame({"seed": seed, "idx": np.arange(n), "y": y, "pred": lab["mean (hệ thật)"],
                            "fused": score["mean (hệ thật)"], **{f"pct_{c}": pct[c] for c in CH}})
    return rows, per_kid


RULES = ["mean (hệ thật)", "median", "max", "trọng số AUC train", "stacking LR", "bỏ phiếu ≥2/3 agent", "mean + Youden train"]
out = Parallel(n_jobs=8)(delayed(one)(s) for s in range(40, 60))
R = pd.DataFrame([r for rows, _ in out for r in rows]); K = pd.concat([k for _, k in out])
o = Path("outputs/exp_acc_analysis"); o.mkdir(parents=True, exist_ok=True)
R.to_csv(o / "rules_per_seed.csv", index=False); K.to_csv(o / "per_kid.csv", index=False)

print("=== B. Luật gộp (20 seed, so theo cặp với mean) ===")
ref = R[R.rule == "mean (hệ thật)"].set_index("seed").sort_index()
for r in RULES:
    m = R[R.rule == r].set_index("seed").sort_index()
    p = wilcoxon(m.acc, ref.acc).pvalue if (m.acc != ref.acc).any() else 1.0
    print(f"{r:22s} acc {m.acc.mean():.3f} f1 {m.f1.mean():.3f} auc {m.auc.mean():.3f} sens {m.sens.mean():.3f} spec {m.spec.mean():.3f}"
          f" | Δacc {(m.acc - ref.acc).mean():+.3f} p {p:.3f}")

print("\n=== A. Trẻ bị đoán sai lặp lại (luật mean, 20 seed) ===")
K["err"] = K.pred != K.y
e = K.groupby("idx").agg(y=("y", "first"), err_rate=("err", "mean"), fused=("fused", "mean"),
                         **{f"p_{c}": (f"pct_{c}", "mean") for c in CH})
e["subject"] = df.subject.values
print("phân bố tỉ lệ sai/trẻ:", np.histogram(e.err_rate, bins=[0, .01, .25, .5, .75, 1.01])[0].tolist(), "(0 | ≤25% | ≤50% | ≤75% | >75%)")
hard = e[e.err_rate >= 0.5].sort_values("err_rate", ascending=False)
print(f"{len(hard)} trẻ sai ≥ 50% số seed — chiếm {K[K.idx.isin(hard.index)].err.sum() / K.err.sum():.0%} tổng số lỗi")
print(hard.round(2).to_string())
q = df.set_index(df.index)[["pupil_valid_rate", "age"]]
print("\nchất lượng ghi (pupil_valid_rate) TB: trẻ khó", round(q.loc[hard.index, "pupil_valid_rate"].mean(), 3),
      "· còn lại", round(q.drop(hard.index)["pupil_valid_rate"].mean(), 3))
print("tuổi TB: trẻ khó ADHD", q.loc[hard[hard.y == 1].index, "age"].mean(), "· Ctrl", q.loc[hard[hard.y == 0].index, "age"].mean(),
      "| toàn bộ ADHD", q[y == 1].age.mean().round(2), "· Ctrl", q[y == 0].age.mean().round(2))
