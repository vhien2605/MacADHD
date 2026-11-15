"""
Hướng 2b: giữ nguyên kiến trúc cấp phiên, chỉ THÊM đặc trưng tản mạn giữa trial.

Hiện mỗi đặc trưng phiên là trung bình của 160 trial. Ở đây bổ sung, cho cùng
một đại lượng: độ lệch chuẩn, hệ số biến thiên, độ lệch phân bố và khoảng tứ
phân vị giữa các trial — tức là đo trẻ làm bài CÓ ĐỀU không, chứ không chỉ làm
TỐT đến đâu. Kofler 2013 (319 nghiên cứu) cho thấy đại lượng này tách nhóm
mạnh hơn hiệu suất trung bình.

Chi phí bằng 0 về kiến trúc: vẫn ba RF cấp phiên, vẫn cùng tầng gộp.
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import AGENTS, QC_COLS, RF_PARAMS

NAMES = ["Pupillometry", "Oculomotor", "Behavioral"]
PRIOR = {"Pupillometry": 0.85, "Oculomotor": 0.55, "Behavioral": 1.00}


def build_iiv(trials_csv: str) -> pd.DataFrame:
    t = pd.read_csv(trials_csv)
    base = [c for c in t.columns
            if c.split("_")[0] in ("pupil", "gaze", "behav") and c != "pupil_valid_trial"]
    rows = []
    # Gộp theo (subject, group), KHÔNG chỉ theo subject: 17 trẻ có cả phiên
    # off-med lẫn on-med. Gộp chung thì hàng off-med trong T1 bị trộn dữ liệu
    # của phiên on-med — đúng thứ mà T1 phải loại ra.
    for (sub, grp), g in t.groupby(["subject", "group"]):
        r = {"subject": sub, "group": grp}
        for c in base:
            v = g[c].to_numpy(float)
            v = v[np.isfinite(v)]
            if v.size < 20:
                r[f"{c}_sd"] = r[f"{c}_cv"] = r[f"{c}_skew"] = r[f"{c}_iqr"] = np.nan
                continue
            sd = float(v.std())
            m = float(v.mean())
            r[f"{c}_sd"] = sd
            r[f"{c}_cv"] = sd / abs(m) if abs(m) > 1e-9 else np.nan
            r[f"{c}_skew"] = float(skew(v))
            r[f"{c}_iqr"] = float(np.quantile(v, .75) - np.quantile(v, .25))
        rows.append(r)
    return pd.DataFrame(rows)


def cols_of(df, agent, use_iiv):
    pre = AGENTS[agent]
    cols = [c for c in df.columns if c.startswith(pre) and c not in QC_COLS
            and not c.startswith("n_trials")]
    if not use_iiv:
        cols = [c for c in cols if not c.endswith(("_sd", "_cv", "_skew", "_iqr"))]
    return cols


def make_rf():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", RandomForestClassifier(**RF_PARAMS))])


def run(df, y, groups, seed, use_iiv):
    P = np.zeros((len(y), 3))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, te in cv.split(df, y, groups):
        for j, a in enumerate(NAMES):
            c = cols_of(df, a, use_iiv)
            X = df[c].to_numpy(float)
            m = make_rf(); m.fit(X[tr], y[tr]); P[te, j] = m.predict_proba(X[te])[:, 1]
    prior = np.array([PRIOR[n] for n in NAMES])
    w = prior[None, :] * (0.5 + 0.5 * np.abs(P - .5) * 2)
    fused = (P * w).sum(1) / w.sum(1)
    pred = np.zeros(len(y), int)
    for tr, te in cv.split(df, y, groups):
        fpr, tpr, thr = roc_curve(y[tr], fused[tr])
        pred[te] = (fused[te] >= thr[int(np.argmax(tpr - fpr))]).astype(int)
    return (accuracy_score(y, pred), f1_score(y, pred), roc_auc_score(y, fused),
            {n: roc_auc_score(y, P[:, j]) for j, n in enumerate(NAMES)},
            max(accuracy_score(y, (fused >= t).astype(int)) for t in np.unique(fused)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--trials", default="data/processed/trials.csv")
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    iiv = build_iiv(args.trials)
    df = df.merge(iiv, on=["subject", "group"], how="left")
    y = df.label.astype(int).to_numpy(); groups = df.subject.to_numpy()

    n_new = sum(c.endswith(("_sd", "_cv", "_skew", "_iqr")) for c in df.columns)
    print(f"T1: {len(df)} phiên | thêm {n_new} đặc trưng tản mạn giữa trial\n")
    hdr = f"{'Cấu hình':<26}{'ACC':>15}{'F1':>15}{'AUC':>15}{'ACC trần':>10}   AUC agent (P/O/B)"
    print(hdr); print("-" * (len(hdr) + 6))

    store = {}
    for use, lab in [(False, "chỉ trung bình (hiện tại)"), (True, "+ tản mạn giữa trial")]:
        A, F, U, T, per = [], [], [], [], []
        for s in range(args.seeds):
            a, f, u, pa, t = run(df, y, groups, s, use)
            A.append(a); F.append(f); U.append(u); T.append(t); per.append(pa)
        store[lab] = np.array(U)
        pm = {n: np.mean([p[n] for p in per]) for n in NAMES}
        print(f"{lab:<26}{np.mean(A):>9.3f} ±{np.std(A):<5.3f}{np.mean(F):>9.3f} ±{np.std(F):<5.3f}"
              f"{np.mean(U):>9.3f} ±{np.std(U):<5.3f}{np.mean(T):>10.3f}   "
              f"{pm['Pupillometry']:.3f} / {pm['Oculomotor']:.3f} / {pm['Behavioral']:.3f}", flush=True)

    a, b = store["+ tản mạn giữa trial"], store["chỉ trung bình (hiện tại)"]
    print(f"\nΔAUC {(a-b).mean():+.4f}  thắng {(a>b).sum()}/{len(a)} seed  p={wilcoxon(a,b).pvalue:.3f}")


if __name__ == "__main__":
    main()
