"""
Quét đồng thời ba thay đổi, vì chúng tương tác với nhau:
  đặc trưng : chỉ trung bình  |  + tản mạn giữa trial (IIV)
  dữ liệu   : chỉ off-med     |  + phiên on-med của trẻ trong fold train
  tầng gộp  : w_current | mean | w_prior | logit_mean | rank_mean | max_conf2

Xác suất out-of-fold của ba agent được tính MỘT LẦN cho mỗi (đặc trưng, dữ liệu,
seed) rồi tái dùng cho mọi tầng gộp — tầng gộp không đụng tới việc huấn luyện.
"""

from __future__ import annotations

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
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
from scripts.exp_iiv_features import build_iiv

NAMES = ["Pupillometry", "Oculomotor", "Behavioral"]
PRIOR = np.array([0.85, 0.55, 1.00])
SEEDS = 10
EPS = 1e-6


def cols_of(df, agent, use_iiv):
    pre = AGENTS[agent]
    c = [x for x in df.columns if x.startswith(pre) and x not in QC_COLS
         and not x.startswith("n_trials")]
    return c if use_iiv else [x for x in c if not x.endswith(("_sd", "_cv", "_skew", "_iqr"))]


def make_rf():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", RandomForestClassifier(**RF_PARAMS))])


def oof_probs(df, df_on, y, g, seed, use_iiv, w_on):
    P = np.zeros((len(y), 3))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    folds = list(cv.split(df, y, g))
    for tr, te in folds:
        extra = df_on[df_on.subject.isin(set(g[tr]))] if w_on > 0 else df_on.iloc[:0]
        for j, a in enumerate(NAMES):
            c = cols_of(df, a, use_iiv)
            X = df[c].to_numpy(float)
            Xt, yt, sw = X[tr], y[tr], np.ones(len(tr))
            if len(extra):
                Xt = np.vstack([Xt, extra[c].to_numpy(float)])
                yt = np.r_[yt, np.ones(len(extra), int)]
                sw = np.r_[sw, np.full(len(extra), w_on)]
            m = make_rf(); m.fit(Xt, yt, clf__sample_weight=sw)
            P[te, j] = m.predict_proba(X[te])[:, 1]
    return P, folds


def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))
def sig(z): return 1 / (1 + np.exp(-z))


def fuse(kind, P):
    conf = np.abs(P - .5) * 2
    if kind == "w_current":  w = PRIOR[None, :] * (0.5 + 0.5 * conf); return (P*w).sum(1)/w.sum(1)
    if kind == "mean":       return P.mean(1)
    if kind == "w_prior":    w = np.broadcast_to(PRIOR, P.shape); return (P*w).sum(1)/w.sum(1)
    if kind == "logit_mean": return sig(logit(P).mean(1))
    if kind == "rank_mean":
        R = np.apply_along_axis(lambda c: pd.Series(c).rank(pct=True).to_numpy(), 0, P)
        return R.mean(1)
    if kind == "max_conf2":
        out = np.zeros(len(P))
        for i in range(len(P)):
            k = np.argsort(-conf[i])[:2]; out[i] = P[i, k].mean()
        return out
    raise ValueError(kind)


FUSERS = ["w_current", "mean", "w_prior", "logit_mean", "rank_mean", "max_conf2"]


def metrics(fused, y, folds):
    pred = np.zeros(len(y), int)
    for tr, te in folds:
        fpr, tpr, thr = roc_curve(y[tr], fused[tr])
        pred[te] = (fused[te] >= thr[int(np.argmax(tpr - fpr))]).astype(int)
    return (accuracy_score(y, pred), f1_score(y, pred), roc_auc_score(y, fused),
            max(accuracy_score(y, (fused >= t).astype(int)) for t in np.unique(fused)))


def main():
    df_all = pd.read_csv("data/processed/features.csv")
    iiv = build_iiv("data/processed/trials.csv")
    df_all = df_all.merge(iiv, on=["subject", "group"], how="left")
    df = df_all[df_all.label.notna()].reset_index(drop=True)
    df_on = df_all[df_all.group == "on-ADHD"].reset_index(drop=True)
    y = df.label.astype(int).to_numpy(); g = df.subject.to_numpy()

    cache, per_agent = {}, {}
    for use_iiv in (False, True):
        for w_on in (0.0, 0.5):
            key = (use_iiv, w_on)
            Ps, Fs = [], []
            for s in range(SEEDS):
                P, folds = oof_probs(df, df_on, y, g, s, use_iiv, w_on)
                Ps.append(P); Fs.append(folds)
            cache[key] = (Ps, Fs)
            per_agent[key] = [np.mean([roc_auc_score(y, P[:, j]) for P in Ps]) for j in range(3)]
            print(f"  ..xong đặc-trưng={'IIV' if use_iiv else 'gốc':4s} on-med={w_on}", flush=True)

    print(f"\n{'đặc trưng':<12}{'on-med':>7}{'tầng gộp':>12}{'ACC':>16}{'F1':>16}{'AUC':>16}{'trần':>8}")
    print("-" * 88)
    best, rows = None, {}
    for (use_iiv, w_on), (Ps, Fs) in cache.items():
        for kind in FUSERS:
            M = np.array([metrics(fuse(kind, P), y, F) for P, F in zip(Ps, Fs)])
            rows[(use_iiv, w_on, kind)] = M
            lab = "IIV" if use_iiv else "gốc"
            star = ""
            if best is None or M[:, 2].mean() > best[0]:
                best = (M[:, 2].mean(), use_iiv, w_on, kind); star = ""
            print(f"{lab:<12}{w_on:>7}{kind:>12}"
                  f"{M[:,0].mean():>10.3f} ±{M[:,0].std():<4.3f}"
                  f"{M[:,1].mean():>10.3f} ±{M[:,1].std():<4.3f}"
                  f"{M[:,2].mean():>10.3f} ±{M[:,2].std():<4.3f}{M[:,3].mean():>8.3f}{star}")

    print("\nAUC từng agent (P / O / B):")
    for k, v in per_agent.items():
        print(f"  đặc-trưng={'IIV' if k[0] else 'gốc':4s} on-med={k[1]}: "
              f"{v[0]:.3f} / {v[1]:.3f} / {v[2]:.3f}")

    base = rows[(False, 0.0, "w_current")]
    print(f"\nMốc hiện tại: ACC {base[:,0].mean():.3f}  AUC {base[:,2].mean():.3f}")
    rank = sorted(rows.items(), key=lambda kv: -kv[1][:, 2].mean())[:5]
    print("\n5 cấu hình AUC cao nhất, so cặp với mốc hiện tại:")
    for (u, w, k), M in rank:
        d = M[:, 2] - base[:, 2]
        p = wilcoxon(M[:, 2], base[:, 2]).pvalue if d.std() > 0 else 1.0
        print(f"  {'IIV' if u else 'gốc':4s} on-med={w} {k:<11} AUC {M[:,2].mean():.3f} "
              f"ΔAUC {d.mean():+.4f} thắng {(d>0).sum()}/{SEEDS} p={p:.3f}  ACC {M[:,0].mean():.3f}")
    rankA = sorted(rows.items(), key=lambda kv: -kv[1][:, 0].mean())[:5]
    print("\n5 cấu hình ACC cao nhất:")
    for (u, w, k), M in rankA:
        d = M[:, 0] - base[:, 0]
        p = wilcoxon(M[:, 0], base[:, 0]).pvalue if d.std() > 0 else 1.0
        print(f"  {'IIV' if u else 'gốc':4s} on-med={w} {k:<11} ACC {M[:,0].mean():.3f} "
              f"ΔACC {d.mean():+.4f} thắng {(d>0).sum()}/{SEEDS} p={p:.3f}  AUC {M[:,2].mean():.3f}")


if __name__ == "__main__":
    main()
