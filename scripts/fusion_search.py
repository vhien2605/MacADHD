"""
Thử các cách gộp ba Specialist Agent thành một điểm nguy cơ.

Giữ nguyên ba specialist (RandomForest + đặc trưng như hiện tại), chỉ thay
tầng hợp nhất. Mục tiêu: xem tầng gộp còn dư địa bao nhiêu trước khi đụng
tới specialist.

Đo bằng AUC vì nó không phụ thuộc ngưỡng — ngưỡng là vấn đề riêng, đã biết
là chỉ còn ~0,04 dư địa kể cả chọn tối ưu trên chính tập test.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import AGENTS, QC_COLS, RF_PARAMS

PRIOR = {"Pupillometry": 0.85, "Oculomotor": 0.55, "Behavioral": 1.00}
NAMES = ["Pupillometry", "Oculomotor", "Behavioral"]
EPS = 1e-6


def make_rf() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(**RF_PARAMS)),
    ])


def agent_columns(df: pd.DataFrame, agent: str) -> list[str]:
    prefix = AGENTS[agent]
    return [c for c in df.columns if c.startswith(prefix) and c not in QC_COLS]


def out_of_fold_probs(df, y, groups, seed, n_folds=5):
    """Xác suất out-of-fold của từng agent + chất lượng dữ liệu mỗi kênh."""
    P = np.zeros((len(y), 3))
    Q = np.zeros((len(y), 3))
    cv = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    for tr, te in cv.split(df.index.to_numpy(), y, groups):
        for j, agent in enumerate(NAMES):
            cols = agent_columns(df, agent)
            X = df[cols].to_numpy(dtype=float)
            m = make_rf(); m.fit(X[tr], y[tr])
            P[te, j] = m.predict_proba(X[te])[:, 1]
            avail = np.isfinite(X[te]).mean(axis=1)
            Q[te, j] = np.clip(avail * df["pupil_valid_rate"].to_numpy()[te], 0.1, 1.0)
    return P, Q


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def weights_current(P, Q):
    prior = np.array([PRIOR[n] for n in NAMES])
    conf = np.abs(P - 0.5) * 2
    return prior[None, :] * (0.5 + 0.5 * conf) * Q


# ---------------------------------------------------------------- các cách gộp
def fuse(kind, P, Q):
    prior = np.array([PRIOR[n] for n in NAMES])
    conf = np.abs(P - 0.5) * 2

    if kind == "mean":            return P.mean(1)
    if kind == "median":          return np.median(P, axis=1)
    if kind == "max":             return P.max(1)
    if kind == "logit_mean":      return sigmoid(logit(P).mean(1))
    if kind == "geo_mean":        return np.exp(np.log(np.clip(P, EPS, 1)).mean(1))
    if kind == "rank_mean":
        R = np.apply_along_axis(lambda c: pd.Series(c).rank(pct=True).to_numpy(), 0, P)
        return R.mean(1)
    if kind == "w_prior":
        w = np.broadcast_to(prior, P.shape)
        return (P * w).sum(1) / w.sum(1)
    if kind == "w_conf":
        w = 0.5 + 0.5 * conf
        return (P * w).sum(1) / w.sum(1)
    if kind == "w_current":
        w = weights_current(P, Q)
        return (P * w).sum(1) / w.sum(1)
    if kind == "w_current_logit":
        w = weights_current(P, Q)
        return sigmoid((logit(P) * w).sum(1) / w.sum(1))
    if kind == "w_prior_logit":
        w = np.broadcast_to(prior, P.shape).astype(float)
        return sigmoid((logit(P) * w).sum(1) / w.sum(1))
    if kind == "conf_sharp":      # nhấn mạnh agent chắc chắn hơn nữa
        w = weights_current(P, Q) * (0.25 + conf)
        return (P * w).sum(1) / w.sum(1)
    if kind == "drop_least_conf":  # bỏ agent mù mờ nhất, lấy trung bình hai cái còn lại
        out = np.zeros(len(P))
        for i in range(len(P)):
            keep = np.argsort(-conf[i])[:2]
            out[i] = P[i, keep].mean()
        return out
    raise ValueError(kind)


STATIC = ["mean", "median", "max", "logit_mean", "geo_mean", "rank_mean",
          "w_prior", "w_conf", "w_current", "w_current_logit", "w_prior_logit",
          "conf_sharp", "drop_least_conf"]


def learned(kind, P, Q, y, groups, seed, n_folds=5):
    """Gộp bằng model học — meta-feature lấy out-of-fold bên trong tập train."""
    out = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    for tr, te in cv.split(P, y, groups):
        def feats(idx):
            base = logit(P[idx]) if "logit" in kind else P[idx]
            if kind.endswith("plus"):
                spread = (P[idx].max(1) - P[idx].min(1))[:, None]
                return np.c_[base, spread, P[idx].mean(1)]
            return base
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(feats(tr), y[tr])
        out[te] = clf.predict_proba(feats(te))[:, 1]
    return out


LEARNED = ["lr_prob", "lr_logit", "lr_prob_plus"]


def oracle_linear(P, y):
    """Trần cho MỌI cách gộp tuyến tính: hệ số khớp trên chính tập test.

    Không đạt được trong thực tế — chỉ để biết tầng gộp còn bao nhiêu dư địa.
    """
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(logit(P), y)
    return clf.predict_proba(logit(P))[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    y = df.label.astype(int).to_numpy()
    groups = df.subject.to_numpy()

    cache = []
    for seed in range(args.seeds):
        cache.append(out_of_fold_probs(df, y, groups, seed))
        print(f"  ..out-of-fold seed {seed}", flush=True)

    print(f"\nT1: n={len(y)} | {args.seeds} seed | chỉ thay tầng gộp, specialist giữ nguyên\n")
    print(f"{'Cách gộp':<24}{'AUC':>16}{'ACC @0,5':>11}")
    print("-" * 51)

    results = {}
    for kind in STATIC + LEARNED + ["oracle_linear"]:
        aucs, accs = [], []
        for seed, (P, Q) in enumerate(cache):
            if kind in LEARNED:
                f = learned(kind, P, Q, y, groups, seed)
            elif kind == "oracle_linear":
                f = oracle_linear(P, y)
            else:
                f = fuse(kind, P, Q)
            aucs.append(roc_auc_score(y, f))
            accs.append(accuracy_score(y, (f >= 0.5).astype(int)))
        results[kind] = (np.mean(aucs), np.std(aucs), np.mean(accs))
        mark = "  ← đang dùng" if kind == "w_current" else ("  ← TRẦN (gian lận)" if kind == "oracle_linear" else "")
        print(f"{kind:<24}{np.mean(aucs):>9.3f} ±{np.std(aucs):<5.3f}{np.mean(accs):>11.3f}{mark}")

    base = results["w_current"][0]
    best = max((v[0], k) for k, v in results.items() if k != "oracle_linear")
    print(f"\nĐang dùng : {base:.3f}")
    print(f"Tốt nhất  : {best[0]:.3f}  ({best[1]})   chênh {best[0]-base:+.3f}")
    print(f"Trần gộp  : {results['oracle_linear'][0]:.3f}  ← không đạt được, chỉ để biết dư địa")


if __name__ == "__main__":
    main()
