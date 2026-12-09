"""
Thí nghiệm — áp phương pháp của ba bài báo vào Specialist Agent.

  Pupil agent  + Das & Khanna (2021): 22 đặc trưng tự định nghĩa + tsfresh (804 cột),
                 chọn 9 cột bằng ANOVA F-test TRONG từng fold (đúng như bài)
               + Vimalajeewa et al. (2022): độ dốc phổ wavelet distance-variance
                 trên cửa sổ 1024 mẫu, chọn 6 cửa sổ bằng tiêu chí Fisher TRONG fold
  Gaze agent   + Papanikolaou et al. (2024): số mũ Lévy α (PDF, PDF-x, PDF-y, DFA) và γ của MSD

Giữ nguyên mọi thứ khác của khung đo (`scripts/_bench.py`): StratifiedGroupKFold(5)
theo Subject, seed 40-59, RandomForest như Specialist hiện tại, nhóm tham chiếu
out-of-fold, chuẩn hoá median-MAD, sum rule, ngưỡng Youden trên train. Cấu hình
"hiện tại" vì vậy phải tái tạo đúng số của slide 19-20 (AUC 0,867).

Việc chọn đặc trưng nằm TRONG pipeline nên được làm lại ở cả fold ngoài lẫn 5
fold trong dựng nhóm tham chiếu — không cột nào được chọn bằng nhãn của tập test.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from scripts._bench import fuse, normalize

SEED = 42


def fisher_score(X, y):
    """Tiêu chí Fisher của Vimalajeewa et al. (5): (μ1 − μ0)² / (σ1² + σ0²)."""
    a, b = X[y == 1], X[y == 0]
    den = a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)
    return np.where(den > 0, (a.mean(0) - b.mean(0)) ** 2 / den, 0.0), None


def anova_score(X, y):
    f, _ = f_classif(X, y)
    return np.nan_to_num(f), None


SCORERS = {"anova": anova_score, "fisher": fisher_score}


class PoolSelect(BaseEstimator, TransformerMixin):
    """Giữ nguyên cột `fixed`; với mỗi pool chọn k cột điểm cao nhất (chỉ trên dữ liệu fit)."""

    def __init__(self, fixed=(), pools=()):
        self.fixed = fixed
        self.pools = pools

    def fit(self, X, y):
        keep = list(self.fixed)
        for idx, k, scorer in self.pools:
            idx = np.asarray(idx)
            s, _ = SCORERS[scorer](X[:, idx], np.asarray(y))
            keep += list(idx[np.argsort(-s, kind="stable")[:k]])
        self.keep_ = np.asarray(keep, dtype=int)
        return self

    def transform(self, X):
        return X[:, self.keep_]


def rf():
    return RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5, max_features="sqrt",
                                  class_weight="balanced", random_state=SEED, n_jobs=1)


def svm():
    return SVC(C=1.0, gamma="scale", kernel="rbf", probability=True, class_weight="balanced", random_state=SEED)


def logit():
    return LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced", random_state=SEED)


CLFS = {"rf": rf, "svm": svm, "lr": logit}


def build_configs(df: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Mỗi cấu hình kênh = (danh sách cột, cột cố định, pool chọn trong fold, bộ phân lớp)."""
    from agents.specialist import QC_COLS
    pupil0 = [c for c in base.columns if c.startswith("pupil_") and c not in QC_COLS]
    gaze0 = [c for c in base.columns if c.startswith("gaze_") and c not in QC_COLS]
    behav0 = [c for c in base.columns if c.startswith("behav_")]
    dk = [c for c in df.columns if c.startswith("pupil_dk_") and c != "pupil_dk_n_trials"
          and df[c].notna().mean() > 0.9 and df[c].nunique() > 1]
    # cửa sổ cuối block chỉ có ở phiên dài — giữ cửa sổ có ở >= 95% phiên
    wav = [c for c in df.columns if c.startswith("pupil_wav_w") and df[c].notna().mean() >= 0.95]
    levy = [c for c in df.columns if c.startswith("gaze_levy_")]

    def cfg(fixed, pools=(), clf="rf"):
        cols = list(dict.fromkeys(fixed + [c for p, _, _ in pools for c in p]))
        pos = {c: i for i, c in enumerate(cols)}
        return dict(cols=cols, fixed=[pos[c] for c in fixed],
                    pools=[([pos[c] for c in p], k, s) for p, k, s in pools], clf=clf)

    DK9, WAV6 = (dk, 9, "anova"), (wav, 6, "fisher")
    return {
        # Pupil agent: "+" = thêm vào 37 đặc trưng cũ, "=" = thay hẳn bằng phương pháp của bài
        "P0 Pupil hiện tại": cfg(pupil0),
        "P1 Pupil + Das&Khanna": cfg(pupil0, [DK9]),
        "P2 Pupil + Wavelet": cfg(pupil0, [WAV6]),
        "P3 Pupil + Das&Khanna + Wavelet": cfg(pupil0, [DK9, WAV6]),
        "P4 Pupil = Das&Khanna · SVM": cfg([], [DK9], "svm"),
        "P5 Pupil = Wavelet · SVM": cfg([], [WAV6], "svm"),
        # Gaze agent
        "G0 Gaze hiện tại": cfg(gaze0),
        "G1 Gaze + Lévy · RF": cfg(gaze0 + levy),
        "G2 Gaze + Lévy · LR": cfg(gaze0 + levy, clf="lr"),
        "G3 Gaze = Lévy · LR": cfg(levy, clf="lr"),
        "G4 Gaze = Lévy · RF": cfg(levy),
        "B0 Behavioral hiện tại": cfg(behav0),
    }, dict(n_dk=len(dk), n_wav=len(wav), n_levy=len(levy), n_pupil0=len(pupil0), n_gaze0=len(gaze0))


def pipeline(c) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("select", PoolSelect(c["fixed"], c["pools"])),
        ("clf", CLFS[c["clf"]]()),
    ])


def run_channel(X, y, groups, seed, c):
    """Một kênh, một seed, đủ 5 bucket — trả điểm thô/chuẩn hoá cho test và train."""
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    out = []
    for tr, te in cv.split(X, y, groups):
        y_tr = y[tr]
        inner = [a for a, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y_tr)]
        oof = np.full(len(tr), np.nan)
        for a in inner:
            m = pipeline(c).fit(X[tr][a], y_tr[a])
            held = np.setdiff1d(np.arange(len(tr)), a)
            oof[held] = m.predict_proba(X[tr][held])[:, 1]
        ref = np.sort(oof)
        m = pipeline(c).fit(X[tr], y_tr)
        raw_te = m.predict_proba(X[te])[:, 1]
        # ngưỡng của RIÊNG kênh: Youden trên điểm OOF của train (điểm in-sample của RF quá cực đoan)
        fpr, tpr, thr = roc_curve(y_tr, oof)
        out.append(dict(tr=tr, te=te, raw_te=raw_te, thr=float(thr[int(np.argmax(tpr - fpr))]),
                        pct_te=normalize(ref, raw_te),
                        pct_tr=normalize(ref, m.predict_proba(X[tr])[:, 1])))
    return out


def channel_metrics(y, folds):
    n = len(y)
    score, label = np.zeros(n), np.zeros(n, dtype=int)
    for f in folds:
        score[f["te"]] = f["raw_te"]
        label[f["te"]] = (f["raw_te"] >= f["thr"]).astype(int)
    return accuracy_score(y, label), f1_score(y, label), roc_auc_score(y, score)


def system_metrics(y, per_channel):
    """Sum rule trên 3 kênh, ngưỡng Youden trên train — đúng như `_bench.run_seed`."""
    n = len(y)
    fused_all, label = np.zeros(n), np.zeros(n, dtype=int)
    for k in range(len(per_channel[0])):
        fs = [ch[k] for ch in per_channel]
        f_te = np.round(fuse(np.column_stack([f["pct_te"] for f in fs])), 4)
        f_tr = np.round(fuse(np.column_stack([f["pct_tr"] for f in fs])), 4)
        fpr, tpr, thr = roc_curve(y[fs[0]["tr"]], f_tr)
        t = float(thr[int(np.argmax(tpr - fpr))])
        fused_all[fs[0]["te"]] = f_te
        label[fs[0]["te"]] = (f_te >= t).astype(int)
    return accuracy_score(y, label), f1_score(y, label), roc_auc_score(y, fused_all)


# MAS = lưới đầy đủ {mọi biến thể Pupil} x {mọi biến thể Gaze}, Behavioral giữ nguyên
PUPILS = ["P0 Pupil hiện tại", "P1 Pupil + Das&Khanna", "P2 Pupil + Wavelet",
          "P3 Pupil + Das&Khanna + Wavelet", "P4 Pupil = Das&Khanna · SVM", "P5 Pupil = Wavelet · SVM"]
GAZES = ["G0 Gaze hiện tại", "G1 Gaze + Lévy · RF", "G2 Gaze + Lévy · LR", "G3 Gaze = Lévy · LR", "G4 Gaze = Lévy · RF"]
SYSTEMS = {f"S {p.split()[0]}×{g.split()[0]}": (p, g) for p in PUPILS for g in GAZES}


def one_seed(df, y, groups, seed, configs):
    res = {name: run_channel(df[c["cols"]].to_numpy(float), y, groups, seed, c) for name, c in configs.items()}
    rows = []
    for name, folds in res.items():
        acc, f1, auc = channel_metrics(y, folds)
        rows.append(dict(seed=seed, config=name, level="channel", acc=acc, f1=f1, auc=auc))
    for name, (p, g) in SYSTEMS.items():
        acc, f1, auc = system_metrics(y, [res[p], res[g], res["B0 Behavioral hiện tại"]])
        rows.append(dict(seed=seed, config=name, level="system", acc=acc, f1=f1, auc=auc))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--lit", default="data/processed/features_lit.csv")
    ap.add_argument("--seed-start", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default="outputs/exp_lit")
    ap.add_argument("--only", nargs="*", help="chỉ chạy các cấu hình có mã này (vd P0 G2 R5 B0 G0)")
    args = ap.parse_args()

    base = pd.read_csv(args.features)
    lit = pd.read_csv(args.lit)
    df = base.merge(lit.drop(columns=[c for c in lit.columns if c in base.columns and c not in ("subject", "group")]),
                    on=["subject", "group"], how="left")
    df = df[df.label.notna()].reset_index(drop=True)
    y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
    configs, info = build_configs(df, base)
    if args.only:
        configs = {k: v for k, v in configs.items() if k.split()[0] in args.only}
        for k in [k for k, (p, g) in SYSTEMS.items() if p not in configs or g not in configs]:
            SYSTEMS.pop(k)
    print(f"n={len(y)} ({(y == 0).sum()} Ctrl / {(y == 1).sum()} ADHD) | {info}")

    seeds = range(args.seed_start, args.seed_start + args.seeds)
    rows = [r for rs in Parallel(n_jobs=args.jobs)(delayed(one_seed)(df, y, groups, s, configs) for s in seeds)
            for r in rs]
    det = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    det.to_csv(out / "per_seed.csv", index=False)

    def ref_of(name):
        if name.startswith("P"):
            return "P0 Pupil hiện tại"
        if name.startswith("G"):
            return "G0 Gaze hiện tại"
        if name.startswith("S"):
            return "S P0×G0"
        return None

    summ = []
    for name in list(configs) + list(SYSTEMS):
        m = det[det.config == name].set_index("seed").sort_index()
        row = dict(config=name, level=m.level.iloc[0])
        for k in ("acc", "f1", "auc"):
            row[k], row[k + "_sd"] = m[k].mean(), m[k].std()
        ref = ref_of(name)
        if ref and ref != name:
            r = det[det.config == ref].set_index("seed").sort_index()
            for k in ("acc", "f1", "auc"):
                d = m[k] - r[k]
                row[f"d_{k}"] = d.mean()
                row[f"p_{k}"] = wilcoxon(m[k], r[k]).pvalue if (d != 0).any() else 1.0
            row["wins_auc"] = f"{int((m.auc > r.auc).sum())}/{len(m)}"
        summ.append(row)
    s = pd.DataFrame(summ)
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
