"""Pipeline 2 (HBN, nhóm máy A — 176 trẻ): chạy lại các method đã công bố trên CÙNG trẻ, CÙNG nhãn, CÙNG fold với MAS.

Thuật toán chép từ paper_reimpl/ (đã tái hiện trên Rojas-Líbano), chỉ đổi phần đọc dữ liệu sang SMI 60 Hz / bài vis_learn.
Mọi quy tắc chuyển đổi đặt TRƯỚC khi xem kết quả:
  trial          = một block vis_learn, 14 s từ lúc block bắt đầu (mã 31–35), 840 mẫu ở 60 Hz (như Choi HBN).
  Das & Khanna   22 đặc trưng Table 1 + tsfresh (Comprehensive) theo trial, trung bình theo trẻ. Các mốc quanh probe của
  2021           Sternberg (probe 5000/8000 ms) đổi THEO TỈ LỆ độ dài trial (×1,75: probe 8750 ms, cửa sổ 5000–7000 -> 8750–12250 …).
                 Mất mẫu: spline bậc 3, bỏ trial mất > 80 %. Model: 6 bộ phân loại, ANOVA top-9 + GridSearch trong fold.
  Vimalajeewa    tín hiệu = đồng tử 5 block nối lại, nén bỏ mẫu mất (bỏ nếu mất > 80 %), cửa sổ 1024 mẫu, DWT db3 4 mức
  2022           (cấu hình chính) -> độ dốc phổ distance-variance. Fisher top-6 CHỈ trên train (bản không rò rỉ), SVM/LR/KNN.
  Papanikolaou   vận tốc ánh nhìn |Δr|/Δt (px/ms) trong 5 cửa sổ 14 s, nén bỏ mẫu mất; α PDF (code tác giả), MFDFA h.
  2024           Model của bài: LR (lưới C × solver, chọn bằng SKF5 trong fold) trên benchmark + α. Benchmark = tuổi +
                 điểm làm bài (behav_accuracy, tương ứng Performance_1); HBN không có WISC nên bỏ FD.
  Choi 2023      điểm mạng Choi đã train theo đúng tập train của từng bucket (outputs/choi_jobs_hbn, external_hbn/choi_jobs_hbn.py).
Fold: StratifiedGroupKFold(10, shuffle, random_state = seed), seed 0..9, trên đúng thứ tự file đặc trưng — y hệt
scripts/evaluate_system.py. AUC theo seed (gộp out-of-fold) và theo fold.

    .venv/bin/python external_hbn/baselines_hbn.py features      -> data/external/hbn/baselines/*.csv
    .venv/bin/python external_hbn/baselines_hbn.py eval [--mas outputs/external_hbn/<run>/per_subject_rule.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from joblib import Parallel, delayed
from scipy.interpolate import CubicSpline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402  (read_smi / read_events của pipeline 2)

FEAT = ROOT / "data/external/hbn/features_hbn_vis_learn_rednmm.csv"
BDIR = ROOT / "data/external/hbn/baselines"
OUT = ROOT / "outputs/external_hbn"
FS = 60.0
TRIAL_S = 14.0
L = int(TRIAL_S * FS)
SCALE = TRIAL_S * 1000 / 8000           # trial Sternberg 8000 ms -> block 14 000 ms
SEEDS = range(10)
K_OUT = 10


# ============================================================== đọc trial
def load(sub: str):
    d = F.RAW / sub
    s = F.read_smi(d / f"{sub}_vis_learn_Samples.txt")
    ev = F.read_events(d / f"{sub}_vis_learn_Events.txt")
    onsets = [tt for tt, c in ev if c in {"31", "32", "33", "34", "35"}]
    idx = [int(np.searchsorted(s["t"], tt)) for tt in onsets]
    return s, idx


def window(a: np.ndarray, i0: int) -> np.ndarray:
    seg = a[i0:i0 + L]
    return np.r_[seg, np.full(L - seg.size, np.nan)] if seg.size < L else seg


# ============================================================== Das & Khanna 2021 (paper_reimpl/01_das_khanna_2021)
DK_MAX_MISSING = 0.8


def dk_series(p: np.ndarray) -> np.ndarray | None:
    ok = np.isfinite(p) & (p > 0)
    if 1 - ok.mean() > DK_MAX_MISSING or ok.sum() < 4:
        return None
    i = np.arange(p.size)
    out = CubicSpline(i[ok], p[ok])(i)
    first, last = np.where(ok)[0][[0, -1]]
    out[:first], out[last + 1:] = p[first], p[last]
    return out


def _velocity(p, t):
    v = np.empty_like(p)
    v[1:] = (p[1:] - p[0]) / (t[1:] - t[0])
    v[0] = v[1]
    return v


def _accel(v, t):
    a = np.empty_like(v)
    a[1:] = (v[1:] - v[0]) / (t[1:] - t[0])
    a[0] = a[1]
    return a


def dk_custom(x: np.ndarray) -> dict:
    """22 đặc trưng Table 1; mốc ms của bài × SCALE, mẫu cách nhau 1000/60 ms."""
    dt = 1000 / FS
    t = np.arange(x.size) * dt + dt / 2

    def ix(ms):
        return int(round(ms * SCALE / dt))

    def win(a, b):
        return x[ix(a):ix(b)]

    ps = ix(5000)
    before, after = x[:ps], x[ps:]
    v_b, v_a = _velocity(before, t[:ps]), _velocity(after, t[ps:])
    av_b, av_a = np.cumsum(v_b), np.cumsum(v_a)
    n2000 = ix(2000)
    acc = _accel(v_a[:n2000], t[ps:ps + n2000])
    sd = x.std()
    z = (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)
    f = {"c01_max_5000_7000": win(5000, 7000).max(), "c02_max_1_5000": win(0, 5000).max(),
         "c03_min_6500_8000": win(6500, 8000).min(), "c04_mean_5500_7000": win(5500, 7000).mean(),
         "c05_std": sd, "c06_kurtosis": np.mean(z ** 4) - 3.0, "c07_skew": np.mean(z ** 3),
         "c08_median": np.median(x), "c09_mean": x.mean(), "c10_mean_v_before": v_b.mean(),
         "c11_mean_v_after": v_a.mean(), "c12_max_v_before": v_b.max(), "c13_max_v_after": v_a.max(),
         "c14_max_av_before": av_b.max(), "c15_max_av_after": av_a.max()}
    f["c16_max_av_after_minus_max_av_before"] = f["c15_max_av_after"] - f["c14_max_av_before"]
    f["c17_max_v_after_minus_max_av_before"] = f["c13_max_v_after"] - f["c14_max_av_before"]
    f["c18_mean_v_after_minus_max_av_before"] = f["c11_mean_v_after"] - f["c14_max_av_before"]
    f["c19_max_v_after_minus_max_v_before"] = f["c13_max_v_after"] - f["c12_max_v_before"]
    f["c20_max_acc_5000_7000"], f["c21_min_acc_5000_7000"], f["c22_mean_acc_5000_7000"] = acc.max(), acc.min(), acc.mean()
    return {k: float(v) for k, v in f.items()}


def dk_trials(sub: str):
    s, idx = load(sub)
    return [x for x in (dk_series(window(s["p"], i)) for i in idx) if x is not None]


# ============================================================== Vimalajeewa 2022 (paper_reimpl/02_vimalajeewa_2022)
WINDOW, VJ_MAX_MISSING, VJ_WAV, VJ_LEV = 1024, 0.8, "db3", 4


def distance_variance(d: np.ndarray) -> float:
    x = np.asarray(d, dtype=np.float64)
    n = x.size
    if n < 2:
        return np.nan
    xs = np.sort(x)
    csum = np.cumsum(xs)
    total = csum[-1]
    i = np.arange(n)
    row = xs * i - np.r_[0.0, csum[:-1]] + (total - csum) - xs * (n - 1 - i)
    s1 = (2 * n * np.sum(x ** 2) - 2 * total ** 2) / n ** 2
    s2 = row.sum() ** 2 / n ** 4
    s3 = np.sum(row ** 2) / n ** 3
    return float(s1 + s2 - 2 * s3)


def spectral_slope(w: np.ndarray) -> float:
    coeffs = pywt.wavedec(w, VJ_WAV, mode="periodization", level=VJ_LEV)
    J = int(np.log2(w.size))
    js = np.arange(J - VJ_LEV, J)
    s = np.array([distance_variance(c) for c in coeffs[1:]])
    ok = np.isfinite(s) & (s > 0)
    return float(np.polyfit(js[ok], np.log2(s[ok]), 1)[0]) if ok.sum() >= 3 else np.nan


def vj_row(sub: str) -> dict:
    s, idx = load(sub)
    sig = np.concatenate([window(s["p"], i) for i in idx]) if idx else np.empty(0)
    ok = np.isfinite(sig) & (sig > 0)
    if sig.size == 0 or ok.mean() < 1 - VJ_MAX_MISSING:
        return {}
    sig = sig[ok]
    slopes = [spectral_slope(sig[w * WINDOW:(w + 1) * WINDOW]) for w in range(sig.size // WINDOW)]
    row = {f"wav_w{w:03d}": v for w, v in enumerate(slopes)}
    with np.errstate(all="ignore"):
        m = float(np.nanmean(slopes)) if slopes else np.nan
    row.update({"wav_slope_mean": m, "wav_hurst": -(m + 1) / 2})
    return row


# ============================================================== Papanikolaou 2024 (paper_reimpl/03_papanikolaou_2024)
LEVY_K, LEVY_BINS = 5.9, 40
MFDFA_LAGS = np.logspace(0.7, 2, 30).astype(int)


def pk_velocity(sub: str) -> np.ndarray:
    s, idx = load(sub)
    x, y, t = (np.concatenate([window(s[k] if k != "t" else s["t"] * 1000, i) for i in idx]) for k in ("x", "y", "t"))
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(t)
    x, y, t = x[keep], y[keep], t[keep]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.hypot(np.diff(x), np.diff(y)) / np.diff(t)
    return v[np.isfinite(v)]


def levy_pdf(v: np.ndarray) -> float:
    v = v[v > 0]
    if v.size < 100:
        return np.nan
    _, bins = np.histogram(v, bins=LEVY_BINS)
    logbins = np.logspace(np.log10(bins[0]), np.log10(bins[-1]), len(bins))
    hist, logbins = np.histogram(v, bins=logbins)
    centers = (logbins[1:] + logbins[:-1]) / 2
    lmode = int(np.argmax(hist))
    after = np.where(centers > LEVY_K * lmode)[0]
    end = after[0] if after.size else -1
    xs, ys = np.log(centers[lmode:end]), np.log(hist[lmode:end] + 1)
    return float(abs(np.polyfit(xs, ys, 1)[0])) if xs.size >= 2 else np.nan


def mfdfa_h(v: np.ndarray) -> float:
    if v.size < 10 * MFDFA_LAGS.max():
        return np.nan
    x = np.asarray(v, dtype=np.float64)
    Y = np.cumsum(x - x.mean())
    Fq = np.empty(MFDFA_LAGS.size)
    for i, s in enumerate(MFDFA_LAGS):
        n = Y.size // s
        segs = np.vstack([Y[: n * s].reshape(n, s), Y[::-1][: n * s].reshape(n, s)])
        V = np.vander(np.arange(s, dtype=np.float64), 3)
        coef, *_ = np.linalg.lstsq(V, segs.T, rcond=None)
        f2 = np.mean((segs.T - V @ coef) ** 2, axis=0)
        Fq[i] = np.sqrt(np.mean(f2))
    return float(np.polyfit(np.log(MFDFA_LAGS), np.log(Fq), 1)[0])


def pk_row(sub: str) -> dict:
    v = pk_velocity(sub)
    h = mfdfa_h(v)
    return {"levy_exp_pdf": levy_pdf(v), "mfdfa_h": h, "alpha_mfdfa_code": 2 * h - 1 if np.isfinite(h) else np.nan}


# ============================================================== features
def cmd_features(jobs: int) -> None:
    from tsfresh import extract_features
    from tsfresh.feature_extraction import ComprehensiveFCParameters
    df = pd.read_csv(FEAT)
    BDIR.mkdir(parents=True, exist_ok=True)
    subs = df.patient_id.tolist()

    tr = Parallel(n_jobs=jobs)(delayed(dk_trials)(s) for s in subs)
    rows, long = [], []
    for sid, series in zip(df.subject, tr):
        c = pd.DataFrame([dk_custom(x) for x in series]).mean().to_dict() if series else {}
        rows.append({"subject": sid, "n_trials": len(series), **c})
        long += [pd.DataFrame({"id": f"{sid}_{k}", "time": np.arange(x.size), "value": x}) for k, x in enumerate(series)]
    ts = extract_features(pd.concat(long), column_id="id", column_sort="time",
                          default_fc_parameters=ComprehensiveFCParameters(), n_jobs=jobs, disable_progressbar=True)
    ts = ts.replace([np.inf, -np.inf], np.nan)
    ts.columns = [f"ts_{c.replace('value__', '')}" for c in ts.columns]
    ts["subject"] = [int(i.split("_")[0]) for i in ts.index]
    dk = pd.DataFrame(rows).merge(ts.groupby("subject").mean().reset_index(), on="subject", how="left")
    dk.to_csv(BDIR / "das_khanna.csv", index=False)
    print("Das & Khanna:", dk.shape, flush=True)

    vj = pd.DataFrame([{"subject": sid, **r} for sid, r in
                       zip(df.subject, Parallel(n_jobs=jobs)(delayed(vj_row)(s) for s in subs))])
    vj.to_csv(BDIR / "vimalajeewa.csv", index=False)
    print("Vimalajeewa:", vj.shape, flush=True)

    pk = pd.DataFrame([{"subject": sid, **r} for sid, r in
                       zip(df.subject, Parallel(n_jobs=jobs)(delayed(pk_row)(s) for s in subs))])
    pk.to_csv(BDIR / "papanikolaou.csv", index=False)
    print("Papanikolaou:", pk.shape, pk.describe().loc[["count", "mean"]].round(3).to_string(), flush=True)


# ============================================================== đánh giá trên cùng fold
DK_MODELS = {
    "LR": (LogisticRegression(max_iter=5000, solver="liblinear"), {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__penalty": ["l1", "l2"]}),
    "SVM": (SVC(probability=True), {"clf__kernel": ["linear", "rbf"], "clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]}),
    "DT": (DecisionTreeClassifier(random_state=0), {"clf__max_depth": [2, 3, 5, None], "clf__min_samples_leaf": [1, 3, 5],
                                                    "clf__criterion": ["gini", "entropy"]}),
    "NB": (GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]}),
    "KNN": (KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 7, 9], "clf__weights": ["uniform", "distance"]}),
    "RF": (RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1),
           {"clf__max_depth": [3, 5, None], "clf__min_samples_leaf": [1, 3], "clf__max_features": ["sqrt", 0.5]}),
}


def dk_factory(name, seed):
    clf, grid = DK_MODELS[name]
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("var", VarianceThreshold(0.0)),
                     ("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=9)), ("clf", clone(clf))])
    return GridSearchCV(pipe, grid, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="roc_auc", error_score=0.0)


class FisherTop:
    """Fisher top-k (công thức (5) của Vimalajeewa) chọn CHỈ trên train, rồi model."""

    def __init__(self, model, k=6):
        self.model, self.k = model, k

    def fit(self, X, y):
        a, b = X[y == 1], X[y == 0]
        with np.errstate(all="ignore"):
            f = (np.nanmean(a, 0) - np.nanmean(b, 0)) ** 2 / (np.nanvar(a, 0) + np.nanvar(b, 0))
        f = np.where(np.isfinite(f), f, -np.inf)
        self.sel = np.argsort(-f)[: self.k]
        self.pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clone(self.model)).fit(X[:, self.sel], y)
        return self

    def predict_proba(self, X):
        Xs = X[:, self.sel]
        if hasattr(self.pipe, "predict_proba"):
            return self.pipe.predict_proba(Xs)
        d = self.pipe.decision_function(Xs)
        p = 1 / (1 + np.exp(-d))
        return np.c_[1 - p, p]


VJ_MODELS = {"SVM": SVC(kernel="linear", C=1.0, probability=True), "LR": LogisticRegression(C=1.0, max_iter=20000),
             "KNN": KNeighborsClassifier(n_neighbors=5)}


def pk_factory(seed):
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
    grid = {"logisticregression__C": [0.01, 0.1, 1, 10, 100],
            "logisticregression__solver": ["newton-cg", "lbfgs", "liblinear"]}
    return GridSearchCV(pipe, grid, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="accuracy")


def folds(df):
    y, g = df.label.to_numpy(int), df.subject.to_numpy()
    for seed in SEEDS:
        for k, (tr, te) in enumerate(StratifiedGroupKFold(K_OUT, shuffle=True, random_state=seed)
                                     .split(df.index.to_numpy(), y, g), start=1):
            yield seed, k, tr, te


def run_model(df, X, factory) -> pd.DataFrame:
    y = df.label.to_numpy(int)
    rows = []
    for seed, k, tr, te in folds(df):
        m = factory(seed).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        rows += [{"seed": seed, "bucket": k, "subject": int(s), "label": int(l), "score": float(q)}
                 for s, l, q in zip(df.subject.iloc[te], y[te], p)]
    return pd.DataFrame(rows)


def summarize(oof: pd.DataFrame, thr: float = 0.5) -> dict:
    per_seed = [(roc_auc_score(g.label, g.score), accuracy_score(g.label, g.score >= thr)) for _, g in oof.groupby("seed")]
    per_fold = [roc_auc_score(g.label, g.score) for _, g in oof.groupby(["seed", "bucket"]) if g.label.nunique() == 2]
    a, c, f = np.array([p[0] for p in per_seed]), np.array([p[1] for p in per_seed]), np.array(per_fold)
    return {"auc": float(a.mean()), "auc_sd_seed": float(a.std(ddof=1)), "acc": float(c.mean()),
            "auc_fold": float(f.mean()), "auc_fold_se": float(f.std(ddof=1) / np.sqrt(f.size)), "per_seed_auc": a.round(4).tolist()}


def cmd_eval(mas: str | None, jobs: int) -> None:
    df = pd.read_csv(FEAT)
    y = df.label.to_numpy(int)
    res, oofs = {}, {}

    def add(name, oof, thr=0.5):
        oofs[name] = oof
        res[name] = summarize(oof, thr)
        print(f"{name:42s} AUC {res[name]['auc']:.3f} ± {res[name]['auc_sd_seed']:.3f}  acc {res[name]['acc']:.3f}", flush=True)

    dk = df[["subject"]].merge(pd.read_csv(BDIR / "das_khanna.csv"), on="subject", how="left")
    Xdk = dk.drop(columns=["subject", "n_trials"]).to_numpy(float)
    out = Parallel(n_jobs=jobs)(delayed(run_model)(df, Xdk, lambda s, n=n: dk_factory(n, s)) for n in DK_MODELS)
    for n, o in zip(DK_MODELS, out):
        add(f"Das & Khanna 2021 / {n}", o)

    vj = df[["subject"]].merge(pd.read_csv(BDIR / "vimalajeewa.csv"), on="subject", how="left")
    Xvj = vj.filter(regex="^wav_").to_numpy(float)
    for n, mdl in VJ_MODELS.items():
        add(f"Vimalajeewa 2022 / {n}", run_model(df, Xvj, lambda s, m=mdl: FisherTop(m, 6)))

    pk = df[["subject", "age", "behav_accuracy"]].merge(pd.read_csv(BDIR / "papanikolaou.csv"), on="subject", how="left")
    add("Papanikolaou 2024 / LR benchmark+α", run_model(df, pk[["age", "behav_accuracy", "levy_exp_pdf"]].to_numpy(float), pk_factory))

    choi = ROOT / "outputs/choi_jobs_hbn"
    if (choi / "jobs.json").exists():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from choi_jobs_hbn import job_id
        rows, ok = [], True
        for seed, k, tr, te in folds(df):
            f = choi / "scores" / f"{job_id(df.subject.iloc[tr])}.csv"
            if not f.exists():
                ok = False
                break
            sc = pd.read_csv(f, index_col="subject").score
            rows += [{"seed": seed, "bucket": k, "subject": int(s), "label": int(l), "score": float(sc.loc[s])}
                     for s, l in zip(df.subject.iloc[te], y[te])]
        if ok:
            add("Choi 2023 (mạng chuỗi đồng tử)", pd.DataFrame(rows))
        else:
            print("Choi: thiếu file điểm -> bỏ qua", flush=True)

    if mas:
        s = pd.read_csv(mas)
        for col, name in [("system_risk", "MAS-ADHD (sum rule)"), ("rf_risk", "RF gộp phẳng (baseline)"),
                          ("risk_Pupillometry", "MAS / Pupil agent"), ("risk_Oculomotor", "MAS / Gaze agent"),
                          ("risk_Behavioral", "MAS / Behavioral agent")]:
            if col in s:
                o = s[["seed", "bucket", "subject", "label", col]].rename(columns={col: "score"})
                add(name, o)
        sys_oof = s[["seed", "bucket", "subject", "label", "system_label"]]
        res["MAS-ADHD (sum rule)"]["acc"] = float(np.mean([accuracy_score(g.label, g.system_label)
                                                           for _, g in sys_oof.groupby("seed")]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baselines_hbn.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf8")
    pd.concat([o.assign(method=n) for n, o in oofs.items()]).to_csv(OUT / "baselines_hbn_oof.csv", index=False)
    print(f"-> {OUT / 'baselines_hbn.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "eval"])
    ap.add_argument("--mas", default=None)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    cmd_features(a.jobs) if a.cmd == "features" else cmd_eval(a.mas, a.jobs)


if __name__ == "__main__":
    main()
