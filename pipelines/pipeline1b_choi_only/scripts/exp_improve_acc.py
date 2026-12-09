"""
Thử mọi hướng tăng Acc/F1 cho hệ đã chọn — Pupil (cũ) + Gaze (chỉ Lévy · LR) + Behavioral (cũ + WISC).

Tầng luật, hợp nhất ĐÚNG như hệ thật (phân vị trong điểm OOF của train -> trung bình 3 kênh -> ngưỡng 0,5),
StratifiedGroupKFold(5) theo Subject, 20 seed. Mọi tham số (hồi quy tuổi, chọn đặc trưng, trọng số, ngưỡng,
hiệu chỉnh) chỉ học trên tập train của fold — điểm dùng để học là điểm OUT-OF-FOLD trong train.

Các hướng:
  AGE   hiệu chỉnh tuổi: x ~ a + b·age + c·label hồi quy trên train, trừ phần b·age (loại tuổi, giữ hiệu ứng nhóm)
        — vì trẻ bị đoán sai là trẻ có tuổi lệch khỏi nhóm (Ctrl sai TB 9,0 tuổi vs 11,1; ADHD sai 10,9 vs 10,2)
  TIME  đặc trưng theo thời gian trong phiên (mỏi dần): độ dốc theo trial_pos và (3 block cuối − 3 block đầu)
        của đồng tử (-> Pupil) và hành vi (-> Behavioral), từ data/processed/trials.csv
  SEL   chọn k đặc trưng ANOVA trong fold (giảm nhiễu cho RF)
  MODEL ExtraTrees / LR cho Pupil, Behavioral; LR C nhỏ cho Gaze
  FUSE  hiệu chỉnh xác suất từng kênh (Platt trên OOF train) rồi trung bình · luật "kênh mạnh" (một kênh rất
        cao/thấp và điểm gộp gần 0,5 -> theo kênh đó; ngưỡng chọn trên OOF train)

Cấu hình thắng phải được xác nhận lại trên seed 60-79 (--confirm), vì thử nhiều cấu hình thì phải phòng chọn may.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import warnings
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
from agents.specialist import QC_COLS  # noqa: E402

SEED = 42


# ----------------------------------------------------------------------------- dữ liệu
def time_features() -> pd.DataFrame:
    t = pd.read_csv("data/processed/trials.csv")
    vars_ = {"pupil": ["pupil_baseline", "pupil_tepr_probe", "pupil_peak_probe"],
             "behav": ["behav_correct", "behav_rt", "behav_omission"]}
    rows = []
    for (s, g), d in t.groupby(["subject", "group"]):
        r = {"subject": s, "group": g}
        early, late = d.trial_pos < 0.375, d.trial_pos >= 0.625
        for ch, vs in vars_.items():
            for v in vs:
                x = d[[v, "trial_pos"]].dropna()
                r[f"{ch}_time_slope_{v.split('_', 1)[1]}"] = (np.polyfit(x.trial_pos, x[v], 1)[0]
                                                            if len(x) > 20 and x[v].nunique() > 1 else np.nan)
                r[f"{ch}_time_late_early_{v.split('_', 1)[1]}"] = d.loc[late, v].mean() - d.loc[early, v].mean()
        rows.append(r)
    return pd.DataFrame(rows)


DF = pd.read_csv("data/processed/features_v2.csv").merge(time_features(), on=["subject", "group"], how="left")
DF = DF[DF.label.notna()].reset_index(drop=True)
Y, GROUPS, AGE = DF.label.astype(int).to_numpy(), DF.subject.to_numpy(), DF.age.to_numpy(float)
pre = lambda p: [c for c in DF.columns if c.startswith(p) and c not in QC_COLS]
PUPIL0 = [c for c in pre("pupil_") if not c.startswith("pupil_time_")]
LEVY = pre("gaze_levy_")
BEHAV0 = [c for c in pre("behav_") if not c.startswith("behav_time_")]          # cũ + WISC
PUPIL_T, BEHAV_T = pre("pupil_time_"), pre("behav_time_")


# ----------------------------------------------------------------------------- bộ biến đổi
class AgeAdjust(BaseEstimator, TransformerMixin):
    """Cột cuối là tuổi. Hồi quy x ~ age + label trên dữ liệu fit, trừ phần do tuổi, bỏ cột tuổi."""

    def fit(self, X, y):
        A, Xf = X[:, -1:], X[:, :-1]
        D = np.column_stack([A, y])
        self.b_ = np.array([LinearRegression().fit(D, Xf[:, j]).coef_[0] for j in range(Xf.shape[1])])
        self.a0_ = np.nanmean(A)
        return self

    def transform(self, X):
        return X[:, :-1] - (X[:, -1:] - self.a0_) * self.b_


class TopK(BaseEstimator, TransformerMixin):
    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y):
        f, _ = f_classif(X, y)
        self.keep_ = np.argsort(-np.nan_to_num(f))[:self.k]
        return self

    def transform(self, X):
        return X[:, self.keep_]


CLF = {
    "rf": lambda: RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5, max_features="sqrt",
                                         class_weight="balanced", random_state=SEED, n_jobs=1),
    "et": lambda: ExtraTreesClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5, max_features="sqrt",
                                       class_weight="balanced", random_state=SEED, n_jobs=1),
    "lr": lambda: LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"),
    "lr01": lambda: LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"),
}


def make(c):
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if c.get("age"):
        steps.append(("age", AgeAdjust()))
    steps.append(("scale", StandardScaler()))
    if c.get("k"):
        steps.append(("sel", TopK(c["k"])))
    steps.append(("clf", CLF[c["clf"]]()))
    return Pipeline(steps)


def ch(cols, clf="rf", age=False, k=None):
    return dict(cols=cols, clf=clf, age=age, k=k)


CHANNELS = {
    # Pupil
    "P": ch(PUPIL0), "P_age": ch(PUPIL0, age=True), "P_time": ch(PUPIL0 + PUPIL_T),
    "P_k10": ch(PUPIL0, k=10), "P_k20": ch(PUPIL0, k=20), "P_et": ch(PUPIL0, "et"), "P_lr": ch(PUPIL0, "lr01"),
    # Gaze (Lévy)
    "G": ch(LEVY, "lr"), "G_age": ch(LEVY, "lr", age=True), "G_c01": ch(LEVY, "lr01"),
    # Behavioral (cũ + WISC)
    "B": ch(BEHAV0), "B_age": ch(BEHAV0, age=True), "B_time": ch(BEHAV0 + BEHAV_T),
    "B_k10": ch(BEHAV0, k=10), "B_k20": ch(BEHAV0, k=20), "B_et": ch(BEHAV0, "et"), "B_lr": ch(BEHAV0, "lr01"),
}


# ----------------------------------------------------------------------------- chạy kênh
def pct(ref, s):
    return np.searchsorted(ref, s, side="right") / ref.size


def run_channel(c, seed):
    X = DF[c["cols"]].to_numpy(float)
    if c.get("age"):
        X = np.column_stack([X, AGE])
    out = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, Y, GROUPS):
        ytr = Y[tr]
        oof = np.full(len(tr), np.nan)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, ytr):
            oof[b] = make(c).fit(X[tr][a], ytr[a]).predict_proba(X[tr][b])[:, 1]
        m = make(c).fit(X[tr], ytr)
        raw = m.predict_proba(X[te])[:, 1]
        ref = np.sort(oof)
        out.append(dict(tr=tr, te=te, oof=oof, raw=raw, pct_te=pct(ref, raw), pct_oof=pct(ref, oof)))
    return out


# ----------------------------------------------------------------------------- luật gộp
def fuse(chs, rule="mean"):
    """chs: list kết quả run_channel của 3 kênh. Trả (điểm, nhãn) cho 50 trẻ."""
    n = len(Y)
    score, lab = np.zeros(n), np.zeros(n, int)
    for k in range(5):
        fs = [c[k] for c in chs]
        tr, te = fs[0]["tr"], fs[0]["te"]
        Pte = np.column_stack([f["pct_te"] for f in fs])
        Ptr = np.column_stack([f["pct_oof"] for f in fs])
        ytr = Y[tr]
        if rule == "mean":
            s = np.round(Pte.mean(1), 4); t = 0.5
        elif rule == "platt":
            # hiệu chỉnh từng kênh trên điểm OOF train, rồi trung bình xác suất
            cal = [LogisticRegression(C=1e6).fit(np.c_[fs[j]["oof"]], ytr) for j in range(3)]
            s = np.mean([cal[j].predict_proba(np.c_[fs[j]["raw"]])[:, 1] for j in range(3)], 0); t = 0.5
        elif rule == "strong":
            # một kênh rất mạnh + điểm gộp gần ngưỡng -> theo kênh đó; (h, w) chọn trên OOF train
            def apply(P, h, w):
                m = P.mean(1); L = (m >= 0.5).astype(int)
                near = np.abs(m - 0.5) <= w
                L[near & (P.max(1) >= h)] = 1
                L[near & (P.min(1) <= 1 - h) & ~(P.max(1) >= h)] = 0
                return L
            grid = list(itertools.product([0.75, 0.8, 0.85, 0.9, 1.01], [0.05, 0.1, 0.15]))
            h, w = max(grid, key=lambda g: ((apply(Ptr, *g) == ytr).mean(), -g[1]))
            s = np.round(Pte.mean(1), 4)
            score[te], lab[te] = s, apply(Pte, h, w)
            continue
        score[te], lab[te] = s, (s >= t).astype(int)
    return score, lab


def metrics(score, lab):
    return dict(acc=(lab == Y).mean(), f1=f1_score(Y, lab), auc=roc_auc_score(Y, score),
                sens=lab[Y == 1].mean(), spec=1 - lab[Y == 0].mean())


SYSTEMS = {
    "Hệ hiện tại (P + G Lévy + B cũ+WISC)": ("P", "G", "B", "mean"),
    "AGE · Pupil": ("P_age", "G", "B", "mean"),
    "AGE · Gaze": ("P", "G_age", "B", "mean"),
    "AGE · Behavioral": ("P", "G", "B_age", "mean"),
    "AGE · cả 3 kênh": ("P_age", "G_age", "B_age", "mean"),
    "TIME · Pupil": ("P_time", "G", "B", "mean"),
    "TIME · Behavioral": ("P", "G", "B_time", "mean"),
    "TIME · cả 2": ("P_time", "G", "B_time", "mean"),
    "SEL · Pupil top-10": ("P_k10", "G", "B", "mean"),
    "SEL · Pupil top-20": ("P_k20", "G", "B", "mean"),
    "SEL · Behavioral top-10": ("P", "G", "B_k10", "mean"),
    "SEL · Behavioral top-20": ("P", "G", "B_k20", "mean"),
    "MODEL · Pupil ExtraTrees": ("P_et", "G", "B", "mean"),
    "MODEL · Pupil LR": ("P_lr", "G", "B", "mean"),
    "MODEL · Behavioral ExtraTrees": ("P", "G", "B_et", "mean"),
    "MODEL · Behavioral LR": ("P", "G", "B_lr", "mean"),
    "MODEL · Gaze LR C=0,1": ("P", "G_c01", "B", "mean"),
    "FUSE · hiệu chỉnh Platt": ("P", "G", "B", "platt"),
    "FUSE · luật kênh mạnh": ("P", "G", "B", "strong"),
    # tổ hợp các ứng viên thắng ở seed 40-59 (chỉ chạy khi xác nhận trên seed 60-79)
    "AGE · Gaze + luật kênh mạnh": ("P", "G_age", "B", "strong"),
    "AGE · Gaze + SEL · Behavioral top-10": ("P", "G_age", "B_k10", "mean"),
}


def one(seed, systems):
    need = sorted({c for v in systems.values() for c in v[:3]})
    res = {c: run_channel(CHANNELS[c], seed) for c in need}
    rows = []
    for name, (p, g, b, rule) in systems.items():
        rows.append(dict(seed=seed, system=name, **metrics(*fuse([res[p], res[g], res[b]], rule))))
    for c in need:                      # từng kênh riêng: AUC + acc ở ngưỡng phân vị 0,5
        s = np.zeros(len(Y))
        for f in res[c]:
            s[f["te"]] = f["pct_te"]
        rows.append(dict(seed=seed, system=f"[kênh] {c}", **metrics(s, (s >= 0.5).astype(int))))
    return rows


def summarize(R, base):
    ref = R[R.system == base].set_index("seed").sort_index()
    rows = []
    for name in R.system.unique():
        m = R[R.system == name].set_index("seed").sort_index()
        r = dict(system=name, **{k: m[k].mean() for k in ("acc", "f1", "auc", "sens", "spec")})
        if name != base and not name.startswith("[kênh]"):
            for k in ("acc", "f1", "auc"):
                d = m[k] - ref[k]
                r[f"d_{k}"] = d.mean()
                r[f"p_{k}"] = wilcoxon(m[k], ref[k]).pvalue if (d != 0).any() else 1.0
            r["win_acc"] = f"{int((m.acc > ref.acc).sum())}/{int((m.acc < ref.acc).sum())}"
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--only", nargs="*", help="chỉ chạy các hệ có tên này (để xác nhận trên seed khác)")
    ap.add_argument("--out", default="outputs/exp_improve_acc")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    base = "Hệ hiện tại (P + G Lévy + B cũ+WISC)"
    systems = {k: v for k, v in SYSTEMS.items() if not a.only or k in a.only or k == base}
    print(f"n={len(Y)} · {len(PUPIL0)} pupil · {len(LEVY)} Lévy · {len(BEHAV0)} behav(+WISC) · "
          f"+{len(PUPIL_T)} pupil_time · +{len(BEHAV_T)} behav_time · seed {a.seed_start}-{a.seed_start + a.seeds - 1}")
    R = pd.DataFrame([r for rs in Parallel(n_jobs=a.jobs)(delayed(one)(s, systems)
                                                         for s in range(a.seed_start, a.seed_start + a.seeds))
                      for r in rs])
    o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
    R.to_csv(o / f"per_seed_{a.seed_start}.csv", index=False)
    S = summarize(R, base)
    S.to_csv(o / f"summary_{a.seed_start}.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
