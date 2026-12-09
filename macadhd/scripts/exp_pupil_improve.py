"""
Thử các hướng cải thiện Pupillometry agent, cùng giao thức scripts/evaluate_system.py (50 trẻ,
features_v2_nowisc.csv, StratifiedGroupKFold 5 bucket theo Subject, mọi bước fit chỉ trên bucket train).

  --seeds 40-59 : dò (explore)
  --seeds 60-79 : kiểm chứng các biến thể thắng — bộ seed không dùng để chọn

Biến thể (đặt tên trong VARIANTS):
  current            agent hiện tại: 37 cột pupil_*, impute → scale → RF(RF_PARAMS)
  lr / lr_c01        LogisticRegression L2 (C = 1 / 0,1), class_weight balanced
  et                 ExtraTrees cùng tham số RF
  rf_deep            RF không giới hạn độ sâu, min_samples_leaf 2
  hgb                HistGradientBoosting (mặc định, nhỏ)
  svm                SVC RBF, xác suất Platt
  k5 / k10 / k15     TopK F-test trong fold + RF
  age                hiệu chỉnh tuổi (AgeAdjust: x ~ tuổi + nhãn trên train, trừ phần tuổi) + RF
  onmed              thêm phiên on-med (nhãn 1) của trẻ thuộc bucket train vào tập huấn luyện
  new                current + đặc trưng đồng tử mới từ trials.csv (pupil_x_*, xem trial_extra)
  new_only           chỉ đặc trưng mới
  trial_rf           RF học trên từng trial (đặc trưng đồng tử cấp trial), điểm trẻ = trung bình xác suất

    .venv/bin/python scripts/exp_pupil_improve.py --seeds 40-59
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.specialist import RF_PARAMS, AgeAdjust, TopK, feature_columns   # noqa: E402

OUT = Path("outputs/exp_pupil_improve")
TRIAL_PUPIL = ["pupil_baseline", "pupil_tepr_encoding", "pupil_tepr_delay", "pupil_tepr_distractor",
               "pupil_tepr_probe", "pupil_peak_probe", "pupil_slope_probe"]


def _z(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / (x.std() + 1e-9)


def trial_extra(t: pd.DataFrame) -> pd.DataFrame:
    """Đặc trưng đồng tử mới theo phiên (subject, group), tính trên trial hợp lệ, đã z-score trong phiên
    (đơn vị đồng tử của EyeLink tuỳ ý giữa các phiên):
      trend_*      độ dốc theo vị trí trial (time-on-task / mệt) của baseline và TEPR probe
      rt_coupling  Spearman(TEPR probe, RT) trên trial có trả lời; base_rt tương tự với baseline
      corr_gap     TEPR probe trung bình trial đúng − trial sai
      base_correct Spearman(baseline trước trial, đúng/sai) — arousal trước trial dự báo kết quả
      lapse_base   baseline trung bình trước trial bỏ lỡ − các trial còn lại
      first_last   TEPR probe 1/4 cuối − 1/4 đầu"""
    t = t[t.pupil_valid_trial >= 0.5]
    rows = []
    for (s, g), d in t.groupby(["subject", "group"]):
        d = d.sort_values("trial_pos")
        b, tp = _z(d.pupil_baseline), _z(d.pupil_tepr_probe)
        pos = d.trial_pos.to_numpy()
        r = {"subject": s, "group": g}
        r["pupil_x_trend_base"] = np.polyfit(pos, b, 1)[0] if len(d) > 10 else np.nan
        r["pupil_x_trend_tepr"] = np.polyfit(pos, tp.fillna(0), 1)[0] if len(d) > 10 else np.nan
        ans = d.behav_rt.notna() & (d.behav_omission != 1)
        r["pupil_x_rt_coupling"] = spearmanr(tp[ans], d.behav_rt[ans]).statistic if ans.sum() > 10 else np.nan
        r["pupil_x_base_rt"] = spearmanr(b[ans], d.behav_rt[ans]).statistic if ans.sum() > 10 else np.nan
        c = d.behav_correct
        r["pupil_x_corr_gap"] = tp[c == 1].mean() - tp[c == 0].mean() if (c == 0).sum() > 3 else np.nan
        r["pupil_x_base_correct"] = spearmanr(b[c.notna()], c[c.notna()]).statistic if c.notna().sum() > 10 else np.nan
        om = d.behav_omission == 1
        r["pupil_x_lapse_base"] = b[om].mean() - b[~om].mean() if om.sum() >= 3 else np.nan
        q = len(d) // 4
        r["pupil_x_first_last"] = tp.iloc[-q:].mean() - tp.iloc[:q].mean() if q >= 5 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def pipe(clf, extra=()):
    return Pipeline([("impute", SimpleImputer(strategy="median")), *extra, ("scale", StandardScaler()), ("clf", clf)])


rf = lambda **k: RandomForestClassifier(**{**RF_PARAMS, **k})
MODELS = {
    "current": lambda: pipe(rf()),
    "lr": lambda: pipe(LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")),
    "lr_c01": lambda: pipe(LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced")),
    "et": lambda: pipe(ExtraTreesClassifier(**RF_PARAMS)),
    "rf_deep": lambda: pipe(rf(max_depth=None, min_samples_leaf=2)),
    "hgb": lambda: pipe(HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.05,
                                                       class_weight="balanced", random_state=42)),
    "svm": lambda: pipe(SVC(C=1.0, probability=True, class_weight="balanced", random_state=42)),
    "k5": lambda: Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                            ("sel", TopK(5)), ("clf", rf())]),
    "k10": lambda: Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                             ("sel", TopK(10)), ("clf", rf())]),
    "k15": lambda: Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                             ("sel", TopK(15)), ("clf", rf())]),
    "age": lambda: pipe(rf(), extra=[("age", AgeAdjust())]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features_v2_nowisc.csv")
    ap.add_argument("--trials", default="data/processed/trials.csv")
    ap.add_argument("--seeds", default="40-59")
    ap.add_argument("--only", default="", help="danh sách biến thể, phẩy ngăn cách (mặc định: tất cả)")
    args = ap.parse_args()

    full = pd.read_csv(args.features)
    trials = pd.read_csv(args.trials)
    full = full.merge(trial_extra(trials), on=["subject", "group"], how="left")
    df = full[full.label.notna()].reset_index(drop=True)
    onmed = full[full.group == "on-ADHD"].reset_index(drop=True)
    y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
    cur = feature_columns(df[[c for c in df.columns if not c.startswith("pupil_x_")]], "Pupillometry")
    new = [c for c in df.columns if c.startswith("pupil_x_")]
    print(f"{len(y)} trẻ; current {len(cur)} cột; mới {len(new)} cột; on-med {len(onmed)} phiên")

    # biến thể = (cột, hàm dựng model, có thêm on-med không)
    V = {k: (cur + ["age"] if k == "age" else cur, m, False) for k, m in MODELS.items()}
    V["onmed"] = (cur, MODELS["current"], True)
    V["new"] = (cur + new, MODELS["current"], False)
    V["new_only"] = (new, MODELS["current"], False)
    if args.only:
        V = {k: v for k, v in V.items() if k in args.only.split(",") or k == "current"}

    tr_trials = trials[trials.group != "on-ADHD"].copy()
    a, b = (int(v) for v in args.seeds.split("-"))
    rows = []
    for seed in range(a, b + 1):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        P = {k: np.zeros(len(y)) for k in V}
        P["trial_rf"] = np.zeros(len(y))
        for tr, te in cv.split(df.index.to_numpy(), y, groups):
            for k, (cols, mk, use_on) in V.items():
                Xtr, ytr = df.iloc[tr][cols].to_numpy(float), y[tr]
                if use_on:
                    extra = onmed[onmed.subject.isin(groups[tr])]
                    Xtr = np.vstack([Xtr, extra[cols].to_numpy(float)])
                    ytr = np.r_[ytr, np.ones(len(extra), int)]
                P[k][te] = mk().fit(Xtr, ytr).predict_proba(df.iloc[te][cols].to_numpy(float))[:, 1]
            if not args.only or "trial_rf" in args.only:
                ttr = tr_trials[tr_trials.subject.isin(groups[tr])]
                tte = tr_trials[tr_trials.subject.isin(groups[te])]
                m = MODELS["current"]().fit(ttr[TRIAL_PUPIL].to_numpy(float), (ttr.group != "Ctrl").astype(int))
                pt = pd.Series(m.predict_proba(tte[TRIAL_PUPIL].to_numpy(float))[:, 1], index=tte.subject.values)
                P["trial_rf"][te] = pt.groupby(level=0).mean().loc[groups[te]].to_numpy()
        if args.only and "trial_rf" not in args.only:
            P.pop("trial_rf")
        for k, p in P.items():
            rows.append({"seed": seed, "variant": k, "auc": roc_auc_score(y, p),
                         "acc": accuracy_score(y, (p >= 0.5).astype(int))})
        print(f"seed {seed} xong", flush=True)

    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / f"per_seed_{a}_{b}.csv", index=False)
    base = r[r.variant == "current"].set_index("seed")
    L = [f"| Biến thể | AUC | Accuracy | ΔAUC | thắng | p | ΔAcc |", "|---|---|---|---|---|---|---|"]
    summ = []
    for k, g in r.groupby("variant", sort=False):
        g = g.set_index("seed")
        d, da = g.auc - base.auc, g.acc - base.acc
        p = wilcoxon(d).pvalue if k != "current" and (d != 0).any() else float("nan")
        summ.append((g.auc.mean(), f"| {k} | {g.auc.mean():.3f} ± {g.auc.std():.3f} | {g.acc.mean():.3f} | "
                     f"{d.mean():+.3f} | {(d > 0).sum()}/{len(d)} | {p:.4f} | {da.mean():+.3f} |"))
    L += [s for _, s in sorted(summ, reverse=True)]
    (OUT / f"results_{a}_{b}.md").write_text(f"seed {a}–{b}\n\n" + "\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
