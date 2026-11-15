"""
Thử áp cách làm của hai bài tái hiện (paper_reimpl/04_sharma_2025, 05_choi_2023) cho Pupillometry agent.

Cùng giao thức với scripts/evaluate_system.py: 50 trẻ của features_v2_nowisc.csv (baseline Lévy), 5 bucket
StratifiedGroupKFold theo Subject, mỗi seed một cách xáo; mọi bước fit chỉ trên bucket train.
Đo AUC / accuracy (ngưỡng 0,5) của RIÊNG kênh đồng tử trên 50 trẻ, gộp out-of-fold mỗi seed.

  current      Pupillometry agent hiện tại: 38 đặc trưng pupil_* (trung bình + IIV), RF (make_model)
  sharma       72 đặc trưng đồng tử theo block của Sharma (9 đại lượng × 8 block), cùng pipeline RF
  sharma_sel   như trên + giữ 10 cột F-test tốt nhất, chọn TRONG fold (thay cho ANOVA trên cả mẫu của bài)
  current+sh   38 + 72 cột, RF
  choi         mạng chuỗi của Choi (core/pupil_seq.py), điểm trẻ = trung bình xác suất trial
               (scripts/exp_pupil_seq.py, chỉ các seed đã chạy)
  current⊕choi trung bình cộng xác suất current và choi (sum rule, không trọng số đặt tay)
  clagnet      mô hình CLAGNet của Sharma (bộ đặc trưng pupil, ANOVA + SMOTE trong fold), điểm tính bằng
               paper_reimpl/04_sharma_2025/src/agent_folds.py trong cùng fold; ⊕ = trung bình xác suất
  svm, svm⊕choi  như trên với SVC RBF thay RF (scripts/exp_pupil_improve.py: +0,025 AUC trên seed 60–79)

    .venv/bin/python scripts/exp_paper_pupil.py --seeds 40-59
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.specialist import feature_columns, make_model   # noqa: E402

OUT = Path("outputs/exp_paper_pupil")
SH_FEATS = ["max_pupil_size", "mean_pupil_size", "median_pupil_size",
            "max_pupil_constriction_rate", "mean_pupil_constriction_rate", "median_pupil_constriction_rate",
            "max_pupil_dilation_rate", "mean_pupil_dilation_rate", "median_pupil_dilation_rate"]


def sharma_wide(path: str) -> pd.DataFrame:
    b = pd.read_csv(path)
    b = b[b.group != "on-ADHD"]
    w = b.pivot_table(index="subject", columns="block", values=SH_FEATS)
    w.columns = [f"pupil_sh_{f}_{k}" for f, k in w.columns]
    return w.reset_index()


def svm_model():
    m = make_model("Pupillometry")
    m.steps[-1] = ("clf", SVC(C=1.0, probability=True, class_weight="balanced", random_state=42))
    return m


def with_sel(k: int):
    m = make_model("Pupillometry")
    m.steps.insert(len(m.steps) - 1, ("kbest", SelectKBest(f_classif, k=k)))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features_v2_nowisc.csv")
    ap.add_argument("--blocks", default="data/processed/pupil_blocks.csv")
    ap.add_argument("--choi", default="outputs/exp_paper_pupil/choi_scores_e20.csv")
    ap.add_argument("--clagnet", default="outputs/exp_paper_pupil/clagnet_scores.csv")
    ap.add_argument("--seeds", default="40-59")
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    sh = sharma_wide(args.blocks)
    df = df.merge(sh, on="subject", how="left")
    y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
    cur = feature_columns(df[[c for c in df.columns if not c.startswith("pupil_sh_")]], "Pupillometry")
    shc = [c for c in df.columns if c.startswith("pupil_sh_")]
    print(f"{len(y)} trẻ, current {len(cur)} cột, sharma {len(shc)} cột")
    choi = pd.read_csv(args.choi) if Path(args.choi).exists() else pd.DataFrame(columns=["seed", "subject", "score"])
    clag = pd.read_csv(args.clagnet) if Path(args.clagnet).exists() else pd.DataFrame(columns=["seed", "subject", "score"])

    variants = {"current": (cur, lambda: make_model("Pupillometry")),
                "sharma": (shc, lambda: make_model("Pupillometry")),
                "sharma_sel": (shc, lambda: with_sel(10)),
                "current+sh": (cur + shc, lambda: make_model("Pupillometry")),
                "svm": (cur, svm_model)}
    a, b = (int(v) for v in args.seeds.split("-"))
    rows = []
    for seed in range(a, b + 1):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        P = {v: np.zeros(len(y)) for v in variants}
        for tr, te in cv.split(df.index.to_numpy(), y, groups):
            for v, (cols, mk) in variants.items():
                X = df[cols].to_numpy(dtype=float)
                P[v][te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        c = choi[choi.seed == seed].set_index("subject").score
        if len(c) == len(y):
            P["choi"] = c.loc[groups].to_numpy()
            P["current⊕choi"] = (P["current"] + P["choi"]) / 2
            P["svm⊕choi"] = (P["svm"] + P["choi"]) / 2
        g = clag[clag.seed == seed].set_index("subject").score
        if len(g) == len(y):
            P["clagnet"] = g.loc[groups].to_numpy()
            P["current⊕clagnet"] = (P["current"] + P["clagnet"]) / 2
            if "choi" in P:
                P["current⊕choi⊕clagnet"] = (P["current"] + P["choi"] + P["clagnet"]) / 3
        for v, p in P.items():
            rows.append({"seed": seed, "variant": v, "auc": roc_auc_score(y, p),
                         "acc": accuracy_score(y, (p >= 0.5).astype(int)),
                         "f1": f1_score(y, (p >= 0.5).astype(int))})
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "per_seed.csv", index=False)

    L = [f"# Pupillometry agent: hiện tại vs cách của Sharma / Choi", "",
         f"50 trẻ, 5 bucket theo Subject, seed {a}–{b}. Mean ± SD qua seed; Δ và Wilcoxon so với `current` "
         "trên CÙNG các seed của biến thể.", "",
         "| Biến thể | Số seed | AUC | Accuracy | F1 | ΔAUC | thắng | p (Wilcoxon) |", "|---|---|---|---|---|---|---|---|"]
    base = r[r.variant == "current"].set_index("seed")
    for v, g in r.groupby("variant", sort=False):
        g = g.set_index("seed")
        d = g.auc - base.auc.loc[g.index]
        p = wilcoxon(d).pvalue if v != "current" and (d != 0).any() and len(d) >= 5 else float("nan")
        L.append(f"| {v} | {len(g)} | {g.auc.mean():.3f} ± {g.auc.std():.3f} | {g.acc.mean():.3f} ± {g.acc.std():.3f} | "
                 f"{g.f1.mean():.3f} ± {g.f1.std():.3f} | "
                 f"{d.mean():+.3f} | {(d > 0).sum()}/{len(d)} | {p:.4f} |")
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
