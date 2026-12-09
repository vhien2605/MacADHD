"""So sánh với Deng et al. (2022) trên CÙNG tập trẻ HBN và CÙNG giao thức: 10 lần lặp × 10-fold CV, AUC trung bình ± SE.

Mô hình (đều là thành phần của pipeline MAS-ADHD, không dò tham số trên HBN):
  - video_<X>/gaze      : Gaze agent (5 số mũ Lévy + chỉnh tuổi, LogisticRegression) trên gaze lúc xem video X
                          -> so trực tiếp từng cột Bảng 3 của Deng et al. (họ dùng gaze + saliency của video).
  - video_all/gaze      : Gaze agent trên Lévy của cả 4 video (trẻ có đủ 4 video).
  - age_only            : LR chỉ trên tuổi — kiểm tra tín hiệu không đến từ chênh tuổi.
  - MAS trên vis_learn  : chạy riêng bằng scripts/evaluate_system.py --buckets 10 --seeds 10 --seed-start 0, rồi
                          `--system-csv` đọc per_subject_rule.csv để tính AUC theo fold cùng cách.
Chia fold: StratifiedGroupKFold(10, shuffle, random_state=r), r = 0..9 — đúng như evaluate_system.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agents.specialist import make_model  # noqa: E402

LEVY = ("alpha_pdf", "alpha_pdf_x", "alpha_pdf_y", "alpha_dfa", "gamma_msd")
DENG = {  # Bảng 3, Deng et al. 2022 (CNN@Pre-tr., AUC ± SE)
    "FF": (0.646, 0.025), "TP": (0.554, 0.016), "WK": (0.544, 0.01), "DM": (0.503, 0.01)}
DENG_OTHERS = {  # cùng bảng: tái hiện Galgani et al. và Tseng et al. trên HBN
    "FF": {"Galgani": 0.33, "Tseng": 0.608}, "TP": {"Galgani": 0.526, "Tseng": 0.418},
    "WK": {"Galgani": 0.523, "Tseng": 0.561}, "DM": {"Galgani": 0.515, "Tseng": 0.465}}


def cv_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, factory, reps: int = 10, k: int = 10) -> np.ndarray:
    aucs = []
    for r in range(reps):
        for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=r).split(X, y, groups):
            m = factory().fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return np.asarray(aucs)


def summ(a: np.ndarray) -> dict:
    return {"auc": float(a.mean()), "se": float(a.std(ddof=1) / np.sqrt(a.size)), "n_folds": int(a.size)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=str(ROOT / "data/external/hbn/features_hbn_videos.csv"))
    ap.add_argument("--system-csv", default=None, help="per_subject_rule.csv của evaluate_system (10 bucket × 10 seed)")
    ap.add_argument("--out", default=str(ROOT / "outputs/external_hbn/deng_protocol.json"))
    a = ap.parse_args()
    res = {}

    v = pd.read_csv(a.videos)
    gaze = lambda: make_model("Oculomotor")  # noqa: E731
    for code in DENG:
        cols = [f"gaze_levy_{code.lower()}_{n}" for n in LEVY]
        d = v.dropna(subset=cols[:1] + cols[3:]).reset_index(drop=True)
        X = d[cols + ["age"]].to_numpy(float)
        y, g = d.label.to_numpy(int), d.subject.to_numpy()
        res[f"video_{code}/gaze"] = {**summ(cv_auc(X, y, g, gaze)), "n": int(len(d)), "n_adhd": int(y.sum()),
                                     "deng_cnn_pretr": DENG[code], **DENG_OTHERS[code]}
        res[f"video_{code}/age_only"] = summ(cv_auc(d[["age"]].to_numpy(float), y, g,
                                                    lambda: make_pipeline(StandardScaler(), LogisticRegression())))
        print(code, res[f"video_{code}/gaze"], flush=True)
    allc = [f"gaze_levy_{c.lower()}_{n}" for c in DENG for n in LEVY]
    d = v.dropna(subset=[c for c in allc if "alpha_pdf" not in c]).reset_index(drop=True)
    res["video_all/gaze"] = {**summ(cv_auc(d[allc + ["age"]].to_numpy(float), d.label.to_numpy(int),
                                           d.subject.to_numpy(), gaze)), "n": int(len(d))}
    print("all", res["video_all/gaze"], flush=True)

    if a.system_csv:
        s = pd.read_csv(a.system_csv)
        for col, name in [("system_risk", "vis_learn/MAS (luật)"), ("rf_risk", "vis_learn/RF gộp phẳng"),
                          ("risk_Pupillometry", "vis_learn/Pupil agent"), ("risk_Oculomotor", "vis_learn/Gaze agent"),
                          ("risk_Behavioral", "vis_learn/Behavioral agent")]:
            if col not in s:
                continue
            aucs = [roc_auc_score(g.label, g[col]) for _, g in s.groupby(["seed", "bucket"]) if g.label.nunique() == 2]
            res[name] = {**summ(np.asarray(aucs)), "n": int(s.subject.nunique())}
            print(name, res[name], flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
