"""
Thử các hướng cải thiện độ chính xác cho T1, tất cả đều đo bằng cùng giao thức:
StratifiedGroupKFold theo Subject, nhiều seed, không rò rỉ.

Các hướng thử:
  1. bỏ biến chất lượng đo khỏi feature set
  2. stacking theo agent (kiến trúc MAS-ADHD thật) thay vì gộp phẳng 34 đặc trưng
  3. hiệu chỉnh ngưỡng quyết định trong fold train
  4. chọn đặc trưng bằng độ nhạy với thuốc (T2) thay vì bằng nhãn T1
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

N_FOLDS = 5
# n_jobs=1 là CỐ Ý: mỗi lần fit chỉ ~40 mẫu x 12 đặc trưng, chi phí dựng thread
# pool lớn hơn nhiều so với chính việc huấn luyện. Đặt -1 làm chậm khoảng 10 lần.
RF_PARAMS = dict(
    n_estimators=300, max_depth=4, min_samples_leaf=5, max_features="sqrt",
    class_weight="balanced", random_state=42, n_jobs=1,
)
# biến đo CHẤT LƯỢNG GHI, không phải đặc điểm của trẻ — để trong model là mời
# nó học "phiên nào ghi kém" thay vì "trẻ nào ADHD"
QC_COLS = ["pupil_valid_rate", "gaze_center_offset"]


def make_rf() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(**RF_PARAMS)),
    ])


def tune_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Ngưỡng tối ưu Youden's J. Chỉ được gọi trên dữ liệu TRAIN."""
    fpr, tpr, thr = roc_curve(y_true, prob)
    return float(thr[int(np.argmax(tpr - fpr))])


def medication_sensitive_features(df_all: pd.DataFrame, subjects: np.ndarray,
                                  feature_cols: list[str], top_k: int) -> list[str]:
    """Chọn đặc trưng theo độ nhạy với thuốc, KHÔNG dùng nhãn của T1.

    Phép kiểm này chỉ so mỗi trẻ ADHD với CHÍNH NÓ ở phiên on- và off-medication.
    Nó không hề chạm tới nhóm chứng và không dùng tương phản nhãn Ctrl/ADHD,
    nên không nhìn thấy thứ mà T1 phải dự đoán. Vẫn gọi trong fold train để sạch
    hoàn toàn: chỉ những trẻ thuộc fold train mới được tham gia chọn.
    """
    off = df_all[(df_all.group == "off-ADHD") & (df_all.subject.isin(subjects))].set_index("subject")
    on = df_all[(df_all.group == "on-ADHD") & (df_all.subject.isin(subjects))].set_index("subject")
    paired = sorted(set(off.index) & set(on.index))
    if len(paired) < 8:
        return feature_cols

    scored = []
    for col in feature_cols:
        a = off.loc[paired, col].to_numpy(dtype=float)
        b = on.loc[paired, col].to_numpy(dtype=float)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 8:
            continue
        try:
            _, p = wilcoxon(a[m], b[m])
        except ValueError:
            continue
        scored.append((p, col))
    if len(scored) < top_k:
        return feature_cols
    scored.sort()
    return [c for _, c in scored[:top_k]]


def run_flat(df, y, groups, cols, seeds, tune=False):
    X = df[cols].to_numpy(dtype=float)
    acc, f1, auc = [], [], []
    for seed in seeds:
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        prob = np.zeros(len(y))
        pred = np.zeros(len(y), dtype=int)
        for tr, te in cv.split(X, y, groups):
            model = make_rf()
            model.fit(X[tr], y[tr])
            prob[te] = model.predict_proba(X[te])[:, 1]
            thr = tune_threshold(y[tr], model.predict_proba(X[tr])[:, 1]) if tune else 0.5
            pred[te] = (prob[te] >= thr).astype(int)
        acc.append(accuracy_score(y, pred))
        f1.append(f1_score(y, pred))
        auc.append(roc_auc_score(y, prob))
    return np.mean(acc), np.mean(f1), np.mean(auc), np.std(auc)


def run_stack(df, y, groups, agent_cols, fusion, seeds, tune=False):
    """Kiến trúc MAS-ADHD: mỗi agent ra một xác suất, Board hợp nhất các con số đó."""
    acc, f1, auc = [], [], []
    n_agents = len(agent_cols)
    for seed in seeds:
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        prob = np.zeros(len(y))
        pred = np.zeros(len(y), dtype=int)
        for tr, te in cv.split(df.index.to_numpy(), y, groups):
            meta_tr = np.zeros((len(tr), n_agents))
            meta_te = np.zeros((len(te), n_agents))
            for j, cols in enumerate(agent_cols):
                X = df[cols].to_numpy(dtype=float)
                inner = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
                for itr, ite in inner.split(X[tr], y[tr], groups[tr]):
                    m = make_rf(); m.fit(X[tr][itr], y[tr][itr])
                    meta_tr[ite, j] = m.predict_proba(X[tr][ite])[:, 1]
                m = make_rf(); m.fit(X[tr], y[tr])
                meta_te[:, j] = m.predict_proba(X[te])[:, 1]

            if fusion == "rank":          # chuẩn hoá phân vị theo nhóm tham chiếu rồi sum rule
                R_tr = np.zeros_like(meta_tr); R_te = np.zeros_like(meta_te)
                for j in range(n_agents):
                    ref = np.sort(meta_tr[:, j])
                    R_tr[:, j] = np.searchsorted(ref, meta_tr[:, j], "right") / len(ref)
                    R_te[:, j] = np.searchsorted(ref, meta_te[:, j], "right") / len(ref)
                p_tr, p_te = R_tr.mean(1), R_te.mean(1)
            elif fusion == "mean":
                p_tr, p_te = meta_tr.mean(1), meta_te.mean(1)
            else:
                fuse = LogisticRegression(max_iter=2000, class_weight="balanced")
                fuse.fit(meta_tr, y[tr])
                p_tr = fuse.predict_proba(meta_tr)[:, 1]
                p_te = fuse.predict_proba(meta_te)[:, 1]
            prob[te] = p_te
            thr = tune_threshold(y[tr], p_tr) if tune else 0.5
            pred[te] = (p_te >= thr).astype(int)
        acc.append(accuracy_score(y, pred))
        f1.append(f1_score(y, pred))
        auc.append(roc_auc_score(y, prob))
    return np.mean(acc), np.mean(f1), np.mean(auc), np.std(auc)


def run_medsel(df_all, df, y, groups, cols, top_k, seeds, tune=False):
    """Chọn đặc trưng bằng độ nhạy với thuốc, thực hiện BÊN TRONG fold train."""
    acc, f1, auc = [], [], []
    for seed in seeds:
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        prob = np.zeros(len(y))
        pred = np.zeros(len(y), dtype=int)
        for tr, te in cv.split(df.index.to_numpy(), y, groups):
            sel = medication_sensitive_features(df_all, groups[tr], cols, top_k)
            X = df[sel].to_numpy(dtype=float)
            model = make_rf(); model.fit(X[tr], y[tr])
            prob[te] = model.predict_proba(X[te])[:, 1]
            thr = tune_threshold(y[tr], model.predict_proba(X[tr])[:, 1]) if tune else 0.5
            pred[te] = (prob[te] >= thr).astype(int)
        acc.append(accuracy_score(y, pred))
        f1.append(f1_score(y, pred))
        auc.append(roc_auc_score(y, prob))
    return np.mean(acc), np.mean(f1), np.mean(auc), np.std(auc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=0,
                    help="Seed bắt đầu. Bộ 40-59 chưa tham gia chọn cấu hình nào.")
    args = ap.parse_args()

    df_all = pd.read_csv(args.features)
    df = df_all[df_all.label.notna()].reset_index(drop=True)
    y = df.label.astype(int).to_numpy()
    groups = df.subject.to_numpy()

    P = [c for c in df.columns if c.startswith("pupil_")]
    G = [c for c in df.columns if c.startswith("gaze_")]
    B = [c for c in df.columns if c.startswith("behav_")]
    Pc = [c for c in P if c not in QC_COLS]
    Gc = [c for c in G if c not in QC_COLS]
    ALL, ALLc = P + G + B, Pc + Gc + B

    seeds = range(args.seed_start, args.seed_start + args.seeds)
    print(f"T1: n={len(y)} ({(y==0).sum()} Ctrl / {(y==1).sum()} ADHD), "
          f"{N_FOLDS}-fold GroupKFold theo subject, seed {seeds.start}-{seeds.stop-1}\n")
    hdr = f"{'Cấu hình':<46}{'ACC':>8}{'F1':>8}{'AUC':>17}"
    print(hdr); print("-" * len(hdr))

    tests = [
        ("Gộp phẳng 34 feat  (mốc hiện tại)", lambda: run_flat(df, y, groups, ALL, seeds)),
        ("  + hiệu chỉnh ngưỡng", lambda: run_flat(df, y, groups, ALL, seeds, tune=True)),
        ("Bỏ 2 biến chất lượng đo (32 feat)", lambda: run_flat(df, y, groups, ALLc, seeds)),
        ("  + hiệu chỉnh ngưỡng", lambda: run_flat(df, y, groups, ALLc, seeds, tune=True)),
        ("Chỉ Pupillometry Agent", lambda: run_flat(df, y, groups, Pc, seeds, tune=True)),
        ("Chỉ Oculomotor Agent", lambda: run_flat(df, y, groups, Gc, seeds, tune=True)),
        ("Chỉ Behavioral Agent", lambda: run_flat(df, y, groups, B, seeds, tune=True)),
        ("Chỉ tuổi", lambda: run_flat(df, y, groups, ["age"], seeds, tune=True)),
        ("Chỉ RT-CV (1 đặc trưng)", lambda: run_flat(df, y, groups, ["behav_rt_cv"], seeds, tune=True)),
        ("MAS-ADHD: phân vị + sum rule", lambda: run_stack(df, y, groups, [Pc, Gc, B], "rank", seeds, tune=True)),
        ("  bỏ Oculomotor Agent", lambda: run_stack(df, y, groups, [Pc, B], "rank", seeds, tune=True)),
        ("Stacking 3 agent - Board trung bình (xác suất thô)", lambda: run_stack(df, y, groups, [Pc, Gc, B], "mean", seeds)),
        ("Stacking 3 agent - Board học trọng số", lambda: run_stack(df, y, groups, [Pc, Gc, B], "lr", seeds)),
        ("  + hiệu chỉnh ngưỡng", lambda: run_stack(df, y, groups, [Pc, Gc, B], "lr", seeds, tune=True)),
        ("Stacking 2 agent (bỏ gaze) - học trọng số", lambda: run_stack(df, y, groups, [Pc, B], "lr", seeds)),
        ("Chọn feat theo độ nhạy thuốc, top-8", lambda: run_medsel(df_all, df, y, groups, ALLc, 8, seeds)),
        ("Chọn feat theo độ nhạy thuốc, top-12", lambda: run_medsel(df_all, df, y, groups, ALLc, 12, seeds)),
        ("  top-12 + hiệu chỉnh ngưỡng", lambda: run_medsel(df_all, df, y, groups, ALLc, 12, seeds, tune=True)),
    ]
    for name, fn in tests:
        a, f, u, sd = fn()
        print(f"{name:<46}{a:>8.3f}{f:>8.3f}{u:>11.3f} ±{sd:<5.3f}", flush=True)


if __name__ == "__main__":
    main()
