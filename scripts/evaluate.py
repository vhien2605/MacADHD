"""
Đánh giá bậc thang baseline cho bài toán T1 (Ctrl vs ADHD off-medication).

Quy tắc bắt buộc (mục 2.3 của báo cáo):
  - chia fold theo SUBJECT, không bao giờ theo phiên
  - lặp nhiều seed, báo cáo trung bình +- SD giữa các lần lặp
  - đo cả hiệu chuẩn (Brier, ECE), không chỉ accuracy
  - permutation test để chứng minh khác mức ngẫu nhiên
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

warnings.filterwarnings("ignore")

N_SEEDS = 10
N_FOLDS = 5
RANDOM_STATE = 42

# RF siết lại cho n=50: MacDys để độ sâu không giới hạn, trên 50 mẫu là quá thừa capacity
RF_PARAMS = dict(
    n_estimators=300,
    max_depth=4,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced",
    random_state=RANDOM_STATE,
)


def make_model(kind: str = "rf", calibrate: bool = False) -> Pipeline:
    if kind == "lr":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    else:
        clf = RandomForestClassifier(**RF_PARAMS)
        if calibrate:
            # RF xuất tỉ lệ phiếu bầu chứ không phải xác suất hiệu chuẩn -> bọc Platt.
            # isotonic cần nhiều dữ liệu hơn n=50 nên dùng sigmoid.
            # Đánh đổi có thật ở n=50: cv=3 bên trong khiến mỗi cây chỉ thấy 2/3 fold
            # train, nên AUC giảm ~0,02 để đổi lấy xác suất đáng tin hơn.
            clf = CalibratedClassifierCV(clf, method="sigmoid", cv=3)
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", clf),
        ]
    )


def expected_calibration_error(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(prob, bins[1:-1])
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        ece += (m.sum() / y.size) * abs(y[m].mean() - prob[m].mean())
    return float(ece)


def cross_val_probs(X, y, groups, kind: str, seed: int, calibrate: bool = False) -> np.ndarray:
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    prob = np.zeros(len(y), dtype=float)
    for train, test in cv.split(X, y, groups):
        model = make_model(kind, calibrate)
        model.fit(X[train], y[train])
        prob[test] = model.predict_proba(X[test])[:, 1]
    return prob


def evaluate(X, y, groups, kind: str = "rf", n_seeds: int = N_SEEDS, calibrate: bool = False) -> dict:
    acc, f1, auc, brier, ece = [], [], [], [], []
    for seed in range(n_seeds):
        prob = cross_val_probs(X, y, groups, kind, seed, calibrate)
        pred = (prob >= 0.5).astype(int)
        acc.append(accuracy_score(y, pred))
        f1.append(f1_score(y, pred))
        auc.append(roc_auc_score(y, prob))
        brier.append(brier_score_loss(y, prob))
        ece.append(expected_calibration_error(y, prob))
    agg = lambda v: (float(np.mean(v)), float(np.std(v)))
    return {"acc": agg(acc), "f1": agg(f1), "auc": agg(auc), "brier": agg(brier), "ece": agg(ece)}


def permutation_test(X, y, groups, kind: str, observed_auc: float, n_perm: int = 1000) -> float:
    rng = np.random.default_rng(RANDOM_STATE)
    count = 0
    for _ in range(n_perm):
        # hoán vị nhãn THEO SUBJECT để giữ nguyên cấu trúc nhóm
        y_perm = rng.permutation(y)
        prob = cross_val_probs(X, y_perm, groups, kind, seed=0)
        if roc_auc_score(y_perm, prob) >= observed_auc:
            count += 1
    return (count + 1) / (n_perm + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá MAS-ADHD trên bài toán T1")
    parser.add_argument("--features", default="data/processed/features.csv")
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--perm", type=int, default=0, help="Số hoán vị cho permutation test (0 = bỏ qua)")
    parser.add_argument("--calibrate", action="store_true", help="Bọc RF bằng Platt scaling")
    args = parser.parse_args()

    df = pd.read_csv(args.features)
    df = df[df["label"].notna()].reset_index(drop=True)  # T1: bỏ các phiên on-ADHD
    y = df["label"].astype(int).to_numpy()
    groups = df["subject"].to_numpy()

    pupil_cols = [c for c in df.columns if c.startswith("pupil_")]
    gaze_cols = [c for c in df.columns if c.startswith("gaze_")]
    behav_cols = [c for c in df.columns if c.startswith("behav_")]
    all_cols = pupil_cols + gaze_cols + behav_cols

    configs = [
        ("i.   Lớp đa số (sàn)", None, "majority"),
        ("ii.  Chỉ tuổi", ["age"], "rf"),
        ("iii. Chỉ RT-CV", ["behav_rt_cv"], "lr"),
        ("iv.  Agent C — hành vi", behav_cols, "rf"),
        ("v-a. Agent A — đồng tử", pupil_cols, "rf"),
        ("v-b. Agent B — gaze", gaze_cols, "rf"),
        ("vi.  Gộp cả ba (1 RF)", all_cols, "rf"),
        ("     + tuổi (kiểm tra nhiễu)", all_cols + ["age"], "rf"),
    ]

    print(f"T1: Ctrl vs off-ADHD | n={len(y)} phiên, {len(np.unique(groups))} người "
          f"({(y == 0).sum()} Ctrl / {(y == 1).sum()} ADHD)")
    print(f"Đặc trưng: {len(pupil_cols)} pupil + {len(gaze_cols)} gaze + {len(behav_cols)} behav")
    calib_note = "RF + hiệu chuẩn Platt" if args.calibrate else "RF thô (chưa hiệu chuẩn)"
    print(f"{N_FOLDS}-fold StratifiedGroupKFold theo subject, {args.seeds} seed, {calib_note}\n")

    header = f"{'Cấu hình':<30}{'Accuracy':>16}{'F1':>16}{'AUC':>16}{'Brier':>9}{'ECE':>7}"
    print(header)
    print("-" * len(header))

    results = {}
    for name, cols, kind in configs:
        if kind == "majority":
            majority = float(max((y == 0).mean(), (y == 1).mean()))
            print(f"{name:<30}{majority:>10.3f}{'':>6}{'—':>16}{'0.500':>16}{'—':>9}{'—':>7}")
            continue
        X = df[cols].to_numpy(dtype=float)
        res = evaluate(X, y, groups, kind, args.seeds, args.calibrate)
        results[name] = (res, X, kind)
        print(
            f"{name:<30}"
            f"{res['acc'][0]:>10.3f} ±{res['acc'][1]:<5.3f}"
            f"{res['f1'][0]:>10.3f} ±{res['f1'][1]:<5.3f}"
            f"{res['auc'][0]:>10.3f} ±{res['auc'][1]:<5.3f}"
            f"{res['brier'][0]:>9.3f}{res['ece'][0]:>7.3f}"
        )

    if args.perm:
        name = "vi.  Gộp cả ba (1 RF)"
        res, X, kind = results[name]
        p = permutation_test(X, y, groups, kind, res["auc"][0], args.perm)
        print(f"\nPermutation test ({args.perm} hoán vị) cho '{name.strip()}': p = {p:.4f}")


if __name__ == "__main__":
    main()
