"""
Thí nghiệm 1 — thay bộ phân lớp bên trong Specialist Agent.

Câu hỏi: RandomForest có phải lựa chọn đúng cho lõi của Specialist Agent không,
hay chỉ là thứ kế thừa từ MacDys mà chưa ai kiểm lại?

Mỗi thuật toán được đặt vào ĐÚNG vị trí của RF: ba specialist, cùng bộ tiền xử
lý, cùng cách dựng nhóm tham chiếu out-of-fold, cùng sum rule trên thang phân
vị, cùng ngưỡng Youden ước lượng trên train. Chỉ `clf` đổi.

Đồng thời đo baseline gộp phẳng của chính thuật toán đó, để tách được hai câu
hỏi khác nhau:
  - thuật toán nào mạnh nhất trên dữ liệu này (cột "gộp phẳng")
  - việc phân rã thành ba agent có lợi cho thuật toán nào (cột "Δ MAS - phẳng")

Chạy trên seed 40-59 — bộ seed CHƯA tham gia bất kỳ quyết định thiết kế nào.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

from scripts._bench import CHANNELS, assemble, load_features, metrics, run_seed

SEED = 42

# Mỗi thuật toán được siết capacity cho n=50 theo cùng một nguyên tắc như RF:
# thà thiên lệch cao còn hơn phương sai cao. Không tinh chỉnh siêu tham số trên
# tập đánh giá — đó chính là cạm bẫy README đã ghi lại.
MODELS = {
    "RandomForest": lambda: RandomForestClassifier(
        n_estimators=300, max_depth=4, min_samples_leaf=5, max_features="sqrt",
        class_weight="balanced", random_state=SEED, n_jobs=1),
    "ExtraTrees": lambda: ExtraTreesClassifier(
        n_estimators=300, max_depth=4, min_samples_leaf=5, max_features="sqrt",
        class_weight="balanced", random_state=SEED, n_jobs=1),
    "GradientBoosting": lambda: GradientBoostingClassifier(
        n_estimators=150, max_depth=2, learning_rate=0.05,
        min_samples_leaf=5, subsample=0.8, random_state=SEED),
    "HistGradBoosting": lambda: HistGradientBoostingClassifier(
        max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=5,
        l2_regularization=1.0, random_state=SEED),
    "LogisticRegression": lambda: LogisticRegression(
        C=0.1, penalty="l2", max_iter=5000, class_weight="balanced", random_state=SEED),
    "ElasticNetLogit": lambda: LogisticRegression(
        C=0.1, penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=8000,
        class_weight="balanced", random_state=SEED),
    "SVM-RBF": lambda: SVC(
        C=1.0, gamma="scale", kernel="rbf", probability=True,
        class_weight="balanced", random_state=SEED),
    "LDA-shrinkage": lambda: LinearDiscriminantAnalysis(
        solver="lsqr", shrinkage="auto"),
    "kNN": lambda: KNeighborsClassifier(n_neighbors=7, weights="distance"),
    "GaussianNB": lambda: GaussianNB(),
    "MLP": lambda: MLPClassifier(
        hidden_layer_sizes=(16,), alpha=1.0, max_iter=3000,
        early_stopping=False, random_state=SEED),
}

# scale_pos_weight thay cho class_weight="balanced": 28 ADHD / 22 Ctrl.
# min_child_weight=1 là BẮT BUỘC ở cỡ mẫu này, không phải lựa chọn nới lỏng:
# tham số đó là tổng HESSIAN chứ không phải số mẫu, mà với logistic loss hessian
# mỗi mẫu là p(1-p) <= 0,25. Đặt 5 nghĩa là đòi >=20 mẫu hiệu dụng mỗi lá, trong
# khi fold trong chỉ có 32 mẫu -> không split nào hợp lệ, mọi cây thành stump và
# mô hình xuất đúng một hằng số (đo được: n_unique(predict_proba) = 1, AUC 0,451).
if XGBClassifier is not None:
    MODELS["XGBoost"] = lambda: XGBClassifier(
        n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=2.0, min_child_weight=1,
        scale_pos_weight=22 / 28, eval_metric="logloss",
        random_state=SEED, n_jobs=1, verbosity=0)
if LGBMClassifier is not None:
    MODELS["LightGBM"] = lambda: LGBMClassifier(
        n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
        min_child_samples=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=2.0, class_weight="balanced",
        random_state=SEED, n_jobs=1, verbose=-1)


def threshold_diagnostics(y, folds, fused) -> dict:
    """Tách "mô hình xếp hạng kém" khỏi "ngưỡng không chuyển được sang test".

    Một thuật toán có thể có AUC tốt mà accuracy tệ nếu phân bố điểm của nó trên
    tập test lệch so với trên tập train — khi đó ngưỡng Youden ước lượng trên
    train rơi sai chỗ. Ba con số dưới đây tách hai nguyên nhân:
      acc_youden  ngưỡng ước lượng trên train (con số dùng để báo cáo, trung thực)
      acc_half    ngưỡng cố định 0,5 trên thang phân vị (không ước lượng gì)
      acc_oracle  ngưỡng tốt nhất chọn GIAN LẬN ngay trên test — trần trên
    acc_oracle - acc_youden lớn = lỗi nằm ở ngưỡng, không ở khả năng xếp hạng.
    """
    n = len(y)
    half = np.zeros(n, dtype=int)
    for f in folds:
        half[f.test_idx] = (f.fused >= 0.5).astype(int)
    best = max(accuracy_score(y, (fused >= t).astype(int))
               for t in np.unique(np.r_[fused, 0.0, 1.0]))
    return {"acc_half": accuracy_score(y, half), "acc_oracle": float(best)}


def one_seed(df, y, groups, seed, factory):
    folds = run_seed(df, y, groups, seed, factory)
    r = assemble(folds, len(y))
    row = {"seed": seed}
    row["mas_acc"], row["mas_f1"], row["mas_auc"] = metrics(y, r["label"], r["fused"])
    row.update(threshold_diagnostics(y, folds, r["fused"]))
    flat_label = (r["flat"] >= 0.5).astype(int)
    row["flat_acc"], row["flat_f1"], row["flat_auc"] = metrics(y, flat_label, r["flat"])
    for ch in CHANNELS:
        row[f"auc_{ch}"] = float(roc_auc_score(y, r[f"raw_{ch}"]))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="So sánh thuật toán ML trong Specialist Agent")
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--seed-start", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", nargs="*", help="Chỉ chạy các thuật toán được nêu tên")
    ap.add_argument("--ref-csv", default="outputs/exp_ml/per_seed.csv",
                    help="Lấy mốc RandomForest từ lần chạy chính khi dùng --only")
    ap.add_argument("--out", default="outputs/exp_ml")
    args = ap.parse_args()

    df, y, groups = load_features(args.features)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    names = args.only or list(MODELS)

    print(f"n={len(y)} trẻ ({(y == 0).sum()} Ctrl / {(y == 1).sum()} ADHD) | "
          f"5 bucket x {len(seeds)} seed (seed {seeds[0]}-{seeds[-1]}) | {len(names)} thuật toán\n")

    all_rows = []
    for name in names:
        rows = Parallel(n_jobs=args.jobs)(
            delayed(one_seed)(df, y, groups, s, MODELS[name]) for s in seeds)
        for r in rows:
            r["model"] = name
        all_rows.extend(rows)
        m = pd.DataFrame(rows)
        print(f"{name:<20} MAS acc={m.mas_acc.mean():.3f} f1={m.mas_f1.mean():.3f} "
              f"auc={m.mas_auc.mean():.3f} | phẳng auc={m.flat_auc.mean():.3f}", flush=True)

    detail = pd.DataFrame(all_rows)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out_dir / "per_seed.csv", index=False)

    # ---- bảng tổng hợp, so sánh THEO CẶP trên cùng bộ fold với RandomForest ----
    # Khi chạy --only mà không kèm RandomForest thì mốc tham chiếu lấy từ lần
    # chạy chính. So theo cặp chỉ hợp lệ nếu ĐÚNG cùng bộ seed — kiểm tra rồi mới dùng.
    ref = detail[detail.model == "RandomForest"].set_index("seed").sort_index()
    if ref.empty and Path(args.ref_csv).exists():
        prev = pd.read_csv(args.ref_csv)
        ref = prev[prev.model == "RandomForest"].set_index("seed").sort_index()
        if list(ref.index) != seeds:
            print(f"  [!] {args.ref_csv} có seed {list(ref.index)} != {seeds}; "
                  f"bỏ phần so sánh theo cặp")
            ref = ref.iloc[0:0]
        else:
            print(f"  mốc RandomForest lấy từ {args.ref_csv}")
    summary = []
    for name in names:
        m = detail[detail.model == name].set_index("seed").sort_index()
        row = {"model": name}
        for k in ("mas_acc", "mas_f1", "mas_auc", "flat_acc", "flat_f1", "flat_auc",
                  "acc_half", "acc_oracle"):
            row[k] = m[k].mean()
            row[k + "_sd"] = m[k].std()
        for ch in CHANNELS:
            row[f"auc_{ch}"] = m[f"auc_{ch}"].mean()
        row["delta_mas_flat_auc"] = row["mas_auc"] - row["flat_auc"]
        if name != "RandomForest" and not ref.empty:
            for k in ("mas_acc", "mas_auc"):
                d = m[k].to_numpy() - ref[k].to_numpy()
                row[f"d_{k}"] = d.mean()
                row[f"win_{k}"] = int((d > 0).sum())
                row[f"p_{k}"] = (float(wilcoxon(m[k], ref[k]).pvalue)
                                 if np.any(d != 0) else 1.0)
        summary.append(row)
    summary = pd.DataFrame(summary).sort_values("mas_auc", ascending=False)
    summary.to_csv(out_dir / "summary.csv", index=False)

    print(f"\n{'Thuật toán':<20}{'MAS acc':>16}{'MAS F1':>16}{'MAS AUC':>16}"
          f"{'Phẳng AUC':>12}{'ΔAUC vs RF':>12}{'Thắng':>7}{'p':>9}")
    print("-" * 108)
    has_cmp = "d_mas_auc" in summary.columns
    for _, r in summary.iterrows():
        paired = has_cmp and r.model != "RandomForest" and pd.notna(r.get("d_mas_auc"))
        cmp = f"{r.d_mas_auc:>+12.3f}" if paired else "     —      "
        win = f"{int(r.win_mas_auc):>3d}/{len(seeds)}" if paired else "   —  "
        p = f"{r.p_mas_auc:>9.4f}" if paired else "    —    "
        print(f"{r.model:<20}{r.mas_acc:>9.3f} ±{r.mas_acc_sd:<5.3f}"
              f"{r.mas_f1:>9.3f} ±{r.mas_f1_sd:<5.3f}"
              f"{r.mas_auc:>9.3f} ±{r.mas_auc_sd:<5.3f}"
              f"{r.flat_auc:>12.3f}{cmp}{win:>7}{p}")

    print(f"\n{'Thuật toán':<20}{'acc@Youden(train)':>19}{'acc@0,5':>10}"
          f"{'acc@oracle(test)':>18}{'khoảng cách ngưỡng':>21}")
    print("-" * 88)
    for _, r in summary.iterrows():
        print(f"{r.model:<20}{r.mas_acc:>19.3f}{r.acc_half:>10.3f}{r.acc_oracle:>18.3f}"
              f"{r.acc_oracle - r.mas_acc:>+21.3f}")

    print(f"\n{'Thuật toán':<20}{'Pupillometry':>14}{'Oculomotor':>14}{'Behavioral':>14}"
          f"{'MAS AUC':>12}{'Δ MAS-phẳng':>14}")
    print("-" * 88)
    for _, r in summary.iterrows():
        print(f"{r.model:<20}{r.auc_Pupillometry:>14.3f}{r.auc_Oculomotor:>14.3f}"
              f"{r.auc_Behavioral:>14.3f}{r.mas_auc:>12.3f}{r.delta_mas_flat_auc:>+14.3f}")

    (out_dir / "summary.json").write_text(
        json.dumps({"seeds": seeds, "n": int(len(y)),
                    "rows": summary.to_dict(orient="records")},
                   ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nChi tiết: {out_dir / 'per_seed.csv'} · {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
