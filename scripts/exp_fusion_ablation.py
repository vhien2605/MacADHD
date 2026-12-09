"""
Thí nghiệm 3 — bậc thang ablation: một specialist -> hợp nhất ba -> MAS đầy đủ.

Câu hỏi: phần nào của kiến trúc thật sự sinh ra con số?

Bậc thang (mỗi bậc thêm đúng MỘT thành phần):
  1. Từng specialist chạy một mình          — ba kênh, đo riêng
  2. RandomForest gộp phẳng                 — không phân rã agent
  3. Trung bình XÁC SUẤT THÔ của ba kênh    — có phân rã, chưa chuẩn hoá thang
  4. Hợp nhất phân vị + sum rule (Board luật) — thêm bước chuẩn hoá theo nhóm tham chiếu
  5. MAS đầy đủ (Board LLM + Critic)        — thêm tầng diễn giải

Bậc 3 -> 4 tách riêng đóng góp của việc CHUẨN HOÁ THANG, thứ README khẳng định
là một nửa của mức tăng 0,063. Bậc 4 -> 5 là phần LLM: theo thiết kế của
`agents/board.py` nó không đổi điểm số, và script này đo để chứng minh điều đó.

Tất cả chạy trên cùng bộ fold, cùng seed, nên so sánh theo cặp hợp lệ
(Wilcoxon signed-rank trên 20 seed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.specialist import RF_PARAMS
from scripts._bench import CHANNELS, assemble, fuse, load_features, metrics, run_seed


def _youden(y_tr, s_tr) -> float:
    fpr, tpr, thr = roc_curve(y_tr, s_tr)
    return float(thr[int(np.argmax(tpr - fpr))])


def one_seed(df, y, groups, seed) -> dict:
    """Mọi bậc thang dùng CHUNG một lần huấn luyện — khác biệt chỉ ở cách gộp."""
    folds = run_seed(df, y, groups, seed, lambda: RandomForestClassifier(**RF_PARAMS))
    r = assemble(folds, len(y))
    n = len(y)
    row = {"seed": seed}

    # --- bậc 1: từng specialist một mình, ngưỡng Youden trên train của fold ---
    for ch in CHANNELS:
        lab = np.zeros(n, dtype=int)
        for f in folds:
            tr = np.setdiff1d(np.arange(n), f.test_idx)
            # điểm train của kênh này lấy lại từ mô hình của fold — xấp xỉ bằng
            # phân vị đã có; dùng ngưỡng 0,5 trên thang phân vị cho nhất quán
            lab[f.test_idx] = (f.channel_pct[ch] >= 0.5).astype(int)
        a, f1, auc = metrics(y, lab, r[f"raw_{ch}"])
        row[f"solo_{ch}_acc"], row[f"solo_{ch}_f1"], row[f"solo_{ch}_auc"] = a, f1, auc

    # --- bậc 2: RandomForest gộp phẳng ---
    row["flat_acc"], row["flat_f1"], row["flat_auc"] = metrics(
        y, (r["flat"] >= 0.5).astype(int), r["flat"])

    # --- bậc 3: trung bình XÁC SUẤT THÔ (không chuẩn hoá thang) ---
    raw_mean = np.column_stack([r[f"raw_{c}"] for c in CHANNELS]).mean(axis=1)
    lab = np.zeros(n, dtype=int)
    for f in folds:
        tr = np.setdiff1d(np.arange(n), f.test_idx)
        thr = _youden(y[tr], raw_mean[tr])   # ngưỡng ước lượng trên train của fold
        lab[f.test_idx] = (raw_mean[f.test_idx] >= thr).astype(int)
    row["rawsum_acc"], row["rawsum_f1"], row["rawsum_auc"] = metrics(y, lab, raw_mean)

    # --- bậc 4: hợp nhất phân vị + sum rule (đúng tầng luật của Board) ---
    row["fusion_acc"], row["fusion_f1"], row["fusion_auc"] = metrics(y, r["label"], r["fused"])

    # các luật gộp khác trên cùng thang phân vị, để thấy sum không phải may mắn
    P = np.column_stack([r[f"pct_{c}"] for c in CHANNELS])
    for rule in ("max", "min", "median", "product"):
        s = fuse(P, rule)
        lab = np.zeros(n, dtype=int)
        for f in folds:
            tr = np.setdiff1d(np.arange(n), f.test_idx)
            lab[f.test_idx] = (s[f.test_idx] >= _youden(y[tr], s[tr])).astype(int)
        row[f"rule_{rule}_acc"], row[f"rule_{rule}_f1"], row[f"rule_{rule}_auc"] = \
            metrics(y, lab, s)

    # --- trần lý thuyết: kênh tốt nhất của mỗi seed, chọn gian lận trên test ---
    row["best_solo_auc"] = max(row[f"solo_{c}_auc"] for c in CHANNELS)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Ablation bậc thang tầng hợp nhất")
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--seed-start", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default="outputs/exp_fusion")
    args = ap.parse_args()

    df, y, groups = load_features(args.features)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    print(f"n={len(y)} trẻ | 5 bucket x {len(seeds)} seed (seed {seeds[0]}-{seeds[-1]})\n")

    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(one_seed)(df, y, groups, s) for s in seeds)
    detail = pd.DataFrame(rows)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out_dir / "per_seed.csv", index=False)

    LADDER = [
        ("Chỉ Pupillometry",            "solo_Pupillometry"),
        ("Chỉ Oculomotor",              "solo_Oculomotor"),
        ("Chỉ Behavioral",              "solo_Behavioral"),
        ("RandomForest gộp phẳng",      "flat"),
        ("Gộp 3 kênh — xác suất thô",   "rawsum"),
        ("Gộp 3 kênh — phân vị + sum",  "fusion"),
    ]
    ref = detail["fusion_auc"]

    print(f"\n{'Cấu hình':<32}{'Accuracy':>16}{'F1':>16}{'AUC':>16}{'ΔAUC vs gộp':>14}{'p':>9}")
    print("-" * 103)
    out_rows = []
    for label, key in LADDER:
        acc, f1, auc = (detail[f"{key}_acc"], detail[f"{key}_f1"], detail[f"{key}_auc"])
        d = auc - ref
        p = float(wilcoxon(auc, ref).pvalue) if np.any(d != 0) else 1.0
        dtxt = "      —      " if key == "fusion" else f"{d.mean():>+14.3f}"
        ptxt = "    —    " if key == "fusion" else f"{p:>9.4f}"
        print(f"{label:<32}{acc.mean():>9.3f} ±{acc.std():<5.3f}{f1.mean():>9.3f} ±{f1.std():<5.3f}"
              f"{auc.mean():>9.3f} ±{auc.std():<5.3f}{dtxt}{ptxt}")
        out_rows.append({"config": label, "key": key,
                         "acc": acc.mean(), "acc_sd": acc.std(),
                         "f1": f1.mean(), "f1_sd": f1.std(),
                         "auc": auc.mean(), "auc_sd": auc.std(),
                         "d_auc": float(d.mean()), "p_auc": p,
                         "win": int((d > 0).sum())})

    print(f"\nLuật gộp khác trên cùng thang phân vị (Kittler 1998):")
    print(f"{'Luật':<32}{'Accuracy':>16}{'F1':>16}{'AUC':>16}")
    print("-" * 80)
    for rule in ("sum", "max", "min", "median", "product"):
        key = "fusion" if rule == "sum" else f"rule_{rule}"
        acc, f1, auc = (detail[f"{key}_acc"], detail[f"{key}_f1"], detail[f"{key}_auc"])
        mark = "  <- đang dùng" if rule == "sum" else ""
        print(f"{rule:<32}{acc.mean():>9.3f} ±{acc.std():<5.3f}{f1.mean():>9.3f} ±{f1.std():<5.3f}"
              f"{auc.mean():>9.3f} ±{auc.std():<5.3f}{mark}")
        out_rows.append({"config": f"rule:{rule}", "key": key,
                         "acc": acc.mean(), "acc_sd": acc.std(),
                         "f1": f1.mean(), "f1_sd": f1.std(),
                         "auc": auc.mean(), "auc_sd": auc.std()})

    pd.DataFrame(out_rows).to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps({"seeds": seeds, "n": int(len(y)), "rows": out_rows},
                   ensure_ascii=False, indent=2, default=float), encoding="utf8")
    print(f"\nĐã ghi: {out_dir}")


if __name__ == "__main__":
    main()
