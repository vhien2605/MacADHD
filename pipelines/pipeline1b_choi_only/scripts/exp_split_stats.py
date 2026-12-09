"""
Thống kê cách chia dữ liệu — phần "seed được chia thế nào" của báo cáo.

Làm rõ một điểm hay bị hiểu nhầm: MỘT SEED KHÔNG PHẢI MỘT TẬP DỮ LIỆU KHÁC.
Mỗi seed là một cách xáo 50 trẻ vào 5 bucket. Xoay hết 5 bucket thì cả 50 trẻ
đều đã được chấm đúng một lần, bởi một hệ chưa từng thấy trẻ đó. Vậy mỗi seed
cho một điểm đo trên đủ n=50; 20 seed cho 20 điểm đo để lấy trung bình ± SD.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts._bench import load_features  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--buckets", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="outputs/exp_split")
    args = ap.parse_args()

    raw = pd.read_csv(args.features)
    df, y, groups = load_features(args.features)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))

    print("=== Tầng dữ liệu ===")
    print(f"Phiên ghi trong Pupil_dataset.mat : {len(raw)}")
    print(f"  Ctrl                            : {(raw.group == 'Ctrl').sum()}")
    print(f"  ADHD off-medication             : {(raw.group == 'off-ADHD').sum()}")
    print(f"  ADHD on-medication (KHÔNG dùng) : {(raw.group == 'on-ADHD').sum()}")
    print(f"Trẻ dùng cho bài toán T1          : {len(df)}  "
          f"({(y == 0).sum()} Ctrl / {(y == 1).sum()} ADHD)")
    print(f"Mỗi trẻ đúng 1 hàng đặc trưng, mỗi hàng tổng hợp từ 160 trial")
    print(f"Tuổi: {df.age.mean():.1f} ± {df.age.std():.1f} (từ {df.age.min():.0f} "
          f"đến {df.age.max():.0f})")
    print(f"Số cột đặc trưng đưa vào mô hình  : "
          f"{len([c for c in df.columns if c.split('_')[0] in ('pupil','gaze','behav')]) - 2}")

    rows, sizes = [], []
    for seed in seeds:
        cv = StratifiedGroupKFold(args.buckets, shuffle=True, random_state=seed)
        n_test_total = 0
        for k, (tr, te) in enumerate(cv.split(df.index.to_numpy(), y, groups), start=1):
            n_test_total += len(te)
            rows.append({
                "seed": seed, "bucket": k,
                "n_train": len(tr), "n_test": len(te),
                "test_ctrl": int((y[te] == 0).sum()), "test_adhd": int((y[te] == 1).sum()),
                "train_ctrl": int((y[tr] == 0).sum()), "train_adhd": int((y[tr] == 1).sum()),
                "test_adhd_frac": float((y[te] == 1).mean()),
            })
            sizes.append(len(te))
        assert n_test_total == len(df), "mỗi trẻ phải được chấm đúng một lần trong một seed"

    split = pd.DataFrame(rows)
    print(f"\n=== Chia bucket: StratifiedGroupKFold(5, shuffle=True, random_state=seed) ===")
    print(f"Phân tầng theo NHÃN, nhóm theo SUBJECT — không phiên nào của một trẻ "
          f"nằm cả hai bên")
    print(f"\n{'':<20}{'nhỏ nhất':>12}{'trung bình':>14}{'lớn nhất':>12}")
    print("-" * 58)
    for col, name in [("n_train", "Trẻ để huấn luyện"), ("n_test", "Trẻ để chấm"),
                      ("test_ctrl", "  trong đó Ctrl"), ("test_adhd", "  trong đó ADHD")]:
        print(f"{name:<20}{split[col].min():>12d}{split[col].mean():>14.1f}{split[col].max():>12d}")
    print(f"\nTỉ lệ ADHD trong bucket chấm: {split.test_adhd_frac.min():.2f} – "
          f"{split.test_adhd_frac.max():.2f} (toàn bộ: {(y == 1).mean():.2f})")

    print(f"\n=== Mỗi seed đánh giá bao nhiêu mẫu ===")
    print(f"1 seed  = {args.buckets} bucket xoay vòng = {len(df)} trẻ được chấm "
          f"(mỗi trẻ đúng 1 lần, bởi hệ chưa thấy trẻ đó)")
    print(f"{len(seeds)} seed = {len(seeds) * len(df)} lượt chấm, "
          f"{len(seeds)} điểm đo accuracy/F1/AUC để lấy trung bình ± SD")
    print(f"Số lần huấn luyện specialist mỗi seed: {args.buckets} bucket x 3 kênh x "
          f"6 lần fit (5 fold trong + 1 toàn train) = {args.buckets * 3 * 6}")

    print(f"\n=== Ba bộ seed và vai trò (giao thức chống chọn lọc) ===")
    print(f"{'Bộ seed':<12}{'Số seed':>9}{'Lượt chấm':>12}  Vai trò")
    print("-" * 74)
    for rng, role in [("0–9", "dùng để CHỌN cấu hình (5 quyết định thiết kế)"),
                      ("10–39", "kiểm chứng, có tham gia chốt luật sum/max"),
                      ("40–59", "CHƯA dùng cho bất kỳ quyết định nào → báo cáo")]:
        a, b = rng.replace("–", "-").split("-")
        n = int(b) - int(a) + 1
        print(f"{rng:<12}{n:>9d}{n * len(df):>12d}  {role}")

    # số lần mỗi cặp trẻ rơi cùng bucket — kiểm tra 20 seed có thật sự xáo khác nhau
    pair = Counter()
    for seed in seeds:
        cv = StratifiedGroupKFold(args.buckets, shuffle=True, random_state=seed)
        for _, te in cv.split(df.index.to_numpy(), y, groups):
            for i in range(len(te)):
                for j in range(i + 1, len(te)):
                    pair[(te[i], te[j])] += 1
    counts = np.array(list(pair.values()))
    print(f"\nKiểm tra 20 seed xáo thật sự khác nhau: một cặp trẻ rơi chung bucket "
          f"{counts.mean():.1f} lần trung bình (từ {counts.min()} đến {counts.max()} "
          f"trên {len(seeds)} seed; nếu chia y hệt nhau thì mọi cặp đều 0 hoặc {len(seeds)})")

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    split.to_csv(out_dir / "splits.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps({
        "n_sessions": int(len(raw)), "n_subjects_T1": int(len(df)),
        "n_ctrl": int((y == 0).sum()), "n_adhd": int((y == 1).sum()),
        "n_onmed_excluded": int((raw.group == "on-ADHD").sum()),
        "age_mean": float(df.age.mean()), "age_sd": float(df.age.std()),
        "buckets": args.buckets, "seeds": seeds,
        "n_test_per_bucket": [int(split.n_test.min()), int(split.n_test.max())],
        "n_train_per_bucket": [int(split.n_train.min()), int(split.n_train.max())],
        "evaluations_per_seed": int(len(df)),
        "evaluations_total": int(len(seeds) * len(df)),
        "test_adhd_frac": [float(split.test_adhd_frac.min()), float(split.test_adhd_frac.max())],
    }, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nĐã ghi: {out_dir}")


if __name__ == "__main__":
    main()
