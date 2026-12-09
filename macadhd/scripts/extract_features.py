"""Trích đặc trưng cấp phiên cho toàn bộ 67 phiên -> CSV."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.features import extract_all
from core.loader import load_sessions


def main() -> None:
    parser = argparse.ArgumentParser(description="Trích đặc trưng MAS-ADHD từ Pupil_dataset.mat")
    parser.add_argument("--mat", required=True, help="Đường dẫn Pupil_dataset.mat")
    parser.add_argument("--out", default="data/processed/features.csv")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ xử lý N phiên đầu (để thử nhanh)")
    args = parser.parse_args()

    indices = list(range(args.limit)) if args.limit else None
    rows = []
    t0 = time.time()

    for session in load_sessions(args.mat, indices):
        t1 = time.time()
        rows.append(extract_all(session))
        print(
            f"[{session.index + 1:2d}] subject {session.subject:2d} {session.group:9s} "
            f"{session.diameter.size / 1e6:.2f}M mẫu  {time.time() - t1:5.1f}s",
            flush=True,
        )

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"\nĐã lưu {len(df)} phiên x {df.shape[1]} cột -> {out}  ({time.time() - t0:.0f}s)")
    missing = df.isna().sum()
    if missing.any():
        print("\nCột có giá trị thiếu:")
        for col, count in missing[missing > 0].items():
            print(f"  {col:32s} {count}")


if __name__ == "__main__":
    main()
