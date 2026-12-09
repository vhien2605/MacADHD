"""Trích đặc trưng cấp trial cho toàn bộ 67 phiên -> CSV (~10.700 hàng)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.loader import load_sessions
from core.trials import trial_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", default="../dataset/Pupil_dataset.mat")
    ap.add_argument("--out", default="data/processed/trials.csv")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    indices = list(range(args.limit)) if args.limit else None
    rows, t0 = [], time.time()
    for s in load_sessions(args.mat, indices):
        t1 = time.time()
        rs = trial_rows(s)
        rows.extend(rs)
        print(f"[{s.index+1:2d}] subject {s.subject:2d} {s.group:9s} {len(rs):3d} trial "
              f"{time.time()-t1:5.1f}s", flush=True)

    df = pd.DataFrame(rows)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nĐã lưu {len(df)} trial x {df.shape[1]} cột -> {out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
