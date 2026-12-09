"""
T2 — kiểm chứng tính hợp lệ của đặc trưng bằng thiết kế within-subject.

Không phải bài toán phân loại. 17 trẻ ADHD làm nhiệm vụ hai lần, off- và
on-medication. Một đặc trưng ĐO ĐÚNG THỨ CẦN ĐO thì phải dịch chuyển về phía
nhóm chứng khi trẻ dùng thuốc. Đặc trưng nào không dịch chuyển thì hoặc là
nhiễu, hoặc đo một thứ khác.

Đây là phép kiểm mà MacDys không có — ETDD70 không có thiết kế lặp.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm chứng đặc trưng bằng hiệu ứng thuốc")
    parser.add_argument("--features", default="data/processed/features.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.features)
    off = df[df.group == "off-ADHD"].set_index("subject")
    on = df[df.group == "on-ADHD"].set_index("subject")
    ctrl = df[df.group == "Ctrl"]
    paired = sorted(set(off.index) & set(on.index))

    feature_cols = [c for c in df.columns if c.split("_")[0] in ("pupil", "gaze", "behav")]

    print(f"T2: {len(paired)} trẻ ADHD có cả hai phiên off/on medication\n")
    header = (
        f"{'Đặc trưng':<30}{'off-med':>11}{'on-med':>11}{'Ctrl':>11}"
        f"{'Δ(on-off)':>11}{'p':>8}{'  hướng'}"
    )
    print(header)
    print("-" * (len(header) + 14))

    rows = []
    for col in feature_cols:
        a = off.loc[paired, col].to_numpy(dtype=float)
        b = on.loc[paired, col].to_numpy(dtype=float)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 10:
            continue
        c_mean = float(np.nanmean(ctrl[col].to_numpy(dtype=float)))
        try:
            _, p = wilcoxon(a[m], b[m])
        except ValueError:
            p = np.nan
        delta = float(np.mean(b[m] - a[m]))

        # thuốc có kéo đặc trưng về phía nhóm chứng không?
        moves_toward_ctrl = abs(np.mean(b[m]) - c_mean) < abs(np.mean(a[m]) - c_mean)
        rows.append((col, np.mean(a[m]), np.mean(b[m]), c_mean, delta, p, moves_toward_ctrl))

    rows.sort(key=lambda r: (not r[6], r[5] if np.isfinite(r[5]) else 1.0))
    for col, a_m, b_m, c_m, delta, p, toward in rows:
        mark = "→ về phía Ctrl" if toward else "   xa Ctrl"
        star = " *" if np.isfinite(p) and p < 0.05 else ""
        print(f"{col:<30}{a_m:>11.3f}{b_m:>11.3f}{c_m:>11.3f}{delta:>11.3f}{p:>8.3f}  {mark}{star}")

    n_toward = sum(r[6] for r in rows)
    print(f"\n{n_toward}/{len(rows)} đặc trưng dịch về phía nhóm chứng khi dùng thuốc.")
    print("* = khác biệt có ý nghĩa (Wilcoxon signed-rank, p < 0,05), chưa hiệu chỉnh đa so sánh.")


if __name__ == "__main__":
    main()
