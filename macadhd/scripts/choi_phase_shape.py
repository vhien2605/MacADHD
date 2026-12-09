"""
Bảng đặc trưng HÌNH DẠNG đường cong đồng tử theo pha cho từng trẻ (data/processed/pupil_phase_shape.csv), tính trên
CHÍNH đầu vào của mạng Choi (choi_trials.npz, z theo trial) bằng scripts/choi_shape_explain.phase_features. Giá trị cấp
trẻ = trung vị qua trial; thêm trung vị của hai nửa trial (lượt chẵn / lẻ theo thứ tự) để kiểm tra độ ổn định.
agents/specialist.seq_phase_findings dùng bảng này để nêu lý do theo hình dạng ở các pha đã được xác nhận bằng cả
tương quan với Φ lẫn can thiệp (outputs/choi_explain_v6/shape/).

    .venv/bin/python scripts/choi_phase_shape.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.choi_shape_explain import phase_features  # noqa: E402


def main() -> None:
    T = np.load("data/processed/choi_trials.npz")
    meta = pd.read_csv("data/processed/choi_trials_meta.csv")
    f = phase_features(T["X"])
    f["subject"] = meta.subject.to_numpy()
    half = f.groupby("subject").cumcount() % 2
    cols = [c for c in f if c != "subject"]
    out = f.groupby("subject")[cols].median()
    for h in (0, 1):
        out = out.join(f[half == h].groupby("subject")[cols].median().add_suffix(f"__h{h}"))
    out.to_csv("data/processed/pupil_phase_shape.csv")
    print(len(out), "trẻ ->", "data/processed/pupil_phase_shape.csv")


if __name__ == "__main__":
    main()
