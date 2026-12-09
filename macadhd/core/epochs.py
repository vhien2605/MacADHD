"""
Phân đoạn trial và cửa sổ thời gian.

Mốc thời gian đo trực tiếp từ cột Events trên toàn bộ 67 phiên:
    0      mảng chấm 1   (mã 1 nếu load=1, mã 2 nếu load=2)
    1300   mảng chấm 2
    2600   mảng chấm 3
    3350   hết encoding -> delay
    3900   distractor    (mã 3..6)
    4400   hết distractor
    4950   probe         (mã 7)
    6450   feedback      (mã 8); bấm nút = mã 9/10 nằm trong cửa sổ probe
    8017   trial kế tiếp
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

# (start, end) tính bằng ms kể từ mốc mảng chấm đầu tiên
WINDOWS: Dict[str, Tuple[int, int]] = {
    "baseline": (-500, 0),
    "encoding": (0, 3350),
    "delay": (3350, 3900),
    "distractor": (3900, 4400),
    "probe": (4950, 6450),
}

TRIAL_PERIOD_MS = 8017
MEMORANDA_CODES = (1, 2)
MIN_TRIAL_GAP_MS = 2000  # khoảng cách tối thiểu giữa hai trial để tách nhóm


def find_trial_onsets(events: np.ndarray) -> np.ndarray:
    """Chỉ số mẫu của mảng chấm đầu tiên mỗi trial.

    Mỗi trial có 3 sự kiện memoranda cách nhau 1300 ms; ta lấy sự kiện đầu tiên
    của từng cụm bằng cách cắt ở khoảng trống > MIN_TRIAL_GAP_MS.
    """
    idx = np.where(np.isin(events, MEMORANDA_CODES))[0]
    if idx.size == 0:
        return idx
    is_new_trial = np.r_[True, np.diff(idx) > MIN_TRIAL_GAP_MS]
    return idx[is_new_trial]


def window_slice(onset: int, window: str, n_samples: int) -> slice | None:
    """Lát cắt mẫu cho một cửa sổ, hoặc None nếu tràn ra ngoài bản ghi."""
    start_ms, end_ms = WINDOWS[window]
    start, end = onset + start_ms, onset + end_ms
    if start < 0 or end > n_samples:
        return None
    return slice(start, end)
