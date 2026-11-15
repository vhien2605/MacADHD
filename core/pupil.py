"""
Tiền xử lý đường kính đồng tử theo quy chuẩn Kret & Sjak-Shie (2019) và Mathôt (2018).

Không được đưa tín hiệu thô vào model. Trình tự:
  1. đánh dấu mẫu không hợp lệ (Diameter == 0 là quy ước mất dữ liệu của bộ này)
  2. loại mẫu có tốc độ giãn phi sinh lý (ngưỡng MAD)
  3. mở rộng cửa sổ loại bỏ quanh mỗi chớp mắt — đồng tử đã méo TRƯỚC khi mí mắt che
  4. nội suy tuyến tính trên khoảng trống ngắn; khoảng trống dài giữ NaN
  5. lọc thông thấp
  6. hiệu chỉnh baseline bằng PHÉP TRỪ (không phải phép chia) — Mathôt 2018

Lưu ý sinh lý: đồng tử có độ trễ đáp ứng ~220 ms. Mọi "hiệu ứng" nhanh hơn thế là artifact.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

SAMPLE_RATE_HZ = 1000
BLINK_PAD_MS = 100          # đệm hai phía một đoạn chớp mắt thật
SHORT_DROPOUT_PAD_MS = 10   # đệm cho dropout ngắn (nhiễu tracker, không phải chớp mắt)
MAX_INTERP_GAP_MS = 500     # khoảng trống dài hơn thì không nội suy
LOWPASS_HZ = 4.0
SPEED_MAD_FACTOR = 16.0     # ngưỡng tốc độ giãn, theo Kret & Sjak-Shie
MIN_BLINK_MS = 50           # đoạn mất dữ liệu ngắn hơn coi là nhiễu, không phải chớp mắt


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Các đoạn liên tiếp True trong mask, trả về [(start, end_exclusive), ...]."""
    if not mask.any():
        return []
    diff = np.diff(mask.astype(np.int8))
    starts = list(np.where(diff == 1)[0] + 1)
    ends = list(np.where(diff == -1)[0] + 1)
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(mask.size)
    return list(zip(starts, ends))


def _dilation_speed_outliers(signal: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Đánh dấu mẫu có tốc độ thay đổi phi sinh lý (MAD-based, Kret & Sjak-Shie)."""
    out = np.zeros_like(valid)
    x = np.where(valid, signal, np.nan)
    fwd = np.abs(np.r_[np.nan, np.diff(x)])
    bwd = np.abs(np.r_[np.diff(x), np.nan])
    speed = np.nanmax(np.vstack([fwd, bwd]), axis=0)

    finite = speed[np.isfinite(speed)]
    if finite.size < 100:
        return out
    median = np.median(finite)
    mad = np.median(np.abs(finite - median))
    if mad <= 0:
        return out
    out[speed > median + SPEED_MAD_FACTOR * mad] = True
    return out


def detect_blinks(diameter: np.ndarray) -> list[tuple[int, int]]:
    """Các đoạn chớp mắt (mất dữ liệu đủ dài). Dùng cho sEBR và cho mặt nạ gaze."""
    invalid = ~np.isfinite(diameter) | (diameter <= 0)
    return [(s, e) for s, e in _runs(invalid) if (e - s) >= MIN_BLINK_MS]


def preprocess(diameter: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (tín hiệu đã làm sạch, mặt nạ hợp lệ).

    Mẫu không khôi phục được mang giá trị NaN — mọi phép tính sau phải dùng nan-aware.
    """
    signal = diameter.astype(np.float64, copy=True)
    n = signal.size

    valid = np.isfinite(signal) & (signal > 0)
    valid &= ~_dilation_speed_outliers(signal, valid)

    # Mở rộng cửa sổ quanh mỗi đoạn mất dữ liệu.
    # Chỉ chớp mắt thật mới cần đệm rộng (đồng tử méo trước khi mí che); đệm rộng
    # cho cả dropout 1 mẫu sẽ ăn mất 30-50% dữ liệu mà không có lý do sinh lý nào.
    for start, end in _runs(~valid):
        pad = BLINK_PAD_MS if (end - start) >= MIN_BLINK_MS else SHORT_DROPOUT_PAD_MS
        valid[max(0, start - pad) : min(n, end + pad)] = False

    if valid.sum() < 0.05 * n:  # phiên hỏng nặng — không cứu được
        return np.full(n, np.nan), valid

    clean = np.where(valid, signal, np.nan)

    # nội suy tuyến tính trên toàn bộ khoảng trống (cần cho bước lọc)...
    idx = np.arange(n)
    filled = np.interp(idx, idx[valid], clean[valid])

    b, a = butter(3, LOWPASS_HZ / (SAMPLE_RATE_HZ / 2), btype="low")
    filtered = filtfilt(b, a, filled)

    # ...rồi trả lại NaN cho các khoảng trống quá dài để không bịa dữ liệu
    out = filtered.copy()
    for start, end in _runs(~valid):
        if (end - start) > MAX_INTERP_GAP_MS:
            out[start:end] = np.nan

    return out, valid


def baseline_correct(segment: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """Hiệu chỉnh baseline bằng phép trừ (Mathôt 2018). NaN nếu baseline không tin được."""
    if baseline.size == 0 or not np.isfinite(baseline).any():
        return np.full_like(segment, np.nan)
    return segment - np.nanmean(baseline)
