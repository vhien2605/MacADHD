"""
Tiền xử lý toạ độ gaze và phát hiện sự kiện vận động mắt.

Hình học màn hình (từ bài A1): màn 1920x1080; lưới 4x4 đặt giữa màn hình,
tổng 200x200 px, mỗi ô 50x50 px, chấm đường kính 30 px.

Ngưỡng phát hiện fixation phải NHỎ hơn mặc định 25 px của et_label_app:
ở đây cả lưới chỉ rộng 200 px, nếu để 25 px thì mọi fixation trong lưới dính thành một.
"""

from __future__ import annotations

import numpy as np

SCREEN_W, SCREEN_H = 1920, 1080
CENTER_X, CENTER_Y = SCREEN_W / 2, SCREEN_H / 2
GRID_HALF = 100          # nửa cạnh lưới 200x200
CELL = 50                # cạnh một ô lưới
N_CELLS = 4

SACCADE_SPEED_PX_PER_MS = 0.3   # ~300 px/s
FIX_MAX_DISPERSION_PX = 12      # nhỏ hơn mặc định 25 px vì lưới chỉ 200 px
FIX_MIN_DURATION_MS = 60


def valid_mask(gaze: np.ndarray, pupil_valid: np.ndarray) -> np.ndarray:
    """Mẫu gaze dùng được: có toạ độ thật, trong màn hình, và không nằm trong chớp mắt.

    Mặt nạ chớp mắt đến từ tầng dữ liệu chung (pupil_valid) — Agent B không tự
    tính lại, để ranh giới giữa Agent A và B sạch (xem mục 2.1.1 của báo cáo).
    """
    x, y = gaze[0], gaze[1]
    on_screen = (x > 0) & (x < SCREEN_W) & (y > 0) & (y < SCREEN_H)
    return np.isfinite(x) & np.isfinite(y) & on_screen & pupil_valid


def estimate_task_center(
    gaze: np.ndarray, valid: np.ndarray, encoding_slices: list[slice]
) -> tuple[float, float]:
    """Ước lượng tâm vùng nhiệm vụ theo TỪNG PHIÊN, thay vì giả định tâm màn hình.

    Dữ liệu thực có lệch hiệu chuẩn đáng kể: trung vị gaze theo trục y rơi vào
    khoảng 690-810 px trong khi tâm màn hình là 540. Nếu cứ lấy (960, 540) làm
    gốc thì "tỉ lệ gaze ngoài lưới" chủ yếu đo lệch hiệu chuẩn chứ không đo
    mức rời nhiệm vụ — và lệch đó có thể khác nhau giữa hai nhóm.

    Trong giai đoạn encoding trẻ buộc phải nhìn vào lưới, nên trung vị gaze ở
    các cửa sổ này là ước lượng gốc hợp lý và bất biến với lệch hiệu chuẩn.
    """
    xs, ys = [], []
    for sl in encoding_slices:
        m = valid[sl]
        if m.sum() >= 200:
            xs.append(gaze[0, sl][m])
            ys.append(gaze[1, sl][m])
    if not xs:
        return CENTER_X, CENTER_Y
    return float(np.median(np.concatenate(xs))), float(np.median(np.concatenate(ys)))


def distance_to_center(gaze: np.ndarray, center: tuple[float, float]) -> np.ndarray:
    return np.hypot(gaze[0] - center[0], gaze[1] - center[1])


def off_grid(gaze: np.ndarray, center: tuple[float, float]) -> np.ndarray:
    """True khi gaze nằm ngoài lưới 4x4 — proxy cho rời vùng nhiệm vụ."""
    return (np.abs(gaze[0] - center[0]) > GRID_HALF) | (np.abs(gaze[1] - center[1]) > GRID_HALF)


def grid_cell(gaze: np.ndarray, center: tuple[float, float]) -> np.ndarray:
    """Chỉ số ô lưới 0..15 cho mỗi mẫu, -1 nếu ngoài lưới. Đây là 'AOI' của nhiệm vụ này."""
    col = np.floor((gaze[0] - (center[0] - GRID_HALF)) / CELL)
    row = np.floor((gaze[1] - (center[1] - GRID_HALF)) / CELL)
    inside = (col >= 0) & (col < N_CELLS) & (row >= 0) & (row < N_CELLS)
    return np.where(inside, row * N_CELLS + col, -1).astype(np.int16)


def sample_speed(gaze: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Tốc độ giữa hai mẫu liên tiếp (px/ms). NaN ở chỗ một trong hai mẫu hỏng."""
    dx = np.diff(gaze[0])
    dy = np.diff(gaze[1])
    both_valid = valid[:-1] & valid[1:]
    return np.where(both_valid, np.hypot(dx, dy), np.nan)


def detect_fixations(
    gaze: np.ndarray, valid: np.ndarray, start: int, stop: int
) -> list[tuple[int, int]]:
    """Fixation theo phương pháp dispersion trong [start, stop).

    Trả về [(start_idx, end_idx_exclusive), ...]. Thuật toán cùng họ với
    fixation_detection của et_label_app, nhưng ngưỡng phân tán chỉnh cho lưới 200 px.
    """
    fixations: list[tuple[int, int]] = []
    x, y = gaze[0], gaze[1]
    i = start
    while i < stop:
        if not valid[i]:
            i += 1
            continue
        # mở rộng cửa sổ với min/max tăng dần -> O(n) thay vì O(n^2)
        xmin = xmax = x[i]
        ymin = ymax = y[i]
        j = i + 1
        while j < stop and valid[j]:
            xmin, xmax = min(xmin, x[j]), max(xmax, x[j])
            ymin, ymax = min(ymin, y[j]), max(ymax, y[j])
            if (xmax - xmin) + (ymax - ymin) > FIX_MAX_DISPERSION_PX:
                break
            j += 1
        if (j - i) >= FIX_MIN_DURATION_MS:
            fixations.append((i, j))
        i = max(j, i + 1)
    return fixations
