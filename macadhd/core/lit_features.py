"""
Đặc trưng tái hiện từ ba bài báo dùng CÙNG bộ dữ liệu Rojas-Líbano et al. (2019).

Mục đích: đo xem phương pháp của từng bài có cải thiện Specialist Agent hiện tại
không. Mỗi hàm bám sát phần Methods của bài, chỗ nào bài không nói rõ thì ghi chú
lựa chọn ở ngay chỗ đó.

  pupil_dk_*   Das & Khanna (2021), Sci Rep 11:16370
               mỗi trial 8000 ms -> nội suy spline bậc 3 -> trung bình trượt 16 ms
               (500 điểm) -> 22 đặc trưng tự định nghĩa (Table 1) + tsfresh;
               tính theo trial rồi lấy trung bình theo phiên.
  pupil_wav_*  Vimalajeewa et al. (2022), Sci Rep 12:21928
               mỗi block 20 trial là một tín hiệu, bỏ mẫu mất dữ liệu (không tiền
               xử lý) -> cửa sổ 1024 không chồng -> DWT Daubechies-6 -> phổ wavelet
               bằng DISTANCE VARIANCE -> độ dốc mỗi cửa sổ; trung bình 8 block.
  gaze_levy_*  Papanikolaou et al. (2024), Entropy 26:392
               gaze ở trial một chấm, lúc lưới có chấm hiển thị -> |Δr| -> số mũ
               Lévy α từ đuôi PDF (khoảng [M, 5,9M]) và từ (MF)DFA với α = 4/γ − 2.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pywt
from scipy.interpolate import CubicSpline

from core import gaze as G
from core.epochs import find_trial_onsets
from core.loader import Session

# =============================================================================
# Das & Khanna (2021)
# =============================================================================

DK_TRIAL_MS = 8000
DK_BIN_MS = 16                 # 8000 / 16 = 500 điểm mỗi trial
DK_MAX_MISSING = 0.8           # bỏ trial mất > 80% dữ liệu
# Bài đặt probe ở mốc 5000 ms. Mốc đo thật trong cột Events là 4950 ms
# (core/epochs.py) — dùng mốc thật, các cửa sổ P5000-7000 ... dời theo.
DK_PS_MS = 4950


def dk_trial_series(session: Session) -> List[np.ndarray]:
    """Chuỗi 500 điểm cho từng trial (đã nội suy + giảm mẫu), bỏ trial hỏng."""
    d = session.diameter
    out = []
    for onset in find_trial_onsets(session.events):
        seg = d[onset:onset + DK_TRIAL_MS].astype(np.float64)
        if seg.size < DK_TRIAL_MS:
            out.append(None)
            continue
        ok = np.isfinite(seg) & (seg > 0)
        if ok.mean() < 1 - DK_MAX_MISSING or ok.sum() < 4:
            out.append(None)
            continue
        t = np.arange(seg.size)
        if not ok.all():
            # spline bậc 3 qua mẫu hợp lệ; ngoài biên giữ giá trị biên gần nhất
            cs = CubicSpline(t[ok], seg[ok])
            seg = np.where(ok, seg, cs(t))
            first, last = t[ok][0], t[ok][-1]
            seg[:first] = seg[first]
            seg[last + 1:] = seg[last]
        out.append(seg.reshape(-1, DK_BIN_MS).mean(axis=1))
    return out


def _dk_velocity(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """V_i = (P_i - P_0) / (T_i - T_0) — công thức (1) của bài; V_0 lấy bằng V_1."""
    v = np.empty_like(p)
    v[1:] = (p[1:] - p[0]) / (t[1:] - t[0])
    v[0] = v[1] if v.size > 1 else 0.0
    return v


def _dk_accel(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A_i = (V_i - V_0) / (T_i - T_0) — công thức (2)."""
    a = np.empty_like(v)
    a[1:] = (v[1:] - v[0]) / (t[1:] - t[0])
    a[0] = a[1] if a.size > 1 else 0.0
    return a


def dk_custom_features(x: np.ndarray) -> Dict[str, float]:
    """22 đặc trưng của Table 1, trên chuỗi 500 điểm (mỗi điểm 16 ms)."""
    t = np.arange(x.size) * DK_BIN_MS + DK_BIN_MS / 2
    ps = int(DK_PS_MS // DK_BIN_MS)

    def win(a_ms, b_ms):
        return x[int(a_ms // DK_BIN_MS): int(b_ms // DK_BIN_MS)]

    before, t_b = x[:ps], t[:ps]
    after, t_a = x[ps:], t[ps:]
    v_b, v_a = _dk_velocity(before, t_b), _dk_velocity(after, t_a)
    av_b, av_a = np.cumsum(v_b), np.cumsum(v_a)
    post = slice(0, int(2000 // DK_BIN_MS))          # P5000-7000 tính từ probe
    acc = _dk_accel(v_a[post], t_a[post])
    sd = x.std()
    z = (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)

    f = {
        "max_ps_to_2000": win(DK_PS_MS, DK_PS_MS + 2000).max(),
        "max_0_to_ps": win(0, DK_PS_MS).max(),
        "min_ps1500_to_end": win(DK_PS_MS + 1500, DK_TRIAL_MS).min(),
        "mean_ps500_to_2000": win(DK_PS_MS + 500, DK_PS_MS + 2000).mean(),
        "std": sd,
        "kurtosis": float(np.mean(z ** 4) - 3.0),
        "skew": float(np.mean(z ** 3)),
        "median": float(np.median(x)),
        "mean": float(x.mean()),
        "mean_v_before": v_b.mean(),
        "mean_v_after": v_a.mean(),
        "max_v_before": v_b.max(),
        "max_v_after": v_a.max(),
        "max_av_before": av_b.max(),
        "max_av_after": av_a.max(),
    }
    # 16-19: bài liệt kê bốn hiệu số (17-19 có tên gần trùng nhau) — giữ đúng như in
    f["max_av_after_minus_before"] = f["max_av_after"] - f["max_av_before"]
    f["max_v_after_minus_max_av_before"] = f["max_v_after"] - f["max_av_before"]
    f["mean_v_after_minus_max_av_before"] = f["mean_v_after"] - f["max_av_before"]
    f["max_v_after_minus_max_v_before"] = f["max_v_after"] - f["max_v_before"]
    f["max_acc_ps_to_2000"] = acc.max()
    f["min_acc_ps_to_2000"] = acc.min()
    f["mean_acc_ps_to_2000"] = acc.mean()
    return {k: float(v) for k, v in f.items()}


# =============================================================================
# Vimalajeewa et al. (2022)
# =============================================================================

WAV_WINDOW = 1024
WAV_LEVELS = 5          # bài chọn 5 mức phân rã ở phần Results
WAV_FILTER = "db3"      # "Daubechies-6" theo quy ước WaveLab = bộ lọc 6 hệ số = db3 của pywt
WAV_TRIALS_PER_BLOCK = 20
WAV_MAX_WINDOWS = 160   # bài có 161 cửa sổ / tín hiệu 165 000 mẫu
WAV_MAX_MISSING = 0.8


def distance_variance(d: np.ndarray) -> float:
    """dVar²_n của Székely & Rizzo, tính đúng trong O(n log n) cho dữ liệu 1 chiều.

    dVar² = S1 + S2 − 2 S3 với a_ij = |d_i − d_j|:
      S1 = Σ a_ij² / n²,  S2 = (Σ a_ij)² / n⁴,  S3 = Σ_i (Σ_j a_ij)² / n³
    Bài dùng thuật toán nhanh của Chaudhuri & Hu (2019); với 1 chiều thì công thức
    tổng tiền tố dưới đây cho kết quả trùng khớp mà không cần ma trận n x n.
    """
    x = np.asarray(d, dtype=np.float64)
    n = x.size
    if n < 2:
        return np.nan
    order = np.argsort(x)
    xs = x[order]
    csum = np.cumsum(xs)
    total = csum[-1]
    i = np.arange(n)
    # Σ_j |x_i − x_j| cho phần tử thứ i sau khi sắp xếp
    row = xs * i - np.r_[0.0, csum[:-1]] + (total - csum) - xs * (n - 1 - i)
    s1 = (2 * n * np.sum(x ** 2) - 2 * total ** 2) / n ** 2
    s2 = row.sum() ** 2 / n ** 4
    s3 = np.sum(row ** 2) / n ** 3
    return float(s1 + s2 - 2 * s3)


def wavelet_slope(window: np.ndarray) -> float:
    """Độ dốc của phổ wavelet S(j) = log2 dVar(d_j) theo mức j."""
    coeffs = pywt.wavedec(window, WAV_FILTER, mode="periodization", level=WAV_LEVELS)
    details = coeffs[1:]                       # thô -> mịn
    J = int(np.log2(window.size))
    js = np.arange(J - WAV_LEVELS, J)          # mức của từng dải chi tiết
    s = np.array([distance_variance(c) for c in details])
    ok = np.isfinite(s) & (s > 0)
    if ok.sum() < 3:
        return np.nan
    return float(np.polyfit(js[ok], np.log2(s[ok]), 1)[0])


def wavelet_features(session: Session) -> Dict[str, float]:
    """Ma trận 8 block x k cửa sổ, trung bình theo block -> vector k độ dốc."""
    d = session.diameter
    onsets = find_trial_onsets(session.events)
    n = d.size
    slopes = []
    for b in range(0, len(onsets), WAV_TRIALS_PER_BLOCK):
        start = onsets[b]
        nxt = b + WAV_TRIALS_PER_BLOCK
        stop = onsets[nxt] if nxt < len(onsets) else min(n, onsets[-1] + 8017)
        seg = d[start:stop]
        ok = np.isfinite(seg) & (seg > 0)
        if ok.mean() < 1 - WAV_MAX_MISSING:
            continue
        seg = seg[ok]                          # "compacted by removing indices with missing data"
        k = min(seg.size // WAV_WINDOW, WAV_MAX_WINDOWS)
        row = np.full(WAV_MAX_WINDOWS, np.nan)
        for w in range(k):
            row[w] = wavelet_slope(seg[w * WAV_WINDOW:(w + 1) * WAV_WINDOW])
        slopes.append(row)
    if not slopes:
        mat = np.full((1, WAV_MAX_WINDOWS), np.nan)
    else:
        mat = np.vstack(slopes)
    with np.errstate(all="ignore"):
        avg = np.nanmean(mat, axis=0)
        overall = float(np.nanmean(mat))
    out = {f"pupil_wav_w{w:03d}": float(v) for w, v in enumerate(avg)}
    out["pupil_wav_slope_mean"] = overall
    out["pupil_wav_hurst"] = -(overall + 1) / 2 if np.isfinite(overall) else np.nan
    return out


# =============================================================================
# Papanikolaou et al. (2024)
# =============================================================================

# Lưới có chấm hiển thị 750 ms ở mỗi mảng, ba mảng cách nhau 1300 ms
LEVY_DOT_WINDOWS = ((0, 750), (1300, 2050), (2600, 3350))
LEVY_K = 5.9            # khoảng fit đuôi [M, k*M], k chọn để tối đa R² trong bài
LEVY_MIN_RUN = 100      # đoạn gaze liên tục tối thiểu (ms)
DFA_SCALES = np.unique(np.round(np.logspace(np.log10(8), np.log10(180), 12)).astype(int))


def _runs(mask: np.ndarray) -> List[tuple]:
    if not mask.any():
        return []
    dm = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(dm == 1)[0], np.where(dm == -1)[0]))


def levy_segments(session: Session, pupil_valid: np.ndarray) -> List[np.ndarray]:
    """Các đoạn gaze (2, L) liên tục, lúc lưới một chấm đang hiển thị."""
    valid = G.valid_mask(session.gaze, pupil_valid)
    load = session.trials["Load"]
    n = session.gaze.shape[1]
    segs = []
    for k, onset in enumerate(find_trial_onsets(session.events)):
        if k >= load.size or load[k] != 1:
            continue
        for a, b in LEVY_DOT_WINDOWS:
            s, e = onset + a, onset + b
            if e > n:
                continue
            for r0, r1 in _runs(valid[s:e]):
                if r1 - r0 >= LEVY_MIN_RUN:
                    segs.append(session.gaze[:, s + r0:s + r1])
    return segs


def _alpha_pdf(steps: np.ndarray) -> float:
    """α từ đuôi PDF của |Δr|: p ∝ |Δr|^-(α+1), fit log-log trên [M, 5,9 M]."""
    steps = steps[steps > 0]
    if steps.size < 200:
        return np.nan
    # Toạ độ EyeLink lượng tử hoá 0,1 px: bin log hẹp hơn bước lưới sẽ rỗng xen
    # kẽ và mode rơi vào bin lưới nhỏ nhất. Tìm mode trên bin tuyến tính 0,2 px
    # (gấp đôi bước lưới), rồi mới fit đuôi bằng bin log trên [M, 5,9 M].
    lin = np.arange(0.0, np.quantile(steps, 0.99) + 0.2, 0.2)
    counts, lin = np.histogram(steps, bins=lin)
    m = max(0.5 * (lin[np.argmax(counts)] + lin[np.argmax(counts) + 1]), 0.2)
    edges = np.logspace(np.log10(m), np.log10(LEVY_K * m), 13)
    hist, edges = np.histogram(steps, bins=edges)
    dens = hist / np.diff(edges) / steps.size
    mids = np.sqrt(edges[:-1] * edges[1:])
    sel = dens > 0
    if sel.sum() < 4:
        return np.nan
    slope = np.polyfit(np.log10(mids[sel]), np.log10(dens[sel]), 1)[0]
    return float(-slope - 1)


def _dfa_f2(profile: np.ndarray, s: int) -> tuple:
    """Tổng bình phương phần dư sau khi khử xu hướng bậc 1 trên các đoạn dài s."""
    nseg = profile.size // s
    if nseg == 0:
        return 0.0, 0
    y = profile[:nseg * s].reshape(nseg, s)
    t = np.arange(s)
    tc = t - t.mean()
    yc = y - y.mean(axis=1, keepdims=True)
    beta = (yc @ tc) / (tc @ tc)
    resid = yc - beta[:, None] * tc
    return float(np.sum(resid ** 2)), nseg * s


def _hurst_dfa(segs: List[np.ndarray], axis: int | None) -> float:
    """DFA-1 (q = 2 của MFDFA), gộp F²(s) qua mọi đoạn. axis None = cả x và y."""
    num = np.zeros(DFA_SCALES.size)
    den = np.zeros(DFA_SCALES.size)
    for seg in segs:
        axes = (0, 1) if axis is None else (axis,)
        for ax in axes:
            prof = seg[ax] - seg[ax].mean()    # vị trí chính là profile của chuỗi bước
            for i, s in enumerate(DFA_SCALES):
                a, b = _dfa_f2(prof, s)
                num[i] += a
                den[i] += b
    ok = den > 0
    if ok.sum() < 4:
        return np.nan
    F = np.sqrt(num[ok] / den[ok])
    return float(np.polyfit(np.log(DFA_SCALES[ok]), np.log(F), 1)[0])


def _gamma_msd(segs: List[np.ndarray], taus=np.unique(np.round(np.logspace(0, 2, 10)).astype(int))) -> float:
    msd = []
    for tau in taus:
        acc = [np.sum((seg[:, tau:] - seg[:, :-tau]) ** 2, axis=0) for seg in segs if seg.shape[1] > tau]
        msd.append(np.mean(np.concatenate(acc)) if acc else np.nan)
    msd = np.asarray(msd)
    ok = np.isfinite(msd) & (msd > 0)
    if ok.sum() < 4:
        return np.nan
    return float(np.polyfit(np.log(taus[ok]), np.log(msd[ok]), 1)[0])


def levy_features(session: Session, pupil_valid: np.ndarray) -> Dict[str, float]:
    segs = levy_segments(session, pupil_valid)
    if not segs:
        return {k: np.nan for k in ("gaze_levy_alpha_pdf", "gaze_levy_alpha_pdf_x", "gaze_levy_alpha_pdf_y",
                                    "gaze_levy_alpha_dfa", "gaze_levy_gamma_msd")}
    d = np.concatenate([np.diff(s, axis=1) for s in segs], axis=1)
    h = _hurst_dfa(segs, None)
    # MSD ∝ τ^γ với γ = 2h, và Lévy: γ = 4 / (2 + α)  ->  α = 2/h − 2
    alpha_dfa = 2.0 / h - 2.0 if np.isfinite(h) and h > 0 else np.nan
    return {
        "gaze_levy_alpha_pdf": _alpha_pdf(np.hypot(d[0], d[1])),
        "gaze_levy_alpha_pdf_x": _alpha_pdf(np.abs(d[0])),
        "gaze_levy_alpha_pdf_y": _alpha_pdf(np.abs(d[1])),
        "gaze_levy_alpha_dfa": alpha_dfa,
        "gaze_levy_gamma_msd": _gamma_msd(segs),
    }
