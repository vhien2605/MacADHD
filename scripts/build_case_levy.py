"""
Dữ liệu cho panel "Ánh nhìn (Lévy)" của slide product (slide_case_static.py): vẽ ĐÚNG đại lượng mà
Oculomotor agent dùng, không phải chỉ số "gần giống".

Agent dùng 5 đặc trưng Lévy (core/lit_features.py, Papanikolaou et al. 2024), tính trên các đoạn gaze liên tục
(≥ 100 ms) lúc mảng chấm hiển thị, chỉ ở tải thấp:
  α (pdf / pdf_x)  số mũ đuôi của phân bố BƯỚC DỊCH MẮT MỖI MẪU (1 ms) |Δr| / |Δx|: fit log-log mật độ trên
                   [M, 5,9·M], M = mode. α thấp = đuôi dày = nhiều bước dịch dài HƠN MODE (vài px/ms), tức là
                   chuyển động mắt nhanh trong lúc nhìn chấm — KHÔNG phải tỉ lệ saccade dài giữa các fixation.
  γ (msd)          độ dốc log MSD(τ) theo log τ, τ = 1–100 ms. γ cao = mắt tản ra nhanh hơn theo thời gian.
Đồng tử cũng vẽ ĐÚNG đại lượng agent dùng: đỉnh đồng tử pha probe từng trial theo đơn vị thô EyeLink
(core/trials.trial_rows -> pupil_peak_probe, nguồn của pupil_peak_probe_cv / _skew) và baseline từng trial
(nguồn của pupil_tonic_baseline). Bản trước của product vẽ % so với baseline, nên trẻ có đồng tử lúc nghỉ to
trông "bình thường" dù đặc trưng agent dùng lệch hẳn khỏi Ctrl.
File này lưu cho trẻ và cho 22 Ctrl: đường mật độ trên lưới chuẩn hoá theo M (u = |Δr| / M), đường thẳng fit,
đường MSD(τ), và giá trị đặc trưng — gọi đúng hàm của core.lit_features nên giá trị trùng features_lit.csv.

    .venv/bin/python scripts/build_case_levy.py --index 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import lit_features as L  # noqa: E402
from core import gaze as G  # noqa: E402
from core import pupil as P  # noqa: E402
from core.epochs import find_trial_onsets  # noqa: E402
from core.trials import trial_rows  # noqa: E402
from core.loader import load_sessions  # noqa: E402

MAT = "../dataset/Pupil_dataset.mat"
OUT = Path("outputs/case_replay")
CTRL_IDX = list(range(45, 67))
U = np.logspace(np.log10(0.5), np.log10(L.LEVY_K * 2), 22)     # lưới |Δr| / M dùng chung cho mọi trẻ
TAUS = np.unique(np.round(np.logspace(0, 2, 10)).astype(int))


def mode_of(steps):
    """Đúng cách _alpha_pdf tìm M (bin tuyến tính 0,2 px)."""
    steps = steps[steps > 0]
    lin = np.arange(0.0, np.quantile(steps, 0.99) + 0.2, 0.2)
    counts, lin = np.histogram(steps, bins=lin)
    return max(0.5 * (lin[np.argmax(counts)] + lin[np.argmax(counts) + 1]), 0.2)


def density(steps):
    steps = steps[steps > 0]
    m = mode_of(steps)
    edges = U * m
    hist, _ = np.histogram(steps, bins=edges)
    dens = hist / np.diff(edges) / steps.size * m              # mật độ theo u = |Δr| / M
    return m, [float(x) if x > 0 else None for x in dens], float(np.mean(steps > m)), \
        float(np.mean(steps > 3 * m))


def msd_curve(segs):
    out = []
    for tau in TAUS:
        acc = [np.sum((s[:, tau:] - s[:, :-tau]) ** 2, axis=0) for s in segs if s.shape[1] > tau]
        out.append(float(np.mean(np.concatenate(acc))) if acc else None)
    return out


def fast_bins(s, vp, thr, t0=-500, step=20):
    """Trial tải thấp -> [[bin 20 ms, tỉ lệ bước 1 ms > thr]] — ĐÚNG các đoạn mà levy_segments dùng, để tô lên
    khung mảng chấm chỗ các bước dịch dài (đuôi phân bố) xảy ra."""
    valid = G.valid_mask(s.gaze, vp)
    load, n, out = s.trials["Load"], s.gaze.shape[1], {}
    for k, o in enumerate(find_trial_onsets(s.events)):
        if k >= load.size or load[k] != 1:
            continue
        acc = {}
        for a, b in L.LEVY_DOT_WINDOWS:
            if o + b > n:
                continue
            for r0, r1 in L._runs(valid[o + a:o + b]):
                if r1 - r0 < L.LEVY_MIN_RUN:
                    continue
                seg = s.gaze[:, o + a + r0:o + a + r1]
                big = np.hypot(*np.diff(seg, axis=1)) > thr
                t = a + r0 + 1 + np.arange(big.size)
                for bi, v in zip((t - t0) // step, big):
                    acc.setdefault(int(bi), []).append(v)
        out[k] = [[b_, round(float(np.mean(v)), 2)] for b_, v in sorted(acc.items())]
    return out


def pupil_raw(s):
    rows = trial_rows(s)
    return [r["pupil_peak_probe"] for r in rows], [r["pupil_baseline"] for r in rows]


def one(s, detail=False):
    _, vp = P.preprocess(s.diameter)
    segs = L.levy_segments(s, vp)
    if not segs:                                   # 1 Ctrl không có đoạn gaze hợp lệ -> đặc trưng NaN, bỏ khỏi chuẩn
        return None
    d = np.concatenate([np.diff(x, axis=1) for x in segs], axis=1)
    r = np.hypot(d[0], d[1])
    m, dens, gt1, gt3 = density(r)
    mx, dens_x, _, gt3x = density(np.abs(d[0]))
    f = L.levy_features(s, vp)
    peak, base = pupil_raw(s)
    extra = {"fast": fast_bins(s, vp, 3 * m), "peak_raw": [None if not np.isfinite(x) else round(x, 1) for x in peak],
             "base_raw": [None if not np.isfinite(x) else round(x, 1) for x in base]} if detail else \
        {"peak_raw_all": [x for x in peak if np.isfinite(x)], "base_mean": float(np.nanmean(base))}
    return {**extra,"subject": s.subject, "group": s.group, "n_seg": len(segs), "n_steps": int(r.size),
            "M": m, "dens": dens, "Mx": mx, "dens_x": dens_x, "gt3": gt3, "gt3x": gt3x,
            "msd": msd_curve(segs), **{k: float(v) for k, v in f.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=2)
    args = ap.parse_args()
    ref = OUT / "levy_ctrl.json"
    if not ref.exists():
        ctrl = [c for c in (one(s) for s in load_sessions(MAT, CTRL_IDX)) if c]
        pk = np.concatenate([c.pop("peak_raw_all") for c in ctrl])
        ref.write_text(json.dumps({"u": U.tolist(), "taus": TAUS.tolist(), "k": L.LEVY_K, "ctrl": ctrl,
                                   "peak_raw_q": np.percentile(pk, [5, 25, 50, 75, 95]).tolist()}))
    child = one(next(load_sessions(MAT, [args.index])), detail=True)
    (OUT / f"levy_{args.index:02d}.json").write_text(json.dumps(child))
    print({k: round(v, 3) for k, v in child.items() if k.startswith(("gaze_", "gt3", "M")) and isinstance(v, float)})


if __name__ == "__main__":
    main()
