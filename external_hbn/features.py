"""Dựng file đặc trưng HBN theo ĐÚNG khuôn cột của pipeline MAS-ADHD (pupil_ / gaze_levy_ / behav_).

Kiểm chứng ngoài: chạy nguyên hệ (scripts/evaluate_system.py) trên dữ liệu Healthy Brain Network.
Nhãn: tập phân loại của Deng et al. (2022) — 232 ADHD / 152 không chẩn đoán (data/external/hbn/labels).

Khác Rojas-Líbano (Sternberg, EyeLink 1000 Hz) nên phải chỉnh, mọi tham số đặt TRƯỚC khi nhìn nhãn:
  - Máy SMI RED 60 Hz (một số 120 Hz): thang thời gian Lévy đổi sang mẫu tương ứng (xem LEVY_*).
  - Bài vis_learn: 5 block, mỗi block chiếu 7 chấm (bật 0,58 s, cách nhau 1,9 s) rồi trẻ bấm lại thứ tự.
    "Lượt" của kênh đồng tử = một lần chấm bật (35 lần/trẻ); hành vi = 5 lần tái hiện chuỗi.
  - Gaze Lévy tính trên toàn bộ pha trình chiếu của mỗi block (lúc trẻ nhìn lưới chấm), tương tự
    cửa sổ "lưới đang hiển thị" của bài gốc.

Dùng: python external_hbn/features.py [--task vis_learn|videos] [--workers 8]
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import skew

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.lit_features import LEVY_K, _dfa_f2  # noqa: E402  (dùng lại đúng hàm của pipeline)

RAW = ROOT / "data/external/hbn/raw"
LABELS = ROOT / "data/external/hbn/labels/sub_sel_classif.csv"

# ---------------------------------------------------------------- tham số (cố định, không dò theo nhãn)
BLINK_PAD_S = 0.10          # như core/pupil.py
MAX_INTERP_S = 0.50         # như core/pupil.py
PUPIL_BASE_S = (-0.20, 0.0)  # baseline trước khi chấm bật
PUPIL_RESP_S = (0.50, 1.80)  # cửa sổ đáp ứng (trước chấm kế tiếp ở 1,9 s)
LEVY_MIN_RUN_S = 0.10       # như LEVY_MIN_RUN = 100 ms
LEVY_DFA_S = (0.067, 1.0)   # thang DFA theo giây (4..60 mẫu ở 60 Hz); bản gốc 8..180 ms ở 1000 Hz
LEVY_MSD_S = (1 / 60, 0.5)  # tau MSD theo giây; bản gốc 1..100 ms
# Hài hoà 3 nhóm máy (REDn 60 Hz mm / REDn 60 Hz px / máy 120 Hz px — nhóm máy lệch theo nhãn):
# đồng tử lấy đường kính px khi không có mm rồi chia cho trung vị của chính trẻ (đơn vị tương đối),
# 120 Hz hạ xuống 60 Hz (lấy 1 mẫu/2). Bật bằng --harmonize.
HARMONIZE = os.environ.get("HBN_HARMONIZE") == "1"
VIDEOS = {"DM": "Despicable_Me", "FF": "Fractals", "TP": "The_Present", "WK": "Diary_of_a_Wimpy_Kid_Trailer"}


# ---------------------------------------------------------------- đọc file SMI
def read_smi(path: Path) -> Optional[Dict[str, np.ndarray]]:
    lines = path.read_text(errors="ignore").splitlines(keepends=True)
    try:
        i = next(k for k, l in enumerate(lines) if l.startswith("Time\t"))
    except StopIteration:
        return None
    d = pd.read_csv(io.StringIO("".join(lines[i:])), sep="\t", low_memory=False, on_bad_lines="skip")
    d = d[d["Type"] == "SMP"]
    if len(d) < 100:
        return None

    def col(pat: str) -> Optional[np.ndarray]:
        c = [c for c in d.columns if re.fullmatch(pat, c)]
        return pd.to_numeric(d[c[0]], errors="coerce").to_numpy(float) if c else None

    t = d["Time"].to_numpy(float) / 1e6          # micro giây -> giây
    xs, ys, ps = [], [], []
    for eye in "LR":
        x, y = col(fr"{eye} POR X \[px\]"), col(fr"{eye} POR Y \[px\]")
        p = col(fr"{eye} Mapped Diameter \[mm\]")
        if p is None and HARMONIZE:
            dx, dy = col(fr"{eye} Dia X \[px\]"), col(fr"{eye} Dia Y \[px\]")
            p = None if dx is None or dy is None else (dx + dy) / 2
        if x is None or p is None:
            continue
        bad = ~(np.isfinite(x) & np.isfinite(y) & np.isfinite(p)) | (p <= 0) | ((x == 0) & (y == 0))
        xs.append(np.where(bad, np.nan, x)); ys.append(np.where(bad, np.nan, y)); ps.append(np.where(bad, np.nan, p))
    if not xs:
        return None
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        x, y, p = (np.nanmean(np.vstack(v), axis=0) for v in (xs, ys, ps))
    fs = float(round(1.0 / np.median(np.diff(t))))
    mm = any(re.fullmatch(r". Mapped Diameter \[mm\]", c) for c in d.columns)
    device = 0 if (fs < 90 and mm) else (1 if fs < 90 else 2)
    if HARMONIZE and fs >= 90:
        step = int(round(fs / 60))
        t, x, y, p, fs = t[::step], x[::step], y[::step], p[::step], fs / step
    return {"t": t, "x": x, "y": y, "p": p, "fs": fs, "device": device}


def read_events(path: Path) -> List[tuple]:
    out = []
    for l in path.read_text(errors="ignore").splitlines():
        if l.startswith("UserEvent"):
            f = l.split("\t")
            m = re.search(r"Message:\s*(\S+)", f[4] if len(f) > 4 else "")
            if m:
                out.append((int(f[3]) / 1e6, m.group(1)))
    return out


# ---------------------------------------------------------------- tiền xử lý đồng tử (theo tinh thần core/pupil.py)
def _runs(mask: np.ndarray) -> List[tuple]:
    if not mask.any():
        return []
    dm = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(dm == 1)[0], np.where(dm == -1)[0]))


def clean_pupil(p: np.ndarray, fs: float) -> np.ndarray:
    bad = ~np.isfinite(p)
    pad = int(round(BLINK_PAD_S * fs))
    padded = bad.copy()
    for a, b in _runs(bad):
        padded[max(0, a - pad):b + pad] = True
    out = np.where(padded, np.nan, p)
    idx = np.arange(out.size)
    ok = np.isfinite(out)
    if ok.sum() < 10:
        return out
    interp = np.interp(idx, idx[ok], out[ok])
    maxgap = int(round(MAX_INTERP_S * fs))
    for a, b in _runs(~ok):
        if b - a <= maxgap and a > 0 and b < out.size:
            out[a:b] = interp[a:b]
    return out


# ---------------------------------------------------------------- Lévy (cùng công thức core/lit_features.py, thang theo fs)
def _alpha_pdf(steps: np.ndarray) -> float:
    """Như core.lit_features._alpha_pdf: p ∝ |Δr|^-(α+1), fit log-log trên [M, 5,9 M].

    Khác duy nhất: mode M tìm trên histogram log (40 bin) thay vì bin tuyến tính 0,2 px. Bin 0,2 px được chọn cho
    lưới lượng tử 0,1 px của EyeLink 1000 Hz; ở SMI 60 Hz bước mẫu cỡ vài px nên bin 0,2 px cho mode nhiễu
    (α âm). Đổi do THIẾT BỊ, đặt trước khi nhìn nhãn.
    """
    steps = steps[steps > 0]
    if steps.size < 200:
        return np.nan
    h, e = np.histogram(np.log10(steps), bins=40)
    m = 10 ** (0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1]))
    edges = np.logspace(np.log10(m), np.log10(LEVY_K * m), 13)
    hist, edges = np.histogram(steps, bins=edges)
    dens = hist / np.diff(edges) / steps.size
    mids = np.sqrt(edges[:-1] * edges[1:])
    sel = dens > 0
    if sel.sum() < 4:
        return np.nan
    return float(-np.polyfit(np.log10(mids[sel]), np.log10(dens[sel]), 1)[0] - 1)


def levy(segs: List[np.ndarray], fs: float, prefix: str = "gaze_levy_") -> Dict[str, float]:
    names = ("alpha_pdf", "alpha_pdf_x", "alpha_pdf_y", "alpha_dfa", "gamma_msd")
    if not segs:
        return {prefix + n: np.nan for n in names}
    d = np.concatenate([np.diff(s, axis=1) for s in segs], axis=1)
    scales = np.unique(np.round(np.logspace(np.log10(max(4, LEVY_DFA_S[0] * fs)),
                                            np.log10(LEVY_DFA_S[1] * fs), 12)).astype(int))
    num, den = np.zeros(scales.size), np.zeros(scales.size)
    for seg in segs:
        for ax in (0, 1):
            prof = seg[ax] - seg[ax].mean()
            for i, s in enumerate(scales):
                a, b = _dfa_f2(prof, s)
                num[i] += a; den[i] += b
    ok = den > 0
    h = float(np.polyfit(np.log(scales[ok]), np.log(np.sqrt(num[ok] / den[ok])), 1)[0]) if ok.sum() >= 4 else np.nan
    taus = np.unique(np.round(np.logspace(np.log10(max(1, LEVY_MSD_S[0] * fs)),
                                          np.log10(LEVY_MSD_S[1] * fs), 10)).astype(int))
    msd = []
    for tau in taus:
        acc = [np.sum((s[:, tau:] - s[:, :-tau]) ** 2, axis=0) for s in segs if s.shape[1] > tau]
        msd.append(np.mean(np.concatenate(acc)) if acc else np.nan)
    msd = np.asarray(msd)
    okm = np.isfinite(msd) & (msd > 0)
    gamma = float(np.polyfit(np.log(taus[okm]), np.log(msd[okm]), 1)[0]) if okm.sum() >= 4 else np.nan
    return {
        prefix + "alpha_pdf": _alpha_pdf(np.hypot(d[0], d[1])),
        prefix + "alpha_pdf_x": _alpha_pdf(np.abs(d[0])),
        prefix + "alpha_pdf_y": _alpha_pdf(np.abs(d[1])),
        prefix + "alpha_dfa": 2.0 / h - 2.0 if np.isfinite(h) and h > 0 else np.nan,
        prefix + "gamma_msd": gamma,
    }


def gaze_segments(s: Dict[str, np.ndarray], i0: int, i1: int) -> List[np.ndarray]:
    xy = np.vstack([s["x"][i0:i1], s["y"][i0:i1]])
    ok = np.isfinite(xy).all(axis=0)
    minrun = int(round(LEVY_MIN_RUN_S * s["fs"]))
    return [xy[:, a:b] for a, b in _runs(ok) if b - a >= minrun]


def _dist(prefix: str, v: np.ndarray) -> Dict[str, float]:
    """Độ tản mạn giữa các lượt, cùng hậu tố _sd/_cv/_skew/_iqr như core/features.py (iiv_features)."""
    v = v[np.isfinite(v)]
    if v.size < 5:
        return {f"{prefix}_{k}": np.nan for k in ("mean", "sd", "cv", "skew", "iqr")}
    m, sd = float(v.mean()), float(v.std(ddof=1))
    return {f"{prefix}_mean": m, f"{prefix}_sd": sd, f"{prefix}_cv": sd / abs(m) if abs(m) > 1e-9 else np.nan,
            f"{prefix}_skew": float(skew(v)), f"{prefix}_iqr": float(np.subtract(*np.percentile(v, [75, 25])))}


# ---------------------------------------------------------------- vis_learn
def vis_learn_features(sub: str) -> Optional[Dict[str, float]]:
    d = RAW / sub
    fs_, fe, fb = (d / f"{sub}_vis_learn_Samples.txt", d / f"{sub}_vis_learn_Events.txt", d / f"{sub}_vis_learn.csv")
    if not (fs_.exists() and fe.exists()):
        return None
    s = read_smi(fs_)
    ev = read_events(fe)
    if s is None or not ev:
        return None
    t, fs = s["t"], s["fs"]
    p = clean_pupil(s["p"], fs)
    if HARMONIZE and np.isfinite(p).any():
        p = p / np.nanmedian(p)
    idx = lambda tt: int(np.searchsorted(t, tt))  # noqa: E731

    blocks = [tt for tt, c in ev if c in {"31", "32", "33", "34", "35"}]
    dots = [(tt, c) for tt, c in ev if c in {str(k) for k in range(11, 19)}]
    offs = [tt for tt, c in ev if c in {str(k) for k in range(21, 29)}]
    end = [tt for tt, c in ev if c == "50"]
    if len(blocks) < 3 or len(dots) < 15:
        return None
    f: Dict[str, float] = {"fs": fs, "n_dots": len(dots), "n_blocks": len(blocks), "qc_device": s["device"]}

    # --- đồng tử theo từng lần chấm bật (lượt)
    resp, base, pos_in_block, blk_of = [], [], [], []
    for tt, _ in dots:
        b0, b1 = idx(tt + PUPIL_BASE_S[0]), idx(tt + PUPIL_BASE_S[1])
        r0, r1 = idx(tt + PUPIL_RESP_S[0]), idx(tt + PUPIL_RESP_S[1])
        bv, rv = p[b0:b1], p[r0:r1]
        ok_b, ok_r = np.isfinite(bv).mean() if bv.size else 0, np.isfinite(rv).mean() if rv.size else 0
        if ok_b < 0.5 or ok_r < 0.5:
            resp.append(np.nan); base.append(np.nan)
        else:
            base.append(np.nanmean(bv)); resp.append(np.nanmean(rv) - np.nanmean(bv))
        k = int(np.searchsorted(blocks, tt)) - 1
        blk_of.append(k)
        pos_in_block.append(sum(1 for t2, _ in dots if blocks[max(k, 0)] <= t2 < tt))
    resp, base, pos_in_block, blk_of = map(np.asarray, (resp, base, pos_in_block, blk_of))
    f["pupil_valid_rate"] = float(np.isfinite(resp).mean())
    f.update({k.replace("pupil_tepr_dot_mean", "pupil_tepr_dot"): v for k, v in _dist("pupil_tepr_dot", resp).items()})
    f["pupil_tonic_baseline"] = float(np.nanmean(base)) if np.isfinite(base).any() else np.nan
    f.update({k: v for k, v in _dist("pupil_tonic", base).items() if not k.endswith("_mean")})
    okr = np.isfinite(resp)
    # tải nhớ tăng dần trong chuỗi: đáp ứng theo vị trí chấm trong block (tương tự pupil_load_effect)
    f["pupil_load_effect"] = float(np.polyfit(pos_in_block[okr], resp[okr], 1)[0]) if okr.sum() >= 10 else np.nan
    # đổi qua các block (học / mệt): độ dốc đáp ứng và mức nền theo block
    f["pupil_block_trend"] = float(np.polyfit(blk_of[okr], resp[okr], 1)[0]) if okr.sum() >= 10 else np.nan
    okb = np.isfinite(base)
    f["pupil_tonic_trend"] = float(np.polyfit(blk_of[okb], base[okb], 1)[0]) if okb.sum() >= 10 else np.nan
    # chớp mắt / mất tín hiệu trong pha trình chiếu (blink_rate_min như bản gốc)
    pres = np.zeros(t.size, bool)
    for k, b in enumerate(blocks):
        last = max([o for o in offs if o > b and (k + 1 == len(blocks) or o < blocks[k + 1])], default=b + 13.5)
        pres[idx(b):idx(last + 0.5)] = True
    lost = ~np.isfinite(s["p"]) & pres
    n_blinks = sum(1 for a, b in _runs(lost) if (b - a) / fs >= 0.05)
    f["pupil_blink_rate_min"] = n_blinks / (pres.sum() / fs / 60) if pres.any() else np.nan

    # --- gaze Lévy trong pha trình chiếu
    segs = []
    for a, b in _runs(pres):
        segs += gaze_segments(s, a, b)
    f.update(levy(segs, fs))
    f["qc_gaze_valid_rate"] = float(np.isfinite(s["x"][pres]).mean()) if pres.any() else np.nan

    # --- hành vi: tái hiện chuỗi ở mỗi block
    resp_dur = []
    for k, b in enumerate(blocks):
        last = max([o for o in offs if o > b and (k + 1 == len(blocks) or o < blocks[k + 1])], default=np.nan)
        nxt = blocks[k + 1] if k + 1 < len(blocks) else (end[0] if end else np.nan)
        resp_dur.append(nxt - last if np.isfinite(last) and np.isfinite(nxt) else np.nan)
    resp_dur = np.asarray(resp_dur[1:] if len(resp_dur) > 1 else resp_dur)  # block 1 có hướng dẫn -> bỏ
    f["behav_response_time_mean"] = float(np.nanmean(resp_dur)) if np.isfinite(resp_dur).any() else np.nan
    f["behav_response_time_sd"] = float(np.nanstd(resp_dur, ddof=1)) if np.isfinite(resp_dur).sum() > 2 else np.nan
    if fb.exists():
        bh = pd.read_csv(fb)
        seq = pd.to_numeric(bh["sequence"], errors="coerce").dropna().to_numpy()
        f["qc_n_targets"] = float(pd.to_numeric(bh["numtargets"], errors="coerce").dropna().iloc[0]) \
            if bh["numtargets"].notna().any() else np.nan
        accs, exact = [], []
        for k in range(1, 6):
            c = f"resp_click_Trial{k}"
            if c not in bh:
                continue
            r = pd.to_numeric(bh[c], errors="coerce").dropna().to_numpy()
            if r.size == 0 or seq.size == 0:
                continue
            n = min(r.size, seq.size)
            accs.append(float(np.mean(r[:n] == seq[:n]) * n / seq.size))
            exact.append(float(np.array_equal(r, seq)))
        if accs:
            a = np.asarray(accs)
            f.update({"behav_accuracy": float(a.mean()), "behav_acc_first": a[0], "behav_acc_last": a[-1],
                      "behav_learning_slope": float(np.polyfit(np.arange(a.size), a, 1)[0]) if a.size >= 3 else np.nan,
                      "behav_perfect_blocks": float(np.sum(exact)), "behav_acc_sd": float(a.std(ddof=1)) if a.size > 2 else np.nan,
                      "behav_acc_drop": float(np.sum(np.diff(a) < 0))})
    return f


# ---------------------------------------------------------------- video (so trực tiếp với Deng et al.)
def video_features(sub: str) -> Optional[Dict[str, float]]:
    f: Dict[str, float] = {}
    for code, name in VIDEOS.items():
        path = RAW / sub / f"{sub}_Video-{code}_Samples.txt"
        if not path.exists():
            continue
        s = read_smi(path)
        if s is None:
            continue
        segs = gaze_segments(s, 0, s["t"].size)
        f.update(levy(segs, s["fs"], prefix=f"gaze_levy_{code.lower()}_"))
        p = clean_pupil(s["p"], s["fs"])
        if HARMONIZE and np.isfinite(p).any():
            p = p / np.nanmedian(p)
        f["qc_device"] = s["device"]
        f[f"pupil_{code.lower()}_mean"] = float(np.nanmean(p)) if np.isfinite(p).any() else np.nan
        f[f"pupil_{code.lower()}_sd"] = float(np.nanstd(p)) if np.isfinite(p).any() else np.nan
        f[f"qc_{code.lower()}_valid_rate"] = float(np.isfinite(s["x"]).mean())
        f[f"fs_{code.lower()}"] = s["fs"]
    return f or None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="vis_learn", choices=["vis_learn", "videos"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--harmonize", action="store_true", help="gộp cả 3 nhóm máy (xem HARMONIZE)")
    a = ap.parse_args()
    if a.harmonize:
        global HARMONIZE
        HARMONIZE = True
        os.environ["HBN_HARMONIZE"] = "1"
    lab = pd.read_csv(LABELS, sep="\t")
    subs = lab.Patient_ID.tolist()
    fn = vis_learn_features if a.task == "vis_learn" else video_features
    with ProcessPoolExecutor(a.workers) as ex:
        feats = list(ex.map(fn, subs, chunksize=4))
    rows = []
    for i, (sub, f) in enumerate(zip(subs, feats)):
        if f is None:
            continue
        r = lab.loc[lab.Patient_ID == sub].iloc[0]
        rows.append({"subject": i + 1, "patient_id": sub, "group": "ADHD" if r.label == 1 else "Ctrl",
                     "age": float(r.Age), "sex": int(r.Sex), "label": int(r.label), **f})
    df = pd.DataFrame(rows)
    out = Path(a.out or ROOT / f"data/external/hbn/features_hbn_{a.task}{'_all' if a.harmonize else ''}.csv")
    df.to_csv(out, index=False)
    print(f"{out}: {len(df)} trẻ ({(df.label == 1).sum()} ADHD / {(df.label == 0).sum()} Ctrl), {df.shape[1]} cột")
    print(df.filter(regex="^(pupil|gaze|behav)_").notna().mean().round(2).to_string())


if __name__ == "__main__":
    main()
