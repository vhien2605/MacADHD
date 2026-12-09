"""
[macadhd] Chép từ paper_reimpl/04_sharma_2025/src/features.py để thử đặc trưng đồng tử theo block của
Sharma cho Pupillometry agent (scripts/exp_paper_pupil.py). Khác bản gốc: giữ cả Subject 35 (block thiếu
trial để NaN, pipeline của agent tự điền), import từ core/.

Trích đặc trưng theo block — Sharma et al. (2025), Comput Biol Med 196:110878, mục 3.2–3.3.

  Mẫu: 66 phiên = 21 Ctrl + 28 off-ADHD + 17 on-ADHD (bài loại 1 Ctrl "thiếu dữ liệu một phần
  đáng kể của task" — ở đây là Subject 35, chỉ có 128/160 trial trong bản ghi liên tục).
  Nhãn: ADHD (on và off) = 1, Ctrl = 0 → 45 vs 21 đúng như bài.

  Tiền xử lý (3.2, "theo Wainstein et al."), trên tín hiệu liên tục của từng phiên:
    1. bỏ các hàng chèn có Time = NaN (hàng message của EyeLink, không phải mẫu đo);
       Diameter = 0 là mất (chớp mắt) → nội suy tuyến tính;
    2. baseline correction: mỗi trial trừ trung bình [-500, 0) ms trước mảng chấm đầu tiên;
    3. band-pass 0,1–0,6 Hz (Butterworth bậc 2, lọc hai chiều);
    4. z-score theo phiên.
  Trial = [0, 8000) ms tính từ mảng chấm đầu tiên. 160 trial chia 8 block × 20 trial.

  16 đặc trưng/block (3.3), đặt tên {feature}_{block}:
    pupil size max/mean/median           — trên mọi mẫu của 20 trial trong block
    dilation/constriction rate max/mean/median — tốc độ dP/dt (z/s) trên tín hiệu đã lọc;
        dilation = các mẫu dP/dt > 0, constriction = dP/dt < 0 (giá trị âm, "max" = dốc nhất = min)
    high/low load correct/incorrect      — đếm Perform = 1 / 0 theo Load = 2 / 1
    reaction time max/mean/median        — Rtime của các trial có trả lời

    python src/features.py --mat ../../dataset/Pupil_dataset.mat --out data/block_features.csv
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from core.epochs import find_trial_onsets   # noqa: E402
from core.loader import Mat73Reader, load_sessions   # noqa: E402

FS = 1000
TRIAL_MS = 8000
BASELINE_MS = 500
N_BLOCKS, TRIALS_PER_BLOCK = 8, 20
BAND = (0.1, 0.6)
EXCLUDED_SUBJECTS: set = set()   # bản gốc bỏ Subject 35; ở đây giữ để đủ 50 trẻ

PUPIL_FEATS = [
    "max_pupil_size", "mean_pupil_size", "median_pupil_size",
    "max_pupil_constriction_rate", "mean_pupil_constriction_rate", "median_pupil_constriction_rate",
    "max_pupil_dilation_rate", "mean_pupil_dilation_rate", "median_pupil_dilation_rate",
]
TASK_FEATS = ["high_load_correct", "low_load_correct", "high_load_incorrect", "low_load_incorrect"]
RT_FEATS = ["max_reaction_time", "mean_reaction_time", "median_reaction_time"]


def preprocess(diameter: np.ndarray, onsets: np.ndarray) -> np.ndarray:
    d = diameter.astype(np.float64).copy()
    bad = ~(d > 0)
    t = np.arange(d.size)
    d[bad] = np.interp(t[bad], t[~bad], d[~bad])

    # baseline correction từng trial: đoạn [onset-500, onset kế tiếp - 500) trừ baseline của nó
    starts = np.maximum(onsets - BASELINE_MS, 0)
    bounds = np.r_[starts, d.size]
    d[: bounds[0]] -= d[: bounds[0]].mean() if bounds[0] > 0 else 0.0
    for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        d[a:b] -= d[starts[k]: onsets[k]].mean()

    sos = butter(2, [BAND[0], BAND[1]], btype="band", fs=FS, output="sos")
    d = sosfiltfilt(sos, d)
    return (d - d.mean()) / d.std()


def _stats(x: np.ndarray, prefix: str) -> dict:
    if x.size == 0:
        return {f"max_{prefix}": np.nan, f"mean_{prefix}": np.nan, f"median_{prefix}": np.nan}
    return {f"max_{prefix}": x.max(), f"mean_{prefix}": x.mean(), f"median_{prefix}": np.median(x)}


def epoch_start_times(reader: Mat73Reader, index: int) -> np.ndarray:
    """Mốc Time bắt đầu của 160 trial, lấy từ cột thứ hai của Task_epocs.Pupil (vector thời gian)."""
    root = reader.f["Pupil_data"]
    pupil = np.asarray(reader.decode(reader.f[root["Task_epocs"][index, 0]][()])["Pupil"])[:, 0, :]
    return pupil[pupil.shape[0] // 2:, 0]


def match_onsets(time: np.ndarray, onsets: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """onset (chỉ số mẫu) cho từng trial trong bảng; -1 nếu trial vắng trong bản ghi liên tục."""
    out = np.full(starts.size, -1)
    for o in onsets:
        k = int(np.argmin(np.abs(starts - time[o])))
        if abs(starts[k] - time[o]) < 1:
            out[k] = o
    return out


def block_features(sig: np.ndarray, onsets: np.ndarray, trials: dict) -> list:
    """onsets: một phần tử mỗi trial của bảng (−1 = vắng; trial vắng chỉ bỏ khỏi đặc trưng đồng tử)."""
    rows = []
    load, perf, rt = trials["Load"], trials["Perform"], trials["Rtime"]
    vel = np.gradient(sig) * FS                     # z / s
    for b in range(N_BLOCKS):
        idx = np.arange(b * TRIALS_PER_BLOCK, (b + 1) * TRIALS_PER_BLOCK)
        segs = [slice(onsets[i], onsets[i] + TRIAL_MS) for i in idx if 0 <= onsets[i] and onsets[i] + TRIAL_MS <= sig.size]
        p = np.concatenate([sig[s] for s in segs])
        v = np.concatenate([vel[s] for s in segs])
        dil, con = v[v > 0], v[v < 0]
        f = {"block": b + 1}
        f.update(_stats(p, "pupil_size"))
        f.update({
            "max_pupil_constriction_rate": con.min() if con.size else np.nan,   # dốc giảm nhất
            "mean_pupil_constriction_rate": con.mean() if con.size else np.nan,
            "median_pupil_constriction_rate": np.median(con) if con.size else np.nan,
        })
        f.update(_stats(dil, "pupil_dilation_rate"))
        L, P = load[idx], perf[idx]
        f["high_load_correct"] = int(np.sum((L == 2) & (P == 1)))
        f["low_load_correct"] = int(np.sum((L == 1) & (P == 1)))
        f["high_load_incorrect"] = int(np.sum((L == 2) & (P == 0)))
        f["low_load_incorrect"] = int(np.sum((L == 1) & (P == 0)))
        r = rt[idx]
        f.update(_stats(r[np.isfinite(r)], "reaction_time"))
        rows.append(f)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", default="../dataset/Pupil_dataset.mat")
    ap.add_argument("--out", default="data/processed/pupil_blocks.csv")
    args = ap.parse_args()

    rows = []
    reader = Mat73Reader(args.mat)
    for s in load_sessions(args.mat):
        if s.subject in EXCLUDED_SUBJECTS:
            print(f"bỏ phiên {s.index} (Subject {s.subject}, {s.group})")
            continue
        ok = np.isfinite(s.time)
        diam, events = s.diameter[ok], s.events[ok]
        onsets = find_trial_onsets(events)
        per_trial = match_onsets(s.time[ok], onsets, epoch_start_times(reader, s.index))
        if (per_trial < 0).any():
            print(f"  phiên {s.index}: thiếu trial {np.where(per_trial < 0)[0] + 1} trong bản ghi liên tục")
        sig = preprocess(diam, onsets)
        label = 0 if s.group == "Ctrl" else 1
        for f in block_features(sig, per_trial, s.trials):
            rows.append({"session": s.index, "subject": s.subject, "group": s.group, "label": label, **f})
        print(f"phiên {s.index:2d} Subject {s.subject:2d} {s.group:8s} xong", flush=True)

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby("group").session.nunique().to_dict(), "→", args.out)


if __name__ == "__main__":
    main()
