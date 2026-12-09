"""Pipeline 2 (HBN): cắt trial đồng tử cho mạng Choi (core/pupil_seq.ProposedNet), cùng khuôn data/processed/choi_trials.npz.

Trial = một block vis_learn: từ lúc block bắt đầu (mã 31–35) lấy 14 s (7 chấm × ~1,9 s), tương đương một trial Sternberg
của bài gốc (nạp chuỗi -> giữ trong trí nhớ). 60 Hz -> 840 mẫu (chỉ nhóm máy A: SMI REDn 60 Hz, đồng tử mm).
Đồng tử z-score theo trial (như bản gốc), mẫu mất = NaN để lớp imputation BRITS xử lý,
bỏ trial thiếu > 50 % (MAX_MISSING như bản gốc). Mọi tham số đặt TRƯỚC khi train, không dò theo nhãn.

    .venv/bin/python external_hbn/choi_trials_hbn.py   -> data/external/hbn/choi_trials_hbn.npz
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402

EPOCH_S = 14.0
FS = 60
L = int(EPOCH_S * FS)
MAX_MISSING = 0.5


def trials(sub: str):
    d = F.RAW / sub
    fs_, fe = d / f"{sub}_vis_learn_Samples.txt", d / f"{sub}_vis_learn_Events.txt"
    if not (fs_.exists() and fe.exists()):
        return []
    s, ev = F.read_smi(fs_), F.read_events(fe)
    if s is None or not ev:
        return []
    t, p = s["t"], s["p"]
    out = []
    for tt, c in ev:
        if c not in {"31", "32", "33", "34", "35"}:
            continue
        i0 = int(np.searchsorted(t, tt))
        seg = p[i0:i0 + L]
        if seg.size < L:
            seg = np.r_[seg, np.full(L - seg.size, np.nan)]
        if np.isnan(seg).mean() > MAX_MISSING:
            continue
        seg = (seg - np.nanmean(seg)) / (np.nanstd(seg) + 1e-6)
        out.append(seg.astype(np.float32))
    return out


def main() -> None:
    feat = pd.read_csv(ROOT / "data/external/hbn/features_hbn_vis_learn_rednmm.csv")
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(trials, feat.patient_id, chunksize=4))
    X, y, subj, grp = [], [], [], []
    for (sid, lab, g), tr in zip(feat[["subject", "label", "group"]].itertuples(index=False), res):
        X += tr
        y += [int(lab)] * len(tr)
        subj += [int(sid)] * len(tr)
        grp += [g] * len(tr)
    out = ROOT / "data/external/hbn/choi_trials_hbn.npz"
    np.savez_compressed(out, X=np.stack(X), y=np.array(y), subject=np.array(subj), group=np.array(grp))
    n = pd.Series(subj).value_counts()
    print(f"{out}: {len(X)} trial, {n.size}/{len(feat)} trẻ, trial/trẻ {n.mean():.1f} (min {n.min()}), "
          f"thiếu mẫu TB {np.isnan(np.stack(X)).mean():.3f}")


if __name__ == "__main__":
    main()
