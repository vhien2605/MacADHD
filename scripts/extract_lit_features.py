"""Trích đặc trưng theo ba bài báo (core/lit_features.py) cho 67 phiên -> CSV.

Mỗi worker tự mở file .mat và đọc đúng một phiên — h5py đọc song song giữa các
tiến trình không vấn đề gì, và tránh phải giữ cả 67 phiên trong RAM.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from core import lit_features as L
from core import pupil as P
from core.loader import load_sessions


def _tsfresh_session(series, comprehensive: bool) -> dict:
    """tsfresh trên từng trial 500 điểm rồi trung bình theo phiên (đúng như bài)."""
    from tsfresh import extract_features
    from tsfresh.feature_extraction import ComprehensiveFCParameters, EfficientFCParameters

    rows = [(i, t, v) for i, s in enumerate(series) if s is not None for t, v in enumerate(s)]
    long = pd.DataFrame(rows, columns=["id", "time", "value"])
    params = ComprehensiveFCParameters() if comprehensive else EfficientFCParameters()
    feats = extract_features(long, column_id="id", column_sort="time", default_fc_parameters=params,
                             n_jobs=0, disable_progressbar=True)
    feats = feats.replace([np.inf, -np.inf], np.nan)
    return {f"pupil_dk_ts_{k.replace('value__', '')}": float(v) for k, v in feats.mean(axis=0).items()}


def one_session(mat: str, idx: int, comprehensive: bool) -> dict:
    t0 = time.time()
    session = next(load_sessions(mat, [idx]))
    row = {"subject": session.subject, "group": session.group}

    series = L.dk_trial_series(session)
    custom = [L.dk_custom_features(s) for s in series if s is not None]
    row["pupil_dk_n_trials"] = len(custom)
    for k in custom[0]:
        row[f"pupil_dk_{k}"] = float(np.nanmean([c[k] for c in custom]))
    row.update(_tsfresh_session(series, comprehensive))

    row.update(L.wavelet_features(session))

    _, valid = P.preprocess(session.diameter)
    row.update(L.levy_features(session, valid))
    print(f"[{idx + 1:2d}] subject {session.subject:2d} {session.group:9s} {time.time() - t0:5.1f}s", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", default="../dataset/Pupil_dataset.mat")
    ap.add_argument("--out", default="data/processed/features_lit.csv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--efficient", action="store_true", help="tsfresh EfficientFCParameters thay cho Comprehensive")
    args = ap.parse_args()

    n = args.limit or 67
    t0 = time.time()
    rows = Parallel(n_jobs=args.jobs)(delayed(one_session)(args.mat, i, not args.efficient) for i in range(n))
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nĐã lưu {len(df)} phiên x {df.shape[1]} cột -> {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
