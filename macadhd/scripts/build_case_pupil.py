"""Dữ liệu cho slide "đồng tử ↔ lời giải thích của agent": đường đồng tử trung bình trong MỘT lượt (đã trừ mức nghỉ 500 ms
trước mảng chấm 1, đúng cách core/features.py tính), tách theo tải (3 chấm / 6 chấm) và theo tranh gây nhiễu (cảm xúc /
trống), cho 3 trẻ minh hoạ và từng trẻ Ctrl. Giá trị từng lượt (đỉnh, độ dốc… lúc chấm thử) lấy từ data/processed/trials.csv
lúc vẽ, không tính ở đây.

    .venv/bin/python scripts/build_case_pupil.py        # -> outputs/case_replay/pupil_traces.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import pupil as P  # noqa: E402
from core.epochs import find_trial_onsets  # noqa: E402
from core.features import DIST_EMOTIONAL, DIST_EMPTY, LOAD_HIGH, LOAD_LOW  # noqa: E402
from core.loader import load_sessions  # noqa: E402

MAT = "../dataset/Pupil_dataset.mat"
OUT = Path(os.getenv("CASE_PUPIL_OUT", "outputs/case_replay/pupil_traces.json"))
CHILD_IDX = [int(i) for i in os.getenv("CASE_CHILD_IDX", "2,17,46").split(",")]   # mặc định trẻ #3, #18 (off-ADHD), #30 (Ctrl)
CTRL_IDX = list(range(45, 67))
T0, T1, BIN = -500, 6450, 50            # ms quanh mảng chấm 1; điểm vẽ = trung bình 50 ms


def traces(s):
    clean, _ = P.preprocess(s.diameter)
    onsets = find_trial_onsets(s.events)
    load, dist = s.trials["Load"], s.trials["Distractor"]
    rows = []
    for k, o in enumerate(onsets):
        if o + T0 < 0 or o + T1 > clean.size:
            continue
        seg = clean[o + T0:o + T1]
        base = np.nanmean(seg[:-T0]) if np.isfinite(seg[:-T0]).any() else np.nan
        if not np.isfinite(base):
            continue
        b = (seg - base).reshape(-1, BIN)
        with np.errstate(all="ignore"):
            rows.append((np.nanmean(b, axis=1), load[k] if k < load.size else np.nan, dist[k] if k < dist.size else np.nan))
    X = np.array([r[0] for r in rows])
    L = np.array([r[1] for r in rows])
    D = np.array([r[2] for r in rows])
    m = lambda sel: [None if not np.isfinite(v) else round(float(v), 1) for v in np.nanmean(X[sel], axis=0)]  # noqa: E731
    return {"subject": s.subject, "group": s.group, "n": int(len(rows)), "all": m(np.ones(len(rows), bool)),
            "low": m(L == LOAD_LOW), "high": m(L == LOAD_HIGH), "emo": m(D == DIST_EMOTIONAL), "empty": m(D == DIST_EMPTY)}


def main():
    out = {"t0": T0, "bin": BIN, "child": {}, "ctrl": []}
    for s in load_sessions(MAT, CHILD_IDX):
        out["child"][s.index if hasattr(s, "index") else s.subject] = traces(s)
        print("trẻ", s.subject, flush=True)
    for s in load_sessions(MAT, CTRL_IDX):
        out["ctrl"].append(traces(s))
        print("Ctrl", s.subject, flush=True)
    out["child"] = {str(k): v for k, v in out["child"].items()}
    OUT.write_text(json.dumps(out))
    print("ok", OUT)


if __name__ == "__main__":
    main()
