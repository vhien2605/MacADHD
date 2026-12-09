"""
Bằng chứng TÍN HIỆU theo pha cho giải thích Choi (tầng E2, độc lập với Shapley của mạng): mỗi trẻ, mỗi pha của trial
(đúng 6 pha của core/pupil_explain.PHASES), mức đồng tử trung bình đã trừ mức nghỉ 500 ms trước mảng chấm 1 — cùng
cách với đồ thị A của slide đối chiếu đồng tử (scripts/build_case_pupil.py) nên câu nào cũng đối chiếu được trên đồ thị.

Giá trị cấp TRẺ = trung vị qua các trial của trẻ (không coi trial là quan sát độc lập); tách theo tải (3 / 6 chấm).
Thêm bản theo không gian mạng nhìn thấy (z-score theo trial, từ choi_trials.npz): mức z trung bình của pha so với
chính trial đó — để kiểm tra chiều của tín hiệu có khớp chiều đóng góp của mạng không.

    .venv/bin/python scripts/choi_phase_signal.py   # -> data/processed/pupil_phase_signal.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import pupil as P  # noqa: E402
from core.epochs import find_trial_onsets  # noqa: E402
from core.features import LOAD_HIGH, LOAD_LOW  # noqa: E402
from core.loader import load_sessions  # noqa: E402

MAT = "../dataset/Pupil_dataset.mat"
# ms tính từ mảng chấm 1, khớp lưới 100 ms của mạng (core/pupil_explain.PHASES × 100)
PHASES = [("encoding", 0, 3300), ("delay", 3300, 3900), ("distractor", 3900, 4400), ("wait", 4400, 4900),
          ("probe", 4900, 6500), ("feedback", 6500, 8000)]
BASE = 500
LOADS = {"low": LOAD_LOW, "high": LOAD_HIGH}


def raw_rows() -> pd.DataFrame:
    out = []
    for s in load_sessions(MAT):
        if s.group == "on-ADHD":
            continue
        clean, _ = P.preprocess(s.diameter)
        load = s.trials["Load"]
        per = []
        for k, o in enumerate(find_trial_onsets(s.events)):
            if o - BASE < 0 or o + PHASES[-1][2] > clean.size:
                continue
            base = clean[o - BASE:o]
            if not np.isfinite(base).any():
                continue
            b = np.nanmean(base)
            with np.errstate(all="ignore"):
                vals = [np.nanmean(clean[o + a:o + e]) - b for _, a, e in PHASES]
            per.append((load[k] if k < load.size else np.nan, vals))
        L = np.array([p[0] for p in per])
        V = np.array([p[1] for p in per])
        row = {"subject": s.subject, "group": s.group}
        for name, sel in [("all", np.ones(len(L), bool)), *[(n, L == c) for n, c in LOADS.items()]]:
            med = np.nanmedian(V[sel], axis=0)
            for (ph, *_), v in zip(PHASES, med):
                row[f"pupil_phase_{ph}_{name}"] = float(v)
        out.append(row)
        print(f"trẻ {s.subject} xong", flush=True)
    return pd.DataFrame(out)


def z_rows() -> pd.DataFrame:
    T = np.load("data/processed/choi_trials.npz")
    meta = pd.read_csv("data/processed/choi_trials_meta.csv")
    X = T["X"]
    zs = np.stack([np.nanmean(X[:, a // 10 * 10:e], axis=1) for _, a, e in PHASES], axis=1)   # mẫu = ms
    df = pd.DataFrame(zs, columns=[f"choi_z_{p}" for p, *_ in PHASES])
    df["subject"], df["load"] = meta.subject, meta.load
    rows = []
    for s, g in df.groupby("subject"):
        row = {"subject": s}
        for name, sel in [("all", np.ones(len(g), bool)), ("low", g.load == LOAD_LOW), ("high", g.load == LOAD_HIGH)]:
            for p, *_ in PHASES:
                row[f"choi_z_{p}_{name}"] = float(np.nanmedian(g.loc[sel, f"choi_z_{p}"]))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    df = raw_rows().merge(z_rows(), on="subject", how="left")
    df.to_csv("data/processed/pupil_phase_signal.csv", index=False)
    print(len(df), "trẻ ->", "data/processed/pupil_phase_signal.csv")
    show = [c for c in df.columns if c.endswith("_all")]
    print(df.groupby("group")[show].median().round(2).T.to_string())


if __name__ == "__main__":
    main()
