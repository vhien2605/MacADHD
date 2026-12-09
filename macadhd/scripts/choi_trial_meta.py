"""
Metadata cho từng trial của data/processed/choi_trials.npz (đầu vào mạng Choi), khớp đúng thứ tự hàng — cần cho
giải thích điểm Choi theo pha của trial (scripts/choi_explain.py).

core/pupil_seq.build_trials đọc Task_epocs.Pupil (nửa trên = epoch đồng tử 8000 mẫu, nửa dưới = vector thời gian),
bỏ trial thiếu > 50 % nhưng không ghi lại trial nào được giữ. Ở đây đọc lại đúng như thế, thêm:
  - epoch: chỉ số epoch trong phiên; load / distractor / trial từ cùng bảng Task_epocs
  - kiểm tra: X dựng lại trùng từng mẫu với choi_trials.npz
  - mốc thời gian: với mỗi epoch, độ lệch (ms) của các sự kiện trong Task_data.Events so với mẫu đầu epoch —
    xác nhận pha nằm ở đâu trong 8000 mẫu mà mạng nhìn thấy

    .venv/bin/python scripts/choi_trial_meta.py   # -> data/processed/choi_trials_meta.csv + in mốc sự kiện
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.loader import Mat73Reader  # noqa: E402
MAX_MISSING = 0.5   # trùng core/pupil_seq.MAX_MISSING (module đó cần torch)

MAT = "../dataset/Pupil_dataset.mat"
EVENTS = {1: "memoranda(load1)", 2: "memoranda(load2)", 3: "distractor", 4: "distractor", 5: "distractor",
          6: "distractor", 7: "probe", 8: "feedback"}


def main() -> None:
    reader = Mat73Reader(MAT)
    f, root = reader.f, reader.f["Pupil_data"]
    rows, Xs, offsets = [], [], []
    for i in range(root["Subject"].shape[0]):
        group = "".join(chr(c) for c in f[root["Group"][i, 0]][()].flat)
        if group == "on-ADHD":
            continue
        sid = int(np.asarray(f[root["Subject"][i, 0]][()]).ravel()[0])
        te = reader.decode(f[root["Task_epocs"][i, 0]][()])
        pupil = np.asarray(te["Pupil"])[:, 0, :]
        half = pupil.shape[0] // 2
        ep, tvec = pupil[:half], pupil[half:]
        keep = np.isnan(ep).mean(1) <= MAX_MISSING
        meta = {k: np.asarray(v).ravel() for k, v in te.items() if k != "Pupil"}
        assert all(v.size == half for v in meta.values()), (sid, {k: v.size for k, v in meta.items()}, half)

        td = reader.decode(f[root["Task_data"][i, 0]][()])
        time = np.asarray(td["Time"]).ravel()
        events = np.asarray(td["Events"]).ravel().astype(int)
        ev_idx = np.flatnonzero(events)
        ev_t, ev_c = time[ev_idx], events[ev_idx]
        for e in range(half):
            t0 = tvec[e, 0]
            w = (ev_t >= t0 - 1) & (ev_t < t0 + ep.shape[1])
            for t, c in zip(ev_t[w], ev_c[w]):
                if c in EVENTS:
                    offsets.append({"code": c, "ms": t - t0})
        for e in np.flatnonzero(keep):
            rows.append({"subject": sid, "group": group, "epoch": int(e),
                         **{k.lower(): float(v[e]) for k, v in meta.items()}})
        Xs.append(ep[keep].astype(np.float32))
        print(f"phiên {i:2d} trẻ {sid:2d} {group:8s}: {keep.sum()}/{half} epoch", flush=True)
    reader.close()

    X = np.concatenate(Xs)
    T = np.load("data/processed/choi_trials.npz")
    assert X.shape == T["X"].shape, (X.shape, T["X"].shape)
    assert np.array_equal(np.isnan(X), np.isnan(T["X"])) and np.allclose(np.nan_to_num(X), np.nan_to_num(T["X"]))
    meta = pd.DataFrame(rows)
    assert (meta.subject.to_numpy() == T["subject"]).all()
    meta.to_csv("data/processed/choi_trials_meta.csv", index=False)
    print(f"\n{len(meta)} hàng khớp từng mẫu với choi_trials.npz -> data/processed/choi_trials_meta.csv")
    print(meta.drop(columns=["subject", "group", "epoch"]).describe().round(2).to_string())

    o = pd.DataFrame(offsets)
    o["name"] = o.code.map(EVENTS)
    print("\nMốc sự kiện tính từ mẫu đầu epoch (ms):")
    print(o.groupby(["code", "name"]).ms.describe(percentiles=[.05, .5, .95]).round(0).to_string())


if __name__ == "__main__":
    main()
