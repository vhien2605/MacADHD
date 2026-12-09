"""Pipeline 2 (HBN): điểm Choi theo TẬP TRẺ HUẤN LUYỆN, như scripts/choi_jobs.py của pipeline 1 nhưng ghi riêng vào
outputs/choi_jobs_hbn (không đụng outputs/choi_jobs của pipeline Rojas).

Khác pipeline 1 (đặt trước khi train, không dò theo nhãn):
  - trial = block vis_learn 14 s ở 60 Hz = 840 mẫu (external_hbn/choi_trials_hbn.py);
  - CHUNK = 10 mẫu -> T = 84 bước, giữ độ dài chuỗi ~ bản gốc (8000/100 = 80 bước);
  - chỉ nhóm máy A (SMI REDn 60 Hz, mm; 176 trẻ); trẻ không có trial dùng được nhận điểm trung tính 0,5.
Kiến trúc, 20 epoch, Adam lr 1e-3, batch 16, weight decay 1e-3: giữ nguyên.

    make  : .venv/bin/python external_hbn/choi_jobs_hbn.py make --seeds 0-9 --buckets 10    (giao thức Deng 10×10)
            .venv/bin/python external_hbn/choi_jobs_hbn.py make --seeds 40-44 --buckets 5   (giao thức 5×5 của mình)
    run   : python external_hbn/choi_jobs_hbn.py run --worker 0 --workers 2 [--max-hours 11]  (GPU, Kaggle)
Chạy evaluate_system với MASADHD_PUPIL_SEQ=outputs/choi_jobs_hbn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

OUT = Path("outputs/choi_jobs_hbn")
CHUNK = 10


def job_id(subjects) -> str:  # trùng scripts/choi_jobs.job_id và agents/specialist._seq_job_id
    return hashlib.sha1(",".join(map(str, sorted(int(s) for s in subjects))).encode()).hexdigest()[:12]


def make(args) -> None:
    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
    jobs = json.loads((OUT / "jobs.json").read_text()) if (OUT / "jobs.json").exists() else {}

    def add(train_subjects, tag):
        rec = jobs.setdefault(job_id(train_subjects), {"train": sorted(int(s) for s in train_subjects), "tags": []})
        if tag not in rec["tags"]:
            rec["tags"].append(tag)

    def with_inner(df_tr, y_tr, tag):
        add(df_tr.subject, tag)   # cùng fold nội bộ với evaluate_system.run_rotation
        for j, (tr, _) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)):
            add(df_tr.subject.iloc[tr], f"{tag}/inner{j}")

    a, b = (int(v) for v in args.seeds.split("-"))
    for seed in range(a, b + 1):
        cv = StratifiedGroupKFold(args.buckets, shuffle=True, random_state=seed)
        for k, (tr, _) in enumerate(cv.split(df.index.to_numpy(), y, groups), start=1):
            with_inner(df.iloc[tr], y[tr], f"k{args.buckets}/seed{seed}/bucket{k}")
    with_inner(df, y, "full")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "jobs.json").write_text(json.dumps(jobs, indent=1))
    print(f"{len(jobs)} job -> {OUT / 'jobs.json'}")


def run(args) -> None:
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.pupil_seq import ProposedNet, chunked
    from scripts.exp_pupil_seq import predict, train

    t_start = time.time()
    jobs = json.loads((OUT / "jobs.json").read_text())
    # ưu tiên giao thức Deng (k10) trước, rồi k5; trong mỗi nhóm theo thứ tự seed
    order = sorted(jobs, key=lambda j: (min(("0" if t.startswith("k10") else "1" if t.startswith("k5") else "2") + t
                                            for t in jobs[j]["tags"]), j))
    pending = [j for j in order if not (OUT / "scores" / f"{j}.csv").exists()]
    todo = pending[args.worker::args.workers]
    T = np.load(args.trials)
    tsub, ty = T["subject"], T["y"]
    data = {k: v.cuda() for k, v in chunked(T["X"], CHUNK, torch.device("cpu")).items()}
    all_subjects = pd.read_csv(args.features).subject.astype(int).tolist()
    all_idx = np.arange(len(tsub))
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    for n, jid in enumerate(todo, start=1):
        if time.time() - t_start > args.max_hours * 3600:
            print(f"[{args.worker}] hết giờ, dừng ở {n - 1}/{len(todo)}", flush=True)
            break
        path = OUT / "scores" / f"{jid}.csv"
        if path.exists():
            continue
        t0 = time.time()
        seed = int(jid[:6], 16)
        torch.manual_seed(seed)
        model = ProposedNet(CHUNK, rec_out="seq", t=data["x"].shape[1]).cuda()
        train(model, data, ty, np.where(np.isin(tsub, jobs[jid]["train"]))[0], args.epochs, seed=seed)
        p = predict(model, data, all_idx)
        agg = pd.DataFrame({"subject": tsub, "p": p}).groupby("subject").p.mean()
        agg = agg.reindex(all_subjects).fillna(0.5)   # trẻ không có trial dùng được -> trung tính
        agg.rename("score").rename_axis("subject").to_csv(path)
        if "full" in jobs[jid]["tags"]:
            torch.save(model.state_dict(), OUT / "full_model.pt")
        print(f"[{args.worker}] {n}/{len(todo)} {jid} {jobs[jid]['tags'][0]} ({time.time() - t0:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "run"])
    ap.add_argument("--features", default="data/external/hbn/features_hbn_vis_learn_rednmm.csv")
    ap.add_argument("--trials", default="data/external/hbn/choi_trials_hbn.npz")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--buckets", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=11.0)
    args = ap.parse_args()
    make(args) if args.cmd == "make" else run(args)


if __name__ == "__main__":
    main()
