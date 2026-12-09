"""
Điểm Choi (core/pupil_seq.ProposedNet) cho Pupillometry agent, tính sẵn theo TẬP TRẺ HUẤN LUYỆN.

Mỗi job = một tập trẻ train -> một mạng -> điểm (trung bình xác suất trial) cho cả 50 trẻ. Agent tra điểm theo
đúng tập train của nó (agents/specialist.py, MASADHD_PUPIL_SEQ): trẻ ngoài tập train lấy điểm out-of-fold, nên
không rò rỉ. Cách chia sinh ở MÁY NÀY (sklearn khác phiên bản chia khác), job chạy ở đâu cũng được (Kaggle 2×T4).

    make   job của evaluate_system.py cho các seed (5 bucket ngoài + 5 fold nội bộ mỗi bucket) và của bản
           triển khai (cả 50 trẻ + 5 fold nội bộ):
           .venv/bin/python scripts/choi_jobs.py make --seeds 40-44   (gộp vào jobs.json đã có)
    run    huấn luyện các job chưa xong (cần torch + GPU), chia việc cho nhiều GPU bằng --worker/--workers:
           python scripts/choi_jobs.py run --worker 0 --workers 2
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

OUT = Path("outputs/choi_jobs")


def job_id(subjects) -> str:
    return hashlib.sha1(",".join(map(str, sorted(int(s) for s in subjects))).encode()).hexdigest()[:12]


def make(args) -> None:
    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
    # gộp vào danh sách cũ: job đã có file điểm thì `run` bỏ qua
    jobs = json.loads((OUT / "jobs.json").read_text()) if (OUT / "jobs.json").exists() else {}

    def add(train_subjects, tag):
        tags = jobs.setdefault(job_id(train_subjects), {"train": sorted(int(s) for s in train_subjects), "tags": []})["tags"]
        if tag not in tags:
            tags.append(tag)

    def with_inner(df_tr, y_tr, tag):
        # cùng fold nội bộ với evaluate_system.run_rotation / run_assessment
        add(df_tr.subject, tag)
        for j, (tr, _) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)):
            add(df_tr.subject.iloc[tr], f"{tag}/inner{j}")

    a, b = (int(v) for v in args.seeds.split("-"))
    for seed in range(a, b + 1):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for k, (tr, _) in enumerate(cv.split(df.index.to_numpy(), y, groups), start=1):
            with_inner(df.iloc[tr], y[tr], f"seed{seed}/bucket{k}")
    with_inner(df, y, "full")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "jobs.json").write_text(json.dumps(jobs, indent=1))
    print(f"{len(jobs)} job -> {OUT / 'jobs.json'}")


def run(args) -> None:
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.pupil_seq import ProposedNet, chunked
    from scripts.exp_pupil_seq import CHUNK, predict, train

    jobs = json.loads((OUT / "jobs.json").read_text())
    # chỉ chia các job CHƯA có điểm, để các GPU nhận số việc đều nhau
    pending = [j for j in sorted(jobs) if not (OUT / "scores" / f"{j}.csv").exists()]
    todo = pending[args.worker::args.workers]
    T = np.load(args.trials)
    tsub, ty = T["subject"], T["y"]
    data = {k: v.cuda() for k, v in chunked(T["X"], CHUNK, torch.device("cpu")).items()}
    all_idx = np.arange(len(tsub))
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    for n, jid in enumerate(todo, start=1):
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
        agg.rename("score").to_csv(path)
        if "full" in jobs[jid]["tags"]:
            torch.save(model.state_dict(), OUT / "full_model.pt")
        print(f"[{args.worker}] {n}/{len(todo)} {jid} {jobs[jid]['tags'][0]} ({time.time() - t0:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "run"])
    ap.add_argument("--features", default="data/processed/features_v2_nowisc.csv")
    ap.add_argument("--trials", default="data/processed/choi_trials.npz")
    ap.add_argument("--seeds", default="40-44")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    make(args) if args.cmd == "make" else run(args)


if __name__ == "__main__":
    main()
