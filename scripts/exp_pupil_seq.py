"""
Thử nghiệm: kênh đồng tử dạng chuỗi của Choi et al. (2023) trên ĐÚNG bộ fold của evaluate_system.py
(StratifiedGroupKFold 5 bucket theo Subject, cùng thứ tự 50 trẻ trong features.csv, cùng seed).

Mỗi (seed, bucket): huấn luyện core/pupil_seq.ProposedNet trên mọi trial của trẻ thuộc 4 bucket train,
chấm điểm trẻ ở bucket test = trung bình xác suất ADHD qua các trial của trẻ. Ghi
outputs/exp_paper_pupil/choi_scores.csv (chạy tiếp được nếu bị ngắt). So sánh / hợp nhất với
Pupillometry agent hiện tại: scripts/exp_paper_pupil.py.

Cần torch + GPU (dùng venv ../paper_reimpl/.venv_dl):
    ../paper_reimpl/.venv_dl/bin/python scripts/exp_pupil_seq.py --seeds 40-44 --epochs 20
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.pupil_seq import IMP_WEIGHT, ProposedNet, build_trials, chunked   # noqa: E402

CHUNK = 100
OUT = Path("outputs/exp_paper_pupil")


class _View(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, m, df, db):
        logits, _, aux = self.model(x, m, df, db)
        return logits, aux


def train(model, data, y, idx, epochs, batch=16, lr=1e-3, wd=1e-3, seed=0):
    """Như bài: Adam, batch 16, lr × 0,95^epoch, weight decay 0,001. CUDA graph chỉ để chạy nhanh."""
    model.train()
    take = lambda b: [data[k][b] for k in ("x", "m", "df", "db")]
    view = torch.cuda.make_graphed_callables(_View(model), tuple(take(torch.as_tensor(idx[:batch], device="cuda"))))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.95 ** e)
    g = torch.Generator().manual_seed(seed)
    yt = torch.as_tensor(y, device="cuda")
    for _ in range(epochs):
        model.train()
        perm = idx[torch.randperm(len(idx), generator=g).numpy()]
        for i in range(0, len(perm) - batch + 1, batch):
            b = torch.as_tensor(np.sort(perm[i:i + batch]), device="cuda")
            logits, aux = view(*take(b))
            loss = F.cross_entropy(logits, yt[b]) + IMP_WEIGHT * aux
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()


@torch.no_grad()
def predict(model, data, idx, bs=256):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        b = torch.as_tensor(idx[i:i + bs], device="cuda")
        logits, _, _ = model(*[data[k][b] for k in ("x", "m", "df", "db")])
        out.append(torch.softmax(logits, 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--trials", default="data/processed/choi_trials.npz")
    ap.add_argument("--mat", default="../dataset/Pupil_dataset.mat")
    ap.add_argument("--seeds", default="40-44")
    ap.add_argument("--buckets", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    if not Path(args.trials).exists():
        from core.loader import Mat73Reader
        X, y, s, g = build_trials(Mat73Reader(args.mat))
        np.savez_compressed(args.trials, X=X, y=y, subject=s, group=g)
    T = np.load(args.trials)
    tsub, ty = T["subject"], T["y"]
    data = {k: v.cuda() for k, v in chunked(T["X"], CHUNK, torch.device("cpu")).items()}

    # cùng bảng, cùng thứ tự, cùng cách chia với scripts/evaluate_system.py
    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()
    assert set(groups) == set(tsub), "trẻ trong features.csv và Task_epocs không khớp"
    for sid, lab in zip(groups, y):
        assert (ty[tsub == sid] == lab).all()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"choi_scores_e{args.epochs}.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["seed", "bucket"])
    a, b = (int(v) for v in args.seeds.split("-"))
    for seed in range(a, b + 1):
        cv = StratifiedGroupKFold(args.buckets, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(cv.split(df.index.to_numpy(), y, groups), start=1):
            if ((done.seed == seed) & (done.bucket == k)).any():
                continue
            t0 = time.time()
            tr_idx = np.where(np.isin(tsub, groups[tr]))[0]
            te_idx = np.where(np.isin(tsub, groups[te]))[0]
            torch.manual_seed(seed * 100 + k)
            model = ProposedNet(CHUNK, rec_out="seq", t=data["x"].shape[1]).cuda()
            train(model, data, ty, tr_idx, args.epochs, seed=seed * 100 + k)
            p = predict(model, data, te_idx)
            agg = pd.DataFrame({"subject": tsub[te_idx], "p": p}).groupby("subject").p.agg(["mean", "size"])
            rows = pd.DataFrame({"seed": seed, "bucket": k, "subject": agg.index, "score": agg["mean"].values,
                                 "n_trials": agg["size"].values})
            done = pd.concat([done, rows], ignore_index=True)
            done.to_csv(path, index=False)
            from sklearn.metrics import roc_auc_score
            lab = dict(zip(groups, y))
            auc = roc_auc_score([lab[s] for s in rows.subject], rows.score) if rows.subject.map(lab).nunique() > 1 else float("nan")
            print(f"seed {seed} bucket {k}: {len(te)} trẻ, AUC trong bucket {auc:.3f}  ({time.time() - t0:.0f} s)",
                  flush=True)


if __name__ == "__main__":
    main()
