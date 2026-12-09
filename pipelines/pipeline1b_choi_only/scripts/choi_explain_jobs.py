"""
Huấn luyện LẠI một số job Choi (scripts/choi_jobs.py) — lần này LƯU trọng số — rồi giải thích điểm Choi theo pha
(core/pupil_explain.py) cho mọi trẻ KHÔNG thuộc tập train của job (trẻ mạng chưa thấy). Chạy trên Kaggle (GPU).

Huấn luyện y hệt choi_jobs.run (cùng seed = int(job_id[:6], 16), cùng train / số epoch), nên điểm mới phải gần trùng
file điểm cũ; mỗi job ghi cả điểm mới để kiểm tra (GPU không tất định nên lệch nhỏ là bình thường).

Mốc so sánh lấy từ trial Ctrl của CHÍNH tập train của job (không dùng trẻ đang được giải thích):
  ctrl_trials (mốc CHÍNH: K trial Ctrl thật cùng tải), ctrl_trials_b (K trial khác, rút độc lập — đo độ nhạy theo
  mốc), mask (câu hỏi khác: thông tin riêng của pha). ctrl_mean (đường trung bình Ctrl) đã bỏ: lượt v5 cho thấy mạng
  chấm đường trung bình 0,07 trong khi trial Ctrl thật 0,33 — đường trơn nằm ngoài phân phối, thổi phồng encoding.
Thêm: Δ khi đưa RIÊNG từng pha về mốc (deletion test, trung bình qua K mốc) và Shapley của một mạng khởi tạo
ngẫu nhiên (sanity check).

--models DIR: nạp trọng số đã lưu (DIR/<job>.pt) thay vì train — chỉ chạy phần giải thích.

Đầu ra mỗi job: outputs/choi_explain/models/<job>.pt, scores/<job>.csv, phi/<job>.npz

    python scripts/choi_explain_jobs.py --tags seed40/bucket1 --worker 0 --workers 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import pupil_explain as PE  # noqa: E402
from core.pupil_seq import ProposedNet, chunked  # noqa: E402
from scripts.exp_pupil_seq import CHUNK, predict, train  # noqa: E402

JOBS = Path("outputs/choi_jobs/jobs.json")
OUT = Path("outputs/choi_explain")


def select(jobs: dict, prefixes: list[str]) -> list[str]:
    return sorted(j for j, v in jobs.items() if any(t == p or t.startswith(p + "/") for t in v["tags"] for p in prefixes))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="", help="tiền tố tag, phân tách bởi dấu phẩy (vd seed40/bucket1)")
    ap.add_argument("--ids", default="", help="job id, phân tách bởi dấu phẩy (thay cho --tags)")
    ap.add_argument("--smoke", default="", help="chạy thử trên CPU: nạp trọng số từ file này thay vì train, "
                                               "chỉ 1 trẻ × 6 trial, ghi vào outputs/choi_explain_smoke")
    ap.add_argument("--models", default="", help="thư mục trọng số đã lưu: bỏ qua train")
    ap.add_argument("--out", default="outputs/choi_explain")
    ap.add_argument("--trials", default="data/processed/choi_trials.npz")
    ap.add_argument("--meta", default="data/processed/choi_trials_meta.csv")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--k-ctrl", type=int, default=10)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    global OUT
    OUT = Path(args.out)
    jobs = json.loads(JOBS.read_text())
    ids = args.ids.split(",") if args.ids else select(jobs, args.tags.split(","))
    todo = sorted(ids)[args.worker::args.workers]
    if args.smoke:
        OUT = Path("outputs/choi_explain_smoke")
    T = np.load(args.trials)
    X, tsub, ty = T["X"], T["subject"], T["y"]
    load = pd.read_csv(args.meta).load.to_numpy().astype(int)
    assert len(load) == len(X)
    dev = torch.device("cpu" if args.smoke else "cuda")
    data = None if (args.smoke or args.models) else {k: v.cuda() for k, v in chunked(X, CHUNK, torch.device("cpu")).items()}
    for d in ("models", "scores", "phi"):
        (OUT / d).mkdir(parents=True, exist_ok=True)

    for n, jid in enumerate(todo, start=1):
        if (OUT / "phi" / f"{jid}.npz").exists():
            continue
        t0 = time.time()
        seed = int(jid[:6], 16)
        train_subj = np.array(jobs[jid]["train"])
        torch.manual_seed(seed)
        model = ProposedNet(CHUNK, rec_out="seq", t=80).to(dev)
        if args.smoke or args.models:
            src = args.smoke or str(Path(args.models) / f"{jid}.pt")
            model.load_state_dict(torch.load(src, map_location=dev))
        else:
            train(model, data, ty, np.where(np.isin(tsub, train_subj))[0], args.epochs, seed=seed)
            torch.save(model.state_dict(), OUT / "models" / f"{jid}.pt")
            p = predict(model, data, np.arange(len(tsub)))
            pd.DataFrame({"subject": tsub, "p": p}).groupby("subject").p.mean().rename("score").to_csv(
                OUT / "scores" / f"{jid}.csv")
        t_train = time.time() - t0

        model.eval()
        torch.manual_seed(seed + 1)
        rand = ProposedNet(CHUNK, rec_out="seq", t=80).to(dev).eval()
        rng, rng_b = np.random.default_rng(seed), np.random.default_rng(seed + 7)
        pool = np.isin(tsub, train_subj) & (ty == 0)
        Xc, lc = X[pool], load[pool]
        test = np.flatnonzero(~np.isin(tsub, train_subj))
        if args.smoke:
            test = test[tsub[test] == tsub[test][0]][:6]
        parts = []
        # từng trẻ một: 64 tổ hợp × ~140 trial × 8000 mẫu ≈ 0,3 GB thay vì vài GB cho cả tập test
        for s in np.unique(tsub[test]):
            rows = test[tsub[test] == s]
            x, ld = X[rows], load[rows]
            B = {"ctrl_trials": PE.ctrl_trial_baselines(Xc, lc, ld, args.k_ctrl, rng),
                 "ctrl_trials_b": PE.ctrl_trial_baselines(Xc, lc, ld, args.k_ctrl, rng_b),
                 "mask": [np.full_like(x, np.nan)]}
            o = {"row": rows, "subject": tsub[rows]}
            for b, bl in B.items():
                for k, v in PE.phase_shapley(model, x, bl, dev).items():
                    o[f"{b}__{k}"] = v.astype(np.float32)
            o["ctrl_trials__deletion"] = np.mean([PE.single_phase_effect(model, x, bl, dev)
                                                  for bl in B["ctrl_trials"]], axis=0).astype(np.float32)
            o["random__phi"] = PE.phase_shapley(rand, x, B["ctrl_trials"][:2], dev)["phi"].astype(np.float32)
            parts.append(o)
        out = {k: np.concatenate([o[k] for o in parts]) for k in parts[0]} if parts else {"row": test}
        np.savez_compressed(OUT / "phi" / f"{jid}.npz", **out)
        print(f"[{args.worker}] {n}/{len(todo)} {jid} {jobs[jid]['tags'][0]} train {t_train:.0f}s · "
              f"giải thích {test.size} trial {time.time() - t0 - t_train:.0f}s", flush=True)


if __name__ == "__main__":
    main()
