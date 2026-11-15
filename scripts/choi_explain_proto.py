"""
Thử CƠ CHẾ giải thích điểm Choi theo pha (core/pupil_explain.py) với outputs/choi_jobs/full_model.pt trên CPU.

full_model.pt học trên cả 50 trẻ, nên đây là giải thích trẻ mà mạng ĐÃ thấy: chỉ dùng để xem cơ chế (đóng góp có
rõ không, ba mốc có đồng thuận không, có cộng đúng không), KHÔNG dùng để kết luận về độ trung thực trên trẻ mới.

Mỗi trẻ lấy tối đa --n-trials trial (chia đều theo tải). Đo:
  additivity     mean f(x) − [mean f(mốc) + Σ Φ] ≈ 0
  baseline       Spearman giữa vector Φ (6 pha) của ba mốc; pha đứng đầu có trùng không
  deletion       Δ_k khi đưa RIÊNG pha k về mốc: cùng dấu với Φ_k? tương quan Φ ↔ Δ qua 6 pha
  half-split     Φ từ hai nửa trial rời nhau: Spearman (ổn định theo trial)
  randomized     mạng khởi tạo ngẫu nhiên (cùng kiến trúc): Spearman Φ_thật ↔ Φ_ngẫu nhiên (phải thấp)
  logit          Spearman Φ trên xác suất ↔ trên logit

    CUDA_VISIBLE_DEVICES= ../paper_reimpl/.venv_dl/bin/python -W ignore scripts/choi_explain_proto.py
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
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import pupil_explain as PE  # noqa: E402
from core.pupil_seq import ProposedNet  # noqa: E402

OUT = Path("outputs/choi_explain/proto")
NAMES = [p[0] for p in PE.PHASES]


def rho(a, b) -> float:
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else float("nan")


def child_scores(model, X, subj, device) -> pd.Series:
    p, _ = PE._proba(model, X, device)
    return pd.Series(p, index=subj).groupby(level=0).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", default="data/processed/choi_trials.npz")
    ap.add_argument("--meta", default="data/processed/choi_trials_meta.csv")
    ap.add_argument("--model", default="outputs/choi_jobs/full_model.pt")
    ap.add_argument("--n-trials", type=int, default=40)
    ap.add_argument("--k-ctrl", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = torch.device("cpu")
    rng = np.random.default_rng(0)

    T = np.load(args.trials)
    X, subj = T["X"], T["subject"]
    meta = pd.read_csv(args.meta)
    load = meta.load.to_numpy().astype(int)
    is_ctrl = (meta.group == "Ctrl").to_numpy()

    model = ProposedNet(PE.CHUNK, rec_out="seq", t=80)
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()
    torch.manual_seed(123)
    rand = ProposedNet(PE.CHUNK, rec_out="seq", t=80).eval()

    t0 = time.time()
    sc = child_scores(model, X, subj, dev)
    grp = meta.groupby("subject").group.first()
    print(f"điểm 50 trẻ ({time.time() - t0:.0f}s)")
    adhd = sc[grp[sc.index] != "Ctrl"].sort_values()
    ctrl = sc[grp[sc.index] == "Ctrl"].sort_values()
    mid = (sc - 0.5).abs().sort_values()
    picks = list(dict.fromkeys([adhd.index[-1], adhd.index[0], ctrl.index[0], ctrl.index[-1], *mid.index[:2]]))
    print("trẻ chọn:", {int(s): (grp[s], round(float(sc[s]), 3)) for s in picks})

    rows, per_child = [], {}
    for s in picks:
        t1 = time.time()
        idx = np.flatnonzero(subj == s)
        take = np.concatenate([rng.permutation(idx[load[idx] == l])[: args.n_trials // 2] for l in (1, 2)])
        x, ld = X[take], load[take]
        pool = is_ctrl & (subj != s)
        Xc, lc = X[pool], load[pool]

        B_mask = np.full_like(x, np.nan)
        B_mean = PE.ctrl_mean_baseline(Xc, lc, ld)
        B_trials = PE.ctrl_trial_baselines(Xc, lc, ld, args.k_ctrl, rng)
        R = {"mask": PE.phase_shapley(model, x, [B_mask], dev),
             "ctrl_mean": PE.phase_shapley(model, x, [B_mean], dev),
             "ctrl_trials": PE.phase_shapley(model, x, B_trials, dev)}
        D = {"mask": PE.single_phase_effect(model, x, B_mask, dev),
             "ctrl_mean": PE.single_phase_effect(model, x, B_mean, dev)}
        Rr = PE.phase_shapley(rand, x, [B_mean], dev)

        Phi = {b: r["phi"].mean(0) for b, r in R.items()}
        row = {"subject": int(s), "group": grp[s], "score_full_model": float(sc[s]),
               "f_sample": float(R["mask"]["full"].mean())}
        for b, r in R.items():
            row[f"base_{b}"] = float(r["base"].mean())
            row[f"additivity_err_{b}"] = float(r["full"].mean() - r["base"].mean() - Phi[b].sum())
            row[f"top_{b}"] = NAMES[int(np.argmax(np.abs(Phi[b])))]
        row["rho_mask_vs_mean"] = rho(Phi["mask"], Phi["ctrl_mean"])
        row["rho_mean_vs_trials"] = rho(Phi["ctrl_mean"], Phi["ctrl_trials"])
        row["rho_mask_vs_trials"] = rho(Phi["mask"], Phi["ctrl_trials"])
        for b in ("mask", "ctrl_mean"):
            d = D[b].mean(0)
            row[f"deletion_sign_agree_{b}"] = float(np.mean(np.sign(d) == np.sign(Phi[b])))
            row[f"deletion_corr_{b}"] = float(np.corrcoef(d, Phi[b])[0, 1])
            k = int(np.argmax(np.abs(Phi[b])))
            row[f"deletion_top_vs_rest_{b}"] = float(abs(d[k]) / (np.abs(np.delete(d, k)).mean() + 1e-9))
        h = len(take) // 2
        perm = rng.permutation(len(take))
        a, b_ = perm[:h], perm[h:]
        row["rho_half_split"] = rho(R["ctrl_mean"]["phi"][a].mean(0), R["ctrl_mean"]["phi"][b_].mean(0))
        row["rho_logit_vs_prob"] = rho(R["ctrl_mean"]["phi"].mean(0), R["ctrl_mean"]["phi_logit"].mean(0))
        row["rho_real_vs_random_model"] = rho(Phi["ctrl_mean"], Rr["phi"].mean(0))
        rows.append(row)
        per_child[int(s)] = {b: dict(zip(NAMES, np.round(v, 4).tolist())) for b, v in Phi.items()} | {
            "random_model": dict(zip(NAMES, np.round(Rr["phi"].mean(0), 4).tolist())),
            "by_load": {int(l): dict(zip(NAMES, np.round(R["ctrl_mean"]["phi"][ld == l].mean(0), 4).tolist()))
                        for l in (1, 2)}}
        print(f"trẻ {s} ({grp[s]}, điểm {sc[s]:.2f}) xong {time.time() - t1:.0f}s | Φ ctrl_mean "
              + " ".join(f"{n}={v:+.3f}" for n, v in zip(NAMES, Phi["ctrl_mean"])), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    (OUT / "phi.json").write_text(json.dumps(per_child, indent=1, ensure_ascii=False))
    pd.set_option("display.width", 250)
    print(df.T.to_string())


if __name__ == "__main__":
    main()
