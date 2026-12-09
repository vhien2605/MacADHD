"""
Kiểm chứng lại lựa chọn trên BỘ SEED CHƯA TỪNG DÙNG.

Cấu hình 'IIV + on-med + rank_mean' được chọn ra từ 24 cấu hình trên seed 0-9.
Chọn cái tốt nhất trong 24 rồi báo p-value của chính nó là gian lận — p=0,010
với 24 phép so sánh chỉ còn ~0,24 sau hiệu chỉnh Bonferroni.

Nên ở đây chạy lại trên seed 10-39 (30 seed hoàn toàn mới) và coi đó là số liệu
báo cáo. Nếu mức tăng biến mất thì lựa chọn kia chỉ là may mắn khi chọn.
"""

from __future__ import annotations

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from scripts.exp_combo import oof_probs, fuse, metrics
from scripts.exp_iiv_features import build_iiv

SEEDS = range(10, 40)
CONFIGS = [
    (False, 0.0, "w_current", "hệ hiện tại"),
    (False, 0.0, "rank_mean", "chỉ đổi tầng gộp"),
    (True,  0.0, "w_current", "chỉ thêm IIV"),
    (True,  0.0, "rank_mean", "IIV + rank_mean"),
    (True,  0.5, "rank_mean", "IIV + on-med + rank_mean"),
]


def main():
    df_all = pd.read_csv("data/processed/features.csv")
    df_all = df_all.merge(build_iiv("data/processed/trials.csv"), on=["subject", "group"], how="left")
    df = df_all[df_all.label.notna()].reset_index(drop=True)
    df_on = df_all[df_all.group == "on-ADHD"].reset_index(drop=True)
    y = df.label.astype(int).to_numpy(); g = df.subject.to_numpy()

    cache = {}
    for use_iiv, w_on in {(u, w) for u, w, _, _ in CONFIGS}:
        cache[(use_iiv, w_on)] = [oof_probs(df, df_on, y, g, s, use_iiv, w_on) for s in SEEDS]
        print(f"  ..xong {'IIV' if use_iiv else 'gốc'} on-med={w_on}", flush=True)

    print(f"\nSeed {SEEDS.start}-{SEEDS.stop-1} ({len(list(SEEDS))} seed mới, chưa dùng để chọn)\n")
    print(f"{'Cấu hình':<24}{'ACC':>16}{'F1':>16}{'AUC':>16}{'trần ACC':>10}")
    print("-" * 82)
    res = {}
    for use_iiv, w_on, kind, lab in CONFIGS:
        M = np.array([metrics(fuse(kind, P), y, F) for P, F in cache[(use_iiv, w_on)]])
        res[lab] = M
        print(f"{lab:<24}{M[:,0].mean():>10.3f} ±{M[:,0].std():<4.3f}"
              f"{M[:,1].mean():>10.3f} ±{M[:,1].std():<4.3f}"
              f"{M[:,2].mean():>10.3f} ±{M[:,2].std():<4.3f}{M[:,3].mean():>10.3f}")

    base = res["hệ hiện tại"]
    print("\nSo cặp với hệ hiện tại (cùng bộ fold):")
    for lab, M in res.items():
        if lab == "hệ hiện tại":
            continue
        for i, name in [(0, "ACC"), (1, "F1 "), (2, "AUC")]:
            d = M[:, i] - base[:, i]
            p = wilcoxon(M[:, i], base[:, i]).pvalue if d.std() > 0 else 1.0
            print(f"  {lab:<22} {name} {d.mean():+.4f}  thắng {(d>0).sum():2d}/{len(d)}  p={p:.4f}")


if __name__ == "__main__":
    main()
