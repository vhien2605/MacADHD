"""
Chốt cấu hình: rank theo nhóm tham chiếu nâng ACC nhưng hạ AUC ~0,01.

Thử xem có giữ được cả hai không:
  hybrid   = trung bình của điểm gộp có trọng số (giữ AUC) và phân vị (giữ ACC)
  + on-med = thêm phiên on-medication vào train (đã biết là nâng AUC)
"""

from __future__ import annotations

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from scripts.exp_combo import oof_probs, fuse
from scripts.exp_iiv_features import build_iiv
from scripts.exp_rank_ref import rank_ref, metrics

SEEDS = range(10, 40)


def main():
    df_all = pd.read_csv("data/processed/features.csv")
    df_all = df_all.merge(build_iiv("data/processed/trials.csv"),
                          on=["subject", "group"], how="left")
    df = df_all[df_all.label.notna()].reset_index(drop=True)
    df_on = df_all[df_all.group == "on-ADHD"].reset_index(drop=True)
    y = df.label.astype(int).to_numpy(); g = df.subject.to_numpy()

    runs = {}
    for use_iiv, w_on in [(False, 0.0), (True, 0.0), (True, 0.5)]:
        runs[(use_iiv, w_on)] = [oof_probs(df, df_on, y, g, s, use_iiv, w_on) for s in SEEDS]
        print(f"  ..xong {'IIV' if use_iiv else 'gốc'} on-med={w_on}", flush=True)

    def hybrid(P, F):
        return 0.5 * fuse("w_current", P) + 0.5 * rank_ref(P, F)

    CFG = [
        ((False, 0.0), lambda P, F: fuse("w_current", P), "hệ hiện tại"),
        ((True, 0.0),  lambda P, F: rank_ref(P, F),       "IIV + phân vị"),
        ((True, 0.0),  hybrid,                            "IIV + lai (trọng số + phân vị)"),
        ((True, 0.5),  lambda P, F: rank_ref(P, F),       "IIV + on-med + phân vị"),
        ((True, 0.5),  hybrid,                            "IIV + on-med + lai"),
    ]
    print(f"\nSeed 10-39\n")
    print(f"{'Cấu hình':<34}{'ACC':>16}{'F1':>16}{'AUC':>16}{'trần':>8}")
    print("-" * 90)
    res = {}
    for key, fn, lab in CFG:
        M = np.array([metrics(fn(P, F), y, F) for P, F in runs[key]])
        res[lab] = M
        print(f"{lab:<34}{M[:,0].mean():>10.3f} ±{M[:,0].std():<4.3f}"
              f"{M[:,1].mean():>10.3f} ±{M[:,1].std():<4.3f}"
              f"{M[:,2].mean():>10.3f} ±{M[:,2].std():<4.3f}{M[:,3].mean():>8.3f}", flush=True)

    base = res["hệ hiện tại"]
    print("\nSo cặp với hệ hiện tại:")
    for lab, M in res.items():
        if lab == "hệ hiện tại":
            continue
        line = f"  {lab:<34}"
        for i, nm in [(0, "ACC"), (1, "F1"), (2, "AUC")]:
            d = M[:, i] - base[:, i]
            p = wilcoxon(M[:, i], base[:, i]).pvalue if d.std() > 0 else 1.0
            line += f"  {nm} {d.mean():+.3f} ({(d>0).sum():2d}/30, p={p:.4f})"
        print(line)


if __name__ == "__main__":
    main()
