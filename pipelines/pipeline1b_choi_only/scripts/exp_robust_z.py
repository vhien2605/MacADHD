"""
z của Specialist nên tính thế nào? So 4 cách, không gọi LLM. Kết luận: rank (mặc định mới).

Vấn đề đã thấy ở trẻ 43: Specialist tính z so với Ctrl của fold train (~18 trẻ). Khi bucket test
lấy đi vài Ctrl ở đuôi cao, SD của nhóm còn lại tụt mạnh -> z bị phóng đại (+5,40 so với +1,62
khi so với cả 22 Ctrl).

Với mọi trẻ x 9 đặc trưng định vị x seed 40-42, so bốn cách:
  meansd      z = (x - mean) / SD                                   (cũ)
  robust      z = (x - median) / (1,4826 · MAD)
  log_meansd  meansd sau log1p cho đặc trưng không âm
  rank        z = Φ⁻¹(vị trí trong nhóm tham chiếu)                  (mới)
Mỗi cách tính z hai lần: theo Ctrl của fold train (thứ Specialist thật sự dùng) và theo cả
22 Ctrl (tham chiếu của bộ kiểm toán). Cách tốt là cách mà hai z này GẦN NHAU — tức con số
Board nhận ít phụ thuộc vào việc bucket test lấy đi những trẻ nào.

    .venv/bin/python scripts/exp_robust_z.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.specialist import LOCALIZED_METRICS, z_of      # noqa: E402
from scripts._bench import load_features                    # noqa: E402

SEEDS = [40, 41, 42]
METHODS = ("meansd", "robust", "rank", "log_meansd")


def zscore(v: float, ref, how: str) -> float:
    if how == "log_meansd":   # chỉ log khi đặc trưng không âm; còn lại như meansd
        ref = pd.Series(ref, dtype=float).dropna().to_numpy()
        if np.nanmin(np.append(ref, v)) >= 0:
            ref, v = np.log1p(ref * 100), np.log1p(v * 100)
        how = "meansd"
    return z_of(v, ref, how)


def main():
    df, y, g = load_features()
    ctrl_all = df[df.group == "Ctrl"]
    rows = []
    for seed in SEEDS:
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df.index.to_numpy(), y, g):
            ctr = df.iloc[tr]
            ctr = ctr[ctr.group == "Ctrl"]
            for pos in te:
                r = df.iloc[pos]
                for f in LOCALIZED_METRICS:
                    v = r[f]
                    if not np.isfinite(v):
                        continue
                    out = {"seed": seed, "subject": int(r.subject), "label": int(r.label), "feature": f}
                    for how in METHODS:
                        out[f"{how}_train"] = zscore(v, ctr[f], how)
                        out[f"{how}_all"] = zscore(v, ctrl_all[f], how)
                    rows.append(out)
    d = pd.DataFrame(rows)
    print(f"{len(d)} cặp (trẻ x đặc trưng) · {len(SEEDS)} seed\n")
    print(f"{'':10s}{'|z_train − z_all| TV':>22s}{'P90':>8s}{'max':>8s}{'ca ⚠ (≥1 & ≥1,5 lần)':>24s}{'đổi dấu':>9s}")
    for how in METHODS:
        a, b = d[f"{how}_train"], d[f"{how}_all"]
        gap = (a - b).abs()
        warn = ((a.abs() - b.abs() >= 1) & (a.abs() >= 1.5 * b.abs())).sum()
        flip = ((np.sign(a) != np.sign(b)) & (a.abs() >= 0.5) & (b.abs() >= 0.5)).sum()
        print(f"{how:12s}{gap.median():>20.3f}{gap.quantile(.9):>8.2f}{gap.max():>8.2f}{warn:>18d} / {len(d)}{flip:>9d}")
    print("\nTheo đặc trưng — trung vị |z_train − z_all|:")
    t = pd.DataFrame({how: (d[f"{how}_train"] - d[f"{how}_all"]).abs() for how in METHODS}).assign(feature=d.feature)
    print(t.groupby("feature").median().round(3).to_string())
    # tách nhóm có phân biệt không (AUC của |z| theo nhãn) — sửa không được làm mất tín hiệu
    from sklearn.metrics import roc_auc_score
    print("\nAUC ADHD vs Ctrl của z_train (tín hiệu Board nhận), trung bình qua đặc trưng:")
    for how in METHODS:
        aucs = [roc_auc_score(g_.label, g_[f"{how}_train"]) for _, g_ in d.groupby(["seed", "feature"])]
        aucs = [max(a, 1 - a) for a in aucs]
        print(f"  {how:8s} {np.mean(aucs):.3f}")
    z43 = d[(d.seed == 40) & (d.subject == 43)].set_index("feature")
    print("\nTrẻ 43 (seed 40):")
    print(z43[[f"{h}_{k}" for h in METHODS for k in ("train", "all")]].round(2).to_string())
    d.to_csv("outputs/exp_mas_trace_macdys/robust_z_compare.csv", index=False)


if __name__ == "__main__":
    main()
