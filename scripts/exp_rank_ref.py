"""
Bản triển khai được của rank_mean.

rank_mean trong lưới thử nghiệm xếp hạng một trẻ SO VỚI CHÍNH CÁC TRẺ CÒN LẠI
trong cùng mẻ dữ liệu. Ngoài đời không có mẻ: trẻ đến khám từng em một. Con số
đo được theo kiểu đó là transductive — không rò rỉ nhãn, nhưng cao hơn mức thật
sự đạt được khi chạy đơn ca.

Ở đây thay bằng 'rank_ref': điểm của một trẻ là PHÂN VỊ của em trong phân bố
xác suất của NHÓM THAM CHIẾU (tập train của fold đó). Nhóm tham chiếu là thứ
cố định, lưu lại được cùng model, nên chạy đơn ca vẫn dùng được.

Đồng thời kiểm tra luôn: mỗi agent có thang xác suất riêng (Oculomotor hiếm khi
vượt 0,6). Chuyển sang phân vị đưa ba agent về cùng một thang — đó mới là lý do
cách gộp này ăn thua, chứ không phải bản thân việc xếp hạng.
"""

from __future__ import annotations

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from scripts.exp_combo import oof_probs, fuse, PRIOR
from scripts.exp_iiv_features import build_iiv

SEEDS = range(10, 40)


def rank_ref(P, folds, weighted=False):
    """Phân vị của từng agent so với phân bố tập train của chính fold đó."""
    R = np.zeros_like(P)
    for tr, te in folds:
        for j in range(P.shape[1]):
            ref = np.sort(P[tr, j])
            R[te, j] = np.searchsorted(ref, P[te, j], side="right") / len(ref)
    if weighted:
        w = np.broadcast_to(PRIOR, R.shape)
        return (R * w).sum(1) / w.sum(1)
    return R.mean(1)


def metrics(fused, y, folds):
    pred = np.zeros(len(y), int)
    for tr, te in folds:
        fpr, tpr, thr = roc_curve(y[tr], fused[tr])
        pred[te] = (fused[te] >= thr[int(np.argmax(tpr - fpr))]).astype(int)
    return (accuracy_score(y, pred), f1_score(y, pred), roc_auc_score(y, fused),
            max(accuracy_score(y, (fused >= t).astype(int)) for t in np.unique(fused)))


def main():
    df_all = pd.read_csv("data/processed/features.csv")
    df_all = df_all.merge(build_iiv("data/processed/trials.csv"),
                          on=["subject", "group"], how="left")
    df = df_all[df_all.label.notna()].reset_index(drop=True)
    df_on = df_all[df_all.group == "on-ADHD"].reset_index(drop=True)
    y = df.label.astype(int).to_numpy(); g = df.subject.to_numpy()

    runs = {}
    for use_iiv in (False, True):
        runs[use_iiv] = [oof_probs(df, df_on, y, g, s, use_iiv, 0.0) for s in SEEDS]
        print(f"  ..xong {'IIV' if use_iiv else 'gốc'}", flush=True)

    CFG = [
        (False, "w_current", "hệ hiện tại"),
        (True,  "w_current", "IIV, gộp như cũ"),
        (True,  "rank_batch", "IIV + rank theo mẻ (transductive)"),
        (True,  "rank_ref",   "IIV + rank theo nhóm tham chiếu"),
        (True,  "rank_ref_w", "IIV + rank tham chiếu, có prior"),
        (False, "rank_ref",   "rank tham chiếu, không IIV"),
    ]
    print(f"\nSeed 10-39 (30 seed, không dùng để chọn cấu hình)\n")
    print(f"{'Cấu hình':<36}{'ACC':>16}{'F1':>16}{'AUC':>16}{'trần':>8}")
    print("-" * 92)
    res = {}
    for use_iiv, kind, lab in CFG:
        M = []
        for P, F in runs[use_iiv]:
            if kind == "rank_ref":     f = rank_ref(P, F)
            elif kind == "rank_ref_w": f = rank_ref(P, F, weighted=True)
            elif kind == "rank_batch": f = fuse("rank_mean", P)
            else:                      f = fuse(kind, P)
            M.append(metrics(f, y, F))
        M = np.array(M); res[lab] = M
        print(f"{lab:<36}{M[:,0].mean():>10.3f} ±{M[:,0].std():<4.3f}"
              f"{M[:,1].mean():>10.3f} ±{M[:,1].std():<4.3f}"
              f"{M[:,2].mean():>10.3f} ±{M[:,2].std():<4.3f}{M[:,3].mean():>8.3f}", flush=True)

    base = res["hệ hiện tại"]
    print("\nSo cặp với hệ hiện tại:")
    for lab, M in res.items():
        if lab == "hệ hiện tại":
            continue
        line = f"  {lab:<36}"
        for i, nm in [(0, "ACC"), (1, "F1"), (2, "AUC")]:
            d = M[:, i] - base[:, i]
            p = wilcoxon(M[:, i], base[:, i]).pvalue if d.std() > 0 else 1.0
            line += f"  {nm} {d.mean():+.3f} ({(d>0).sum():2d}/30, p={p:.4f})"
        print(line)


if __name__ == "__main__":
    main()
