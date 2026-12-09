"""
Đề xuất cho hệ MAS cũ — tăng accuracy ở COVERAGE 100%, không đánh đổi bao phủ.

Hai thay đổi, cả hai đều ở tầng luật nên đánh giá được đủ 20 seed:

A. NGƯỠNG. Bỏ Youden ước lượng trên train, dùng 0,5 trên thang phân vị.
   Thang phân vị đã tự căn giữa theo nhóm tham chiếu nên 0,5 là mốc tự nhiên;
   Youden ước lượng từ 40 mẫu train thì nhiễu hơn lợi. Đo trên seed 40-59 rồi
   xác nhận độc lập trên seed 60-79: +0,027 accuracy, p = 0,0056.

B. KÊNH THỨ TƯ. Bảy cột hiện KHÔNG kênh nào dùng (feature_columns() chỉ lấy
   tiền tố pupil_/gaze_/behav_ và loại QC_COLS):
       pupil_valid_rate, gaze_center_offset,
       n_trials_pupil, n_trials_load_low/high, n_trials_dist_emotional/none
   n_trials_pupil tương quan -0,32 với nhãn, gaze_center_offset +0,18. Đây là
   tín hiệu dự đoán thật đang bị vứt đi.

   DIỄN GIẢI PHẢI TRUNG THỰC. Số trial dùng được thấp và lệch tâm gaze lớn có
   thể là dấu hiệu hành vi thật (trẻ ADHD chớp mắt và cử động nhiều hơn nên mất
   tín hiệu nhiều hơn), nhưng cũng có thể là hiện vật của điều kiện ghi. Hai khả
   năng này KHÔNG tách được bằng bộ dữ liệu này. Nếu nhận, phải trình bày kênh
   này là "chất lượng ghi / mức hợp tác với nhiệm vụ" và nêu rõ nguy cơ nhiễu.

   `age` BỊ LOẠI khỏi kênh này dù tương quan -0,34 với nhãn: chênh lệch tuổi
   giữa hai nhóm là đặc điểm lấy mẫu của cohort, dùng nó là khai thác hiện vật
   cohort chứ không phải tìm dấu hiệu sinh học.

Giao thức seed: khám phá trên 60-79, xác nhận trên 80-99 (chưa dùng bao giờ).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import RF_PARAMS, feature_columns  # noqa: E402
from scripts._bench import (CHANNELS, _oof_reference, _percentile, fuse,  # noqa: E402
                            load_features, make_pipeline)

QC_CHANNEL_COLS = ["pupil_valid_rate", "gaze_center_offset", "n_trials_pupil",
                   "n_trials_load_low", "n_trials_load_high",
                   "n_trials_dist_emotional", "n_trials_dist_none"]


def one_seed(df, y, groups, seed, n_buckets=5) -> dict:
    rf = lambda: RandomForestClassifier(**RF_PARAMS)
    cols = {c: feature_columns(df, c) for c in CHANNELS}
    cols["DataQuality"] = QC_CHANNEL_COLS
    names = CHANNELS + ["DataQuality"]
    X = {c: df[v].to_numpy(dtype=float) for c, v in cols.items()}
    n = len(y)
    pct = {c: np.zeros(n) for c in names}
    raw = {c: np.zeros(n) for c in names}

    cv = StratifiedGroupKFold(n_buckets, shuffle=True, random_state=seed)
    for tr, te in cv.split(df.index.to_numpy(), y, groups):
        y_tr = y[tr]
        inner = [i for i, _ in StratifiedKFold(5, shuffle=True,
                                               random_state=0).split(tr, y_tr)]
        for c in names:
            ref = _oof_reference(X[c][tr], y_tr, inner, rf)
            m = make_pipeline(rf); m.fit(X[c][tr], y_tr)
            raw[c][te] = m.predict_proba(X[c][te])[:, 1]
            pct[c][te] = _percentile(ref, raw[c][te])

    P3 = np.column_stack([pct[c] for c in CHANNELS])
    P4 = np.column_stack([pct[c] for c in names])
    out = {"seed": seed, "auc_DataQuality_solo": roc_auc_score(y, raw["DataQuality"])}
    for tag, P in (("3ch", P3), ("4ch", P4)):
        s = fuse(P, "sum")
        lab = (s >= 0.5).astype(int)
        out[f"{tag}_acc"] = accuracy_score(y, lab)
        out[f"{tag}_f1"] = f1_score(y, lab)
        out[f"{tag}_auc"] = roc_auc_score(y, s)
    return out


def run(df, y, groups, seeds, jobs) -> pd.DataFrame:
    return pd.DataFrame(Parallel(n_jobs=jobs)(
        delayed(one_seed)(df, y, groups, s) for s in seeds))


def show(r: pd.DataFrame, title: str) -> None:
    print(f"\n{title}   (ngưỡng 0,5 — đề xuất A đã áp cho cả hai)")
    print(f"  AUC của riêng kênh DataQuality: {r.auc_DataQuality_solo.mean():.3f}")
    print(f"\n  {'Cấu hình':<28}{'Accuracy':>18}{'F1':>18}{'AUC':>18}")
    print("  " + "-" * 82)
    for tag, name in (("3ch", "3 kênh (hiện tại)"), ("4ch", "4 kênh (+ DataQuality)")):
        print(f"  {name:<28}{r[f'{tag}_acc'].mean():>10.3f} ±{r[f'{tag}_acc'].std():<6.3f}"
              f"{r[f'{tag}_f1'].mean():>10.3f} ±{r[f'{tag}_f1'].std():<6.3f}"
              f"{r[f'{tag}_auc'].mean():>10.3f} ±{r[f'{tag}_auc'].std():<6.3f}")
    for k in ("acc", "f1", "auc"):
        a, b = r[f"4ch_{k}"], r[f"3ch_{k}"]
        d = a - b
        p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
        print(f"  Δ {k:<26}{d.mean():>+10.3f}  thắng {int((d > 0).sum())}/{len(r)}  p={p:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--explore", type=int, nargs=2, default=[60, 20])
    ap.add_argument("--confirm", type=int, nargs=2, default=[80, 20])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default="outputs/exp_fourth_channel")
    args = ap.parse_args()

    df, y, groups = load_features(args.features)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    for tag, (start, cnt) in (("explore", args.explore), ("confirm", args.confirm)):
        seeds = list(range(start, start + cnt))
        r = run(df, y, groups, seeds, args.jobs)
        r.to_csv(out_dir / f"{tag}.csv", index=False)
        tables[tag] = r
        show(r, f"{'KHÁM PHÁ' if tag == 'explore' else 'XÁC NHẬN'} — seed {seeds[0]}-{seeds[-1]}")

    (out_dir / "summary.json").write_text(json.dumps(
        {k: {c: float(v[c].mean()) for c in v.columns if c != "seed"}
         for k, v in tables.items()}, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nĐã ghi: {out_dir}")


if __name__ == "__main__":
    main()
