"""
Đề xuất D — gộp RandomForest + ExtraTrees bên trong mỗi Specialist.

Cơ sở từ thí nghiệm 1: hai thuật toán này HOÀ nhau (MAS AUC 0,870 so với 0,868,
thắng 10/20 seed, p = 0,55) nhưng khác nhau ở cách chọn điểm cắt — RF tìm điểm
cắt tối ưu trên tập con đặc trưng, ExtraTrees chọn điểm cắt NGẪU NHIÊN rồi mới
chọn cái tốt nhất. Hai bộ sai ở những chỗ khác nhau, mà đó chính là điều kiện
để trung bình hai bộ có lợi (Breiman 2001; Kuncheva & Whitaker 2003 về quan hệ
giữa đa dạng và độ chính xác của ensemble).

Đây là cách tăng đa dạng RẺ NHẤT: không cần thêm dữ liệu, không thêm đặc trưng,
không thêm siêu tham số phải chỉnh.

Ba cách gộp được đo, vì chúng khác nhau về chỗ trung bình được lấy:
  rf          chỉ RandomForest (mốc hiện tại)
  et          chỉ ExtraTrees
  avg_raw     trung bình XÁC SUẤT THÔ của hai bộ, rồi mới quy phân vị
  avg_pct     quy phân vị riêng từng bộ, rồi trung bình hai phân vị

avg_raw và avg_pct không tương đương: phân vị là biến đổi phi tuyến nên thứ tự
giữa "trung bình rồi xếp hạng" và "xếp hạng rồi trung bình" cho kết quả khác
nhau. Đo cả hai thay vì đoán.

Ngưỡng dùng 0,5 theo đề xuất A (đã xác nhận độc lập trên seed 60-79).
Giao thức seed: khám phá trên 60-79, xác nhận trên 80-99.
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
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import RF_PARAMS, feature_columns  # noqa: E402
from scripts._bench import (CHANNELS, _oof_reference, _percentile, fuse,  # noqa: E402
                            load_features, make_pipeline)

# ExtraTrees giữ ĐÚNG bộ siêu tham số của RF — khác biệt duy nhất là cách chọn
# điểm cắt. Nếu chỉnh riêng cho ET thì không còn cô lập được nguồn khác biệt.
ET_PARAMS = dict(RF_PARAMS)


def one_seed(df, y, groups, seed, n_buckets=5) -> dict:
    mk = {"rf": lambda: RandomForestClassifier(**RF_PARAMS),
          "et": lambda: ExtraTreesClassifier(**ET_PARAMS)}
    cols = {c: feature_columns(df, c) for c in CHANNELS}
    X = {c: df[v].to_numpy(dtype=float) for c, v in cols.items()}
    n = len(y)
    pct = {v: {c: np.zeros(n) for c in CHANNELS}
           for v in ("rf", "et", "avg_raw", "avg_pct")}

    cv = StratifiedGroupKFold(n_buckets, shuffle=True, random_state=seed)
    for tr, te in cv.split(df.index.to_numpy(), y, groups):
        y_tr = y[tr]
        inner = [i for i, _ in StratifiedKFold(5, shuffle=True,
                                               random_state=0).split(tr, y_tr)]
        for c in CHANNELS:
            raw_te, refs = {}, {}
            for v, f in mk.items():
                refs[v] = _oof_reference(X[c][tr], y_tr, inner, f)
                m = make_pipeline(f); m.fit(X[c][tr], y_tr)
                raw_te[v] = m.predict_proba(X[c][te])[:, 1]
                pct[v][c][te] = _percentile(refs[v], raw_te[v])
            # trung bình XÁC SUẤT THÔ -> nhóm tham chiếu cũng phải là trung bình
            ref_avg = np.sort((refs["rf"] + refs["et"]) / 2.0)
            pct["avg_raw"][c][te] = _percentile(ref_avg, (raw_te["rf"] + raw_te["et"]) / 2.0)
            pct["avg_pct"][c][te] = (pct["rf"][c][te] + pct["et"][c][te]) / 2.0

    out = {"seed": seed}
    for v in pct:
        s = fuse(np.column_stack([pct[v][c] for c in CHANNELS]), "sum")
        lab = (s >= 0.5).astype(int)
        out[f"{v}_acc"] = accuracy_score(y, lab)
        out[f"{v}_f1"] = f1_score(y, lab)
        out[f"{v}_auc"] = roc_auc_score(y, s)
    return out


def show(r: pd.DataFrame, title: str) -> None:
    labels = {"rf": "RandomForest (hiện tại)", "et": "ExtraTrees",
              "avg_raw": "Gộp — trung bình xác suất thô", "avg_pct": "Gộp — trung bình phân vị"}
    print(f"\n{title}   (ngưỡng 0,5)")
    print(f"  {'Cấu hình':<32}{'Accuracy':>18}{'F1':>18}{'AUC':>18}")
    print("  " + "-" * 86)
    for v, name in labels.items():
        print(f"  {name:<32}{r[f'{v}_acc'].mean():>10.3f} ±{r[f'{v}_acc'].std():<6.3f}"
              f"{r[f'{v}_f1'].mean():>10.3f} ±{r[f'{v}_f1'].std():<6.3f}"
              f"{r[f'{v}_auc'].mean():>10.3f} ±{r[f'{v}_auc'].std():<6.3f}")
    print(f"\n  So với RandomForest, theo cặp cùng seed:")
    for v in ("et", "avg_raw", "avg_pct"):
        line = f"    {labels[v]:<32}"
        for k in ("acc", "auc"):
            a, b = r[f"{v}_{k}"], r[f"rf_{k}"]
            d = a - b
            p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
            line += f"  Δ{k}={d.mean():+.3f} ({int((d > 0).sum())}/{len(r)}, p={p:.4f})"
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--explore", type=int, nargs=2, default=[60, 20])
    ap.add_argument("--confirm", type=int, nargs=2, default=[80, 20])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default="outputs/exp_rf_et")
    args = ap.parse_args()

    df, y, groups = load_features(args.features)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    for tag, (start, cnt) in (("explore", args.explore), ("confirm", args.confirm)):
        seeds = list(range(start, start + cnt))
        r = pd.DataFrame(Parallel(n_jobs=args.jobs)(
            delayed(one_seed)(df, y, groups, s) for s in seeds))
        r.to_csv(out_dir / f"{tag}.csv", index=False)
        tables[tag] = r
        show(r, f"{'KHÁM PHÁ' if tag == 'explore' else 'XÁC NHẬN'} — seed {seeds[0]}-{seeds[-1]}")

    (out_dir / "summary.json").write_text(json.dumps(
        {k: {c: float(v[c].mean()) for c in v.columns if c != "seed"}
         for k, v in tables.items()}, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nĐã ghi: {out_dir}")


if __name__ == "__main__":
    main()
