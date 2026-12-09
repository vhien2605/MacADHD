"""
So các cách chuẩn hoá điểm trước sum rule — mọi cách đều có nguồn.

VÌ SAO CẦN. Bước quy phân vị của MAS-ADHD có cơ sở toán vững (probability
integral transform) nhưng trong tài liệu score fusion nó chỉ có TIỀN LỆ
(Moutafis & Kakadiaris 2014), không có bài nào dùng đúng công thức này. Trong
khi đó Jain, Nandakumar & Ross (2005) khảo sát tường minh bốn cách khác và kết
luận "chuẩn hoá rồi sum rule" cho kết quả tốt nhất.

Nên phải trả lời bằng số: phân vị có thật sự tốt hơn các cách ĐÃ ĐƯỢC KHẢO SÁT
trong bài đó không? Nếu không hơn, nên đổi sang cách có nguồn chắc để khỏi phải
biện minh; nếu hơn rõ, thì việc chọn nó là quyết định có căn cứ thực nghiệm.

Bốn cách của Jain et al. (2005), công thức lấy nguyên từ bài:
  min-max   (s - min) / (max - min)
  z-score   (s - mean) / sd
  tanh      0,5 * [tanh(0,01 * (s - mu) / sigma) + 1]     (tanh-estimator)
  median    (s - median) / MAD
cộng cách đang dùng:
  percentile  searchsorted(ref, s) / |ref|

MỌI cách đều ước lượng tham số trên CÙNG nhóm tham chiếu out-of-fold của tập
train, rồi cùng gộp bằng sum rule và cùng ngưỡng Youden — nên khác biệt đo được
quy hết về bước chuẩn hoá.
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import RF_PARAMS, feature_columns  # noqa: E402
from scripts._bench import (CHANNELS, _oof_reference, load_features,  # noqa: E402
                            make_pipeline)


def _minmax(ref, s):
    """Min-max, Jain et al. (2005) Table 1:  s' = (s - min) / (max - min).

    Bài ghi: "Min-max normalization retains the original distribution of scores
    except for a scaling factor and transforms all the scores into a common
    range [0, 1]." min/max ước lượng từ nhóm tham chiếu.
    """
    lo, hi = ref.min(), ref.max()
    return (s - lo) / (hi - lo) if hi > lo else np.full_like(s, 0.5)


def _zscore(ref, s):
    """z-score, Jain et al. (2005) §3.1: "calculated using the arithmetic mean
    and standard deviation of the given data"  ->  s' = (s - mean) / sd.
    """
    m, sd = ref.mean(), ref.std()
    return (s - m) / sd if sd > 0 else np.zeros_like(s)


def _hampel_location_scale(x, max_iter=50, tol=1e-9):
    """Ước lượng Hampel cho vị trí và thang — dùng cho tanh-estimator.

    Jain et al. (2005) viết tanh-estimator là
        s' = 0,5 * [ tanh( 0,01 * (s - mu_GH) / sigma_GH ) + 1 ]
    với mu_GH, sigma_GH là ước lượng HAMPEL (Hampel et al., tài liệu [30] của
    bài), KHÔNG phải mean/sd. Đây đúng chỗ README dự án ghi là cài thiếu:
    "tanh cho kết quả trùng khít z-score... muốn dùng đúng nghĩa thì phải cài
    ước lượng Hampel cho vị trí/thang".

    Hàm psi ba đoạn của Hampel với bộ điểm gãy chuẩn a=1,5 b=3,0 c=4,5, giải
    bằng lặp trọng số; khởi tạo từ median và 1,4826*MAD.
    """
    x = np.asarray(x, dtype=float)
    mu = float(np.median(x))
    mad = float(np.median(np.abs(x - mu)))
    sigma = 1.4826 * mad if mad > 0 else float(x.std())
    if sigma <= 0:
        return mu, 1.0
    a, b, c = 1.5, 3.0, 4.5
    for _ in range(max_iter):
        u = (x - mu) / sigma
        au = np.abs(u)
        w = np.ones_like(u)
        m1 = (au > a) & (au <= b)
        m2 = (au > b) & (au <= c)
        with np.errstate(divide="ignore", invalid="ignore"):
            w[m1] = a / au[m1]
            w[m2] = a * (c - au[m2]) / ((c - b) * au[m2])
        w[au > c] = 0.0
        w = np.nan_to_num(w)
        if w.sum() <= 0:
            break
        mu_new = float(np.sum(w * x) / np.sum(w))
        sigma_new = float(np.sqrt(np.sum(w * (x - mu_new) ** 2) / max(np.sum(w) - 1, 1)))
        done = abs(mu_new - mu) < tol and abs(sigma_new - sigma) < tol
        mu, sigma = mu_new, max(sigma_new, 1e-12)
        if done:
            break
    return mu, sigma


def _tanh(ref, s):
    """tanh-estimator, công thức trích nguyên từ Jain et al. (2005)."""
    mu, sigma = _hampel_location_scale(ref)
    return 0.5 * (np.tanh(0.01 * (s - mu) / sigma) + 1.0)


def _median_mad(ref, s):
    """Median-MAD, Jain et al. (2005) Table 1: s' = (s - median) / MAD."""
    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - med)))
    return (s - med) / mad if mad > 0 else np.zeros_like(s)


def _percentile(ref, s):
    """Cách ĐANG DÙNG: phân vị trong nhóm tham chiếu = CDF thực nghiệm.

    Không có trong Jain et al. (2005) — đưa vào đây làm mốc so, để biết cách
    đang dùng hơn hay kém các kỹ thuật đã được bài đó khảo sát tường minh.
    """
    return np.searchsorted(ref, s, side="right") / ref.size


NORMS = {"percentile (đang dùng)": _percentile, "z-score": _zscore,
         "tanh-estimator": _tanh, "min-max": _minmax, "median-MAD": _median_mad}


def one_seed(df, y, groups, seed, n_buckets=5) -> dict:
    rf = lambda: RandomForestClassifier(**RF_PARAMS)
    X = {c: df[feature_columns(df, c)].to_numpy(dtype=float) for c in CHANNELS}
    n = len(y)
    out = {"seed": seed}
    fused = {k: np.zeros(n) for k in NORMS}
    labs = {k: np.zeros(n, dtype=int) for k in NORMS}

    for tr, te in StratifiedGroupKFold(n_buckets, shuffle=True,
                                       random_state=seed).split(df.index.to_numpy(), y, groups):
        y_tr = y[tr]
        inner = [i for i, _ in StratifiedKFold(5, shuffle=True,
                                               random_state=0).split(tr, y_tr)]
        raw_te, raw_tr, refs = {}, {}, {}
        for c in CHANNELS:
            refs[c] = _oof_reference(X[c][tr], y_tr, inner, rf)
            m = make_pipeline(rf); m.fit(X[c][tr], y_tr)
            raw_te[c] = m.predict_proba(X[c][te])[:, 1]
            raw_tr[c] = m.predict_proba(X[c][tr])[:, 1]
        for k, fn in NORMS.items():
            s_te = np.mean([fn(refs[c], raw_te[c]) for c in CHANNELS], axis=0)
            s_tr = np.mean([fn(refs[c], raw_tr[c]) for c in CHANNELS], axis=0)
            fpr, tpr, thr = roc_curve(y_tr, s_tr)
            t = float(thr[int(np.argmax(tpr - fpr))])
            fused[k][te] = s_te
            labs[k][te] = (s_te >= t).astype(int)

    for k in NORMS:
        out[f"{k}|acc"] = accuracy_score(y, labs[k])
        out[f"{k}|f1"] = f1_score(y, labs[k])
        out[f"{k}|auc"] = roc_auc_score(y, fused[k])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--seed-start", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default="outputs/exp_norm")
    args = ap.parse_args()

    df, y, groups = load_features(args.features)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    print(f"n={len(y)} trẻ · 5 bucket × {len(seeds)} seed (seed {seeds[0]}–{seeds[-1]})")
    print("Mọi cách chuẩn hoá dùng chung nhóm tham chiếu out-of-fold, chung sum rule, "
          "chung ngưỡng Youden\n")
    r = pd.DataFrame(Parallel(n_jobs=args.jobs)(
        delayed(one_seed)(df, y, groups, s) for s in seeds))
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    r.to_csv(out_dir / "per_seed.csv", index=False)

    base = "percentile (đang dùng)"
    print(f"{'Cách chuẩn hoá':<26}{'Accuracy':>17}{'F1':>17}{'AUC':>17}{'ΔAUC':>9}{'p':>9}")
    print("-" * 95)
    rows = []
    for k in NORMS:
        a, f, u = r[f"{k}|acc"], r[f"{k}|f1"], r[f"{k}|auc"]
        d = u - r[f"{base}|auc"]
        p = float(wilcoxon(u, r[f"{base}|auc"]).pvalue) if np.any(d != 0) else 1.0
        dt = "     —   " if k == base else f"{d.mean():>+9.3f}"
        pt = "    —    " if k == base else f"{p:>9.4f}"
        print(f"{k:<26}{a.mean():>9.3f} ±{a.std():<6.3f}{f.mean():>9.3f} ±{f.std():<6.3f}"
              f"{u.mean():>9.3f} ±{u.std():<6.3f}{dt}{pt}")
        rows.append({"norm": k, "acc": a.mean(), "acc_sd": a.std(), "f1": f.mean(),
                     "auc": u.mean(), "auc_sd": u.std(), "d_auc": float(d.mean()), "p": p})
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps({"seeds": seeds, "rows": rows}, ensure_ascii=False, indent=2, default=float),
        encoding="utf8")
    print(f"\nĐã ghi: {out_dir}")


if __name__ == "__main__":
    main()
