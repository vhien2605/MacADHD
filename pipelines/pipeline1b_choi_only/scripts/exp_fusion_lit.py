"""
Thay công thức trọng số tự đặt bằng các luật gộp CÓ TRONG TÀI LIỆU.

Vì sao phải làm: công thức cũ
    w_i = prior_kênh × (0,5 + 0,5·confidence_i) × data_quality_i
có ba hằng số do tôi tự chọn (prior 1,00/0,85/0,55; hệ số nền 0,5; sàn 0,1),
trong đó prior lại ước lượng từ AUC đo trên CHÍNH tập đánh giá — lập luận vòng.

Ở đây mọi luật đều thuộc một trong hai loại:
  (a) không có tham số nào  — Kittler et al. (1998), IEEE TPAMI 20(3):226-239,
      "On Combining Classifiers": sum / product / max / min / median / vote.
      Bài này chứng minh sum rule bền nhất trước sai số ước lượng posterior.
  (b) tham số ƯỚC LƯỢNG TRONG FOLD TRAIN, không đặt tay:
      - trọng số log-odds theo độ chính xác: w_i = log(p_i/(1-p_i)),
        Nitzan & Paroush (1982); xem thêm Kuncheva & Rodríguez (2014),
        "A weighted voting framework for classifiers ensembles", KAIS 38:259-275.
        p_i ước lượng bằng CV lồng bên trong tập train.
      - chuẩn hoá điểm trước khi gộp: min-max / z-score / tanh, theo
        Jain, Nandakumar & Ross (2005), Pattern Recognition 38(12):2270-2285,
        "Score normalization in multimodal biometric systems". Bài này kết luận
        min-max + sum rule cho kết quả tốt nhất trên bộ 1000 người của họ.
      Mọi thống kê chuẩn hoá lấy TỪ TẬP TRAIN của fold.

Đối chứng: 'macdys' = trung bình cộng đều tay (chính là sum rule),
và 'tudat' = công thức ba thừa số cũ của tôi.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import AGENTS, QC_COLS, RF_PARAMS

NAMES = ["Pupillometry", "Oculomotor", "Behavioral"]
OLD_PRIOR = np.array([0.85, 0.55, 1.00])   # chỉ để tái dựng đối chứng
EPS = 1e-6


def cols_of(df, agent):
    pre = AGENTS[agent]
    return [c for c in df.columns
            if c.startswith(pre) and c not in QC_COLS and not c.startswith("n_trials")]


def make_rf():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", RandomForestClassifier(**RF_PARAMS))])


def fold_data(df, y, g, seed, n_folds=5):
    """Mỗi fold trả về: posterior test, posterior out-of-fold của train, chỉ số."""
    cv = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    for tr, te in cv.split(df, y, g):
        P_te = np.zeros((len(te), 3))
        P_tr = np.zeros((len(tr), 3))      # out-of-fold BÊN TRONG train
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
        for j, a in enumerate(NAMES):
            X = df[cols_of(df, a)].to_numpy(float)
            m = make_rf(); m.fit(X[tr], y[tr])
            P_te[:, j] = m.predict_proba(X[te])[:, 1]
            for ia, ib in inner.split(X[tr], y[tr], g[tr]):
                mi = make_rf(); mi.fit(X[tr][ia], y[tr][ia])
                P_tr[ib, j] = mi.predict_proba(X[tr][ib])[:, 1]
        yield tr, te, P_tr, P_te


# ------------------------------------------------------- chuẩn hoá (Jain 2005)
def normalise(kind, P_tr, P_te):
    """Tham số lấy từ TẬP TRAIN, áp lên cả train lẫn test."""
    if kind == "raw":
        return P_tr, P_te
    if kind == "minmax":
        lo, hi = P_tr.min(0), P_tr.max(0)
        rng = np.where(hi - lo < EPS, 1.0, hi - lo)
        return (P_tr - lo) / rng, np.clip((P_te - lo) / rng, 0, 1)
    if kind == "zscore":
        mu, sd = P_tr.mean(0), P_tr.std(0)
        sd = np.where(sd < EPS, 1.0, sd)
        return (P_tr - mu) / sd, (P_te - mu) / sd
    if kind == "tanh":            # tanh-estimator, Hampel — mục 3.4 Jain 2005
        mu, sd = P_tr.mean(0), P_tr.std(0)
        sd = np.where(sd < EPS, 1.0, sd)
        f = lambda Z: 0.5 * (np.tanh(0.01 * (Z - mu) / sd) + 1)
        return f(P_tr), f(P_te)
    if kind == "rank":            # phân vị trong nhóm tham chiếu = tập train
        R_tr = np.zeros_like(P_tr); R_te = np.zeros_like(P_te)
        for j in range(P_tr.shape[1]):
            ref = np.sort(P_tr[:, j])
            R_tr[:, j] = np.searchsorted(ref, P_tr[:, j], "right") / len(ref)
            R_te[:, j] = np.searchsorted(ref, P_te[:, j], "right") / len(ref)
        return R_tr, R_te
    raise ValueError(kind)


def decision_templates(S_tr, y_tr, S_te):
    """Decision Templates — Kuncheva, Bezdek & Duin (2001), Pattern Recognition
    34(2):299-314, "Decision templates for multiple classifier fusion".

    Mỗi lớp có một 'mẫu quyết định' DT_c = trung bình vector điểm của các mẫu
    train thuộc lớp đó. Một ca mới được chấm bằng độ gần tới từng mẫu quyết định.
    Tham số (hai vector DT) hoàn toàn ước lượng từ tập train, không hằng số đặt tay.
    """
    dt1 = S_tr[y_tr == 1].mean(0)
    dt0 = S_tr[y_tr == 0].mean(0)
    d1 = ((S_te - dt1) ** 2).mean(1)
    d0 = ((S_te - dt0) ** 2).mean(1)
    return d0 / (d0 + d1 + EPS)          # gần DT1 hơn -> điểm cao


# ------------------------------------------------------- luật gộp (Kittler 1998)
def fuse(kind, S_te, w=None):
    if kind == "sum":     return S_te.mean(1)                       # = MacDys
    if kind == "product": return np.exp(np.log(np.clip(S_te, EPS, None)).mean(1))
    if kind == "median":  return np.median(S_te, axis=1)
    if kind == "max":     return S_te.max(1)
    if kind == "min":     return S_te.min(1)
    if kind == "wsum":                                              # log-odds
        return (S_te * w).sum(1) / w.sum()
    raise ValueError(kind)


def logodds_weights(P_tr, y_tr):
    """w_i = log(p_i/(1-p_i)), p_i = độ chính xác đo out-of-fold TRONG train.

    Nitzan & Paroush (1982): đây là trọng số tối ưu cho bỏ phiếu đa số có trọng
    số khi các bộ phân loại độc lập có điều kiện. Không có hằng số nào đặt tay —
    p_i hoàn toàn từ dữ liệu train.
    """
    acc = np.array([accuracy_score(y_tr, (P_tr[:, j] >= 0.5).astype(int))
                    for j in range(P_tr.shape[1])])
    acc = np.clip(acc, 0.51, 0.99)      # giữ log hữu hạn; agent dưới 0,5 vô dụng
    return np.log(acc / (1 - acc))


_CACHE = {}


def folds_cached(df, y, g, seed):
    """Huấn luyện RF một lần cho mỗi seed rồi dùng lại cho MỌI tổ hợp
    chuẩn hoá x luật gộp — tầng gộp không đụng tới việc huấn luyện."""
    if seed not in _CACHE:
        _CACHE[seed] = list(fold_data(df, y, g, seed))
    return _CACHE[seed]


def run(df, y, g, seed, norm, rule):
    n = len(y)
    fused = np.zeros(n); pred = np.zeros(n, int)
    for tr, te, P_tr, P_te in folds_cached(df, y, g, seed):
        S_tr, S_te = normalise(norm, P_tr, P_te)
        if rule == "dectmpl":
            f_te = decision_templates(S_tr, y[tr], S_te)
            f_tr = decision_templates(S_tr, y[tr], S_tr)
        else:
            w = logodds_weights(P_tr, y[tr]) if rule == "wsum" else None
            f_te = fuse(rule, S_te, w)
            f_tr = fuse(rule, S_tr, w)
        fused[te] = f_te
        fpr, tpr, thr = roc_curve(y[tr], f_tr)          # ngưỡng từ TRAIN
        pred[te] = (f_te >= thr[int(np.argmax(tpr - fpr))]).astype(int)
    return accuracy_score(y, pred), f1_score(y, pred), roc_auc_score(y, fused)


def run_old(df, y, g, seed):
    """Công thức ba thừa số cũ, để đối chứng."""
    n = len(y); fused = np.zeros(n); pred = np.zeros(n, int)
    Q = np.ones((n, 3))
    for j, a in enumerate(NAMES):
        avail = np.isfinite(df[cols_of(df, a)].to_numpy(float)).mean(axis=1)
        Q[:, j] = np.clip(avail * df["pupil_valid_rate"].to_numpy(), 0.1, 1.0)
    for tr, te, P_tr, P_te in folds_cached(df, y, g, seed):
        def fz(P, idx):
            w = OLD_PRIOR[None, :] * (0.5 + 0.5 * np.abs(P - .5) * 2) * Q[idx]
            return (P * w).sum(1) / w.sum(1)
        fused[te] = fz(P_te, te)
        f_tr = fz(P_tr, tr)
        fpr, tpr, thr = roc_curve(y[tr], f_tr)
        pred[te] = (fused[te] >= thr[int(np.argmax(tpr - fpr))]).astype(int)
    return accuracy_score(y, pred), f1_score(y, pred), roc_auc_score(y, fused)


NORMS = ["raw", "minmax", "zscore", "rank"]   # tanh trùng khít zscore, bỏ
RULES = ["sum", "product", "median", "max", "min", "wsum", "dectmpl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--dump", default=None, help="Lưu số liệu từng seed ra CSV")
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    y = df.label.astype(int).to_numpy(); g = df.subject.to_numpy()
    seeds = range(args.seed_start, args.seed_start + args.seeds)

    print(f"n={len(y)} | seed {seeds.start}-{seeds.stop-1}\n")
    for s_ in seeds:
        folds_cached(df, y, g, s_)
        print(f"  ..huấn luyện xong seed {s_}", flush=True)
    rows = {}
    for norm in NORMS:
        for rule in RULES:
            M = np.array([run(df, y, g, s, norm, rule) for s in seeds])
            rows[(norm, rule)] = M
    M_old = np.array([run_old(df, y, g, s) for s in seeds])

    if args.dump:
        recs = []
        for (norm, rule), M in rows.items():
            for k, s_ in enumerate(seeds):
                recs.append(dict(norm=norm, rule=rule, seed=s_,
                                 acc=M[k, 0], f1=M[k, 1], auc=M[k, 2]))
        for k, s_ in enumerate(seeds):
            recs.append(dict(norm="(cu)", rule="tu_dat", seed=s_,
                             acc=M_old[k, 0], f1=M_old[k, 1], auc=M_old[k, 2]))
        pd.DataFrame(recs).to_csv(args.dump, index=False)
        print(f"đã lưu {args.dump}\n")

    print(f"{'chuẩn hoá':<10}{'luật gộp':<10}{'ACC':>16}{'F1':>16}{'AUC':>16}")
    print("-" * 70)
    for (norm, rule), M in rows.items():
        tag = "  ← MacDys" if (norm, rule) == ("raw", "sum") else ""
        print(f"{norm:<10}{rule:<10}{M[:,0].mean():>10.3f} ±{M[:,0].std():<4.3f}"
              f"{M[:,1].mean():>10.3f} ±{M[:,1].std():<4.3f}"
              f"{M[:,2].mean():>10.3f} ±{M[:,2].std():<4.3f}{tag}")
    print(f"{'(cũ)':<10}{'tự đặt':<10}{M_old[:,0].mean():>10.3f} ±{M_old[:,0].std():<4.3f}"
          f"{M_old[:,1].mean():>10.3f} ±{M_old[:,1].std():<4.3f}"
          f"{M_old[:,2].mean():>10.3f} ±{M_old[:,2].std():<4.3f}  ← công thức tự đặt")

    print("\nSo cặp với công thức tự đặt (cùng bộ fold):")
    best = sorted(rows.items(), key=lambda kv: -kv[1][:, 0].mean())[:6]
    for (norm, rule), M in best:
        line = f"  {norm:<8}{rule:<9}"
        for i, nm in [(0, "ACC"), (2, "AUC")]:
            d = M[:, i] - M_old[:, i]
            p = wilcoxon(M[:, i], M_old[:, i]).pvalue if d.std() > 0 else 1.0
            line += f"  {nm} {d.mean():+.3f} ({(d>0).sum():2d}/{len(d)}, p={p:.3f})"
        print(line)


if __name__ == "__main__":
    main()
