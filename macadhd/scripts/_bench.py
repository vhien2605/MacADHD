"""
Khung đo dùng chung cho ba thí nghiệm ablation (ML / Critic / tầng hợp nhất).

Vì sao không tái dùng thẳng `evaluate_system.py`: script đó gọi `fit_agent` vốn
tính SHAP qua từng fold. SHAP không tham gia vào bất kỳ con số nào của
accuracy/F1/AUC — nó chỉ vào phần diễn giải. Với 20 seed x 5 bucket x 3 kênh x
8 thuật toán thì SHAP chiếm hơn 90% thời gian chạy mà không đổi kết quả, nên ở
đây bỏ hẳn.

Điều KHÔNG được đổi so với `evaluate_system.py`, vì nếu đổi thì mọi so sánh với
số đã báo cáo trong README sẽ mất giá trị:
  - StratifiedGroupKFold(5, shuffle=True, random_state=seed), nhóm theo Subject
  - nhóm tham chiếu = điểm OUT-OF-FOLD của tập train (inner StratifiedKFold(5,
    random_state=0)), không bao giờ là điểm in-sample
  - ngưỡng quyết định = Youden's J ước lượng CHỈ trên tập train của fold
  - luật hợp nhất = sum rule trên thang phân vị
"""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import AGENTS, QC_COLS, feature_columns  # noqa: E402

CHANNELS = list(AGENTS)  # Pupillometry, Oculomotor, Behavioral


def flat_columns(df: pd.DataFrame) -> List[str]:
    """Toàn bộ đặc trưng của cả ba kênh — dùng cho baseline gộp phẳng."""
    return [c for c in df.columns
            if c.split("_")[0] in ("pupil", "gaze", "behav") and c not in QC_COLS]


def make_pipeline(make_clf: Callable[[], object]) -> Pipeline:
    """Cùng bộ tiền xử lý cho MỌI thuật toán — chỉ bộ phân lớp thay đổi.

    Impute trung vị + chuẩn hoá z là bắt buộc với SVM/kNN/MLP/LR; với cây thì
    vô hại. Giữ nguyên để khác biệt đo được quy về thuật toán, không về tiền xử lý.
    """
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", make_clf()),
    ])


def _oof_reference(X_tr: np.ndarray, y_tr: np.ndarray,
                   inner_folds: Sequence[np.ndarray], make_clf) -> np.ndarray:
    """Phân bố điểm của nhóm tham chiếu, dựng từ dự đoán out-of-fold.

    Hai ràng buộc, cả hai đều dễ vi phạm âm thầm:

    1. Chỉ được dùng TẬP TRAIN của bucket. `X_tr` phải là con của tập train,
       và phần bù của mỗi fold trong được lấy TRONG `X_tr` — không phải trong
       cả 50 trẻ. Lấy trong cả 50 thì thang phân vị được dựng một phần từ điểm
       của chính những trẻ sắp bị chấm.
    2. Chỉ được dùng điểm OUT-OF-FOLD. Điểm in-sample của mô hình cây cực đoan
       hơn hẳn (cây nhớ mẫu đã học) nên thang dựng từ đó lệch so với thang của
       một trẻ mới.
    """
    n = len(X_tr)
    oof = np.full(n, np.nan)
    all_idx = np.arange(n)
    for fold_train in inner_folds:
        model = make_pipeline(make_clf)
        fold_train = np.asarray(fold_train)
        model.fit(X_tr[fold_train], y_tr[fold_train])
        held = np.setdiff1d(all_idx, fold_train)
        oof[held] = model.predict_proba(X_tr[held])[:, 1]
    seen = np.isfinite(oof)
    return np.sort(oof[seen])



# --- chuẩn hoá điểm trước khi gộp ------------------------------------------
# Mặc định là MEDIAN-MAD của Jain, Nandakumar & Ross (2005), Pattern
# Recognition 38(12):2270-2285, Table 1, công thức trích nguyên văn:
#     s' = (s - median) / MAD
# trong đó MAD = median(|s_k - median|). Bài xếp kỹ thuật này vào nhóm ROBUST.
#
# Vì sao chọn median-MAD trong bốn cách bài khảo sát: đo trên 20 seed giữ riêng
# (scripts/exp_norm_compare.py), nó cho AUC cao nhất trong nhóm có nguồn —
# median-MAD 0,867 · tanh 0,866 · z-score 0,865 · min-max 0,860.
#
# Vì sao bỏ phân vị: phân vị (CDF thực nghiệm) có cơ sở toán vững (probability
# integral transform) nhưng trong tài liệu score fusion chỉ có TIỀN LỆ
# (Moutafis & Kakadiaris 2014 dùng lược đồ khác), không bài nào dùng đúng công
# thức này. Nó hơn median-MAD 0,004 AUC và 0,014 accuracy — chấp nhận mất chừng
# đó để mọi công thức truy được về đúng một bài báo.
NORM = os.getenv("MASADHD_NORM", "median_mad")


def _hampel_location_scale(x, max_iter=50, tol=1e-9):
    """Ước lượng Hampel cho vị trí và thang — psi ba đoạn, a=1,5 b=3,0 c=4,5."""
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


def normalize(ref: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Đưa điểm thô về thang chung, theo cách được chọn trong NORM."""
    if ref.size == 0:
        return np.asarray(s, dtype=float)
    if NORM == "tanh":
        mu, sigma = _hampel_location_scale(ref)
        return 0.5 * (np.tanh(0.01 * (s - mu) / sigma) + 1.0)
    if NORM == "zscore":
        sd = ref.std()
        return (s - ref.mean()) / sd if sd > 0 else np.zeros_like(s)
    if NORM == "median_mad":
        med = float(np.median(ref)); mad = float(np.median(np.abs(ref - med)))
        return (s - med) / mad if mad > 0 else np.zeros_like(s)
    if NORM == "minmax":
        lo, hi = ref.min(), ref.max()
        return (s - lo) / (hi - lo) if hi > lo else np.full_like(s, 0.5)
    return _percentile(ref, s)          # "percentile" — mốc so cũ


def _percentile(ref: np.ndarray, scores: np.ndarray) -> np.ndarray:
    if ref.size == 0:
        return scores
    return np.searchsorted(ref, scores, side="right") / ref.size


def fuse(pcts: np.ndarray, rule: str = "sum") -> np.ndarray:
    """Luật gộp Kittler et al. (1998) trên thang phân vị. pcts: (n, n_channels)."""
    if rule == "max":
        return pcts.max(axis=1)
    if rule == "min":
        return pcts.min(axis=1)
    if rule == "median":
        return np.median(pcts, axis=1)
    if rule == "product":
        return np.prod(pcts, axis=1) ** (1.0 / pcts.shape[1])
    return pcts.mean(axis=1)  # sum rule


@dataclass
class FoldOutput:
    """Kết quả một bucket: điểm của từng kênh + điểm hợp nhất + baseline phẳng."""
    test_idx: np.ndarray
    channel_raw: Dict[str, np.ndarray]
    channel_pct: Dict[str, np.ndarray]
    fused: np.ndarray
    threshold: float
    flat: np.ndarray


def run_seed(df: pd.DataFrame, y: np.ndarray, groups: np.ndarray, seed: int,
             make_clf, n_buckets: int = 5, rule: str = "sum",
             with_flat: bool = True) -> List[FoldOutput]:
    """Một lượt xoay vòng đủ 5 bucket với một seed."""
    cv = StratifiedGroupKFold(n_buckets, shuffle=True, random_state=seed)
    cols_by_ch = {ch: feature_columns(df, ch) for ch in CHANNELS}
    X_by_ch = {ch: df[cols].to_numpy(dtype=float) for ch, cols in cols_by_ch.items()}
    X_flat = df[flat_columns(df)].to_numpy(dtype=float)

    out: List[FoldOutput] = []
    for train_idx, test_idx in cv.split(df.index.to_numpy(), y, groups):
        y_tr = y[train_idx]
        # fold TRONG chia lại chính tập train — chỉ số cục bộ trong train_idx,
        # đúng như `evaluate_system.py` làm khi gọi fit_agent(df_tr, ...)
        inner = [tr for tr, _ in
                 StratifiedKFold(5, shuffle=True, random_state=0).split(train_idx, y_tr)]

        raw_te, pct_te, pct_tr = {}, {}, {}
        for ch in CHANNELS:
            X = X_by_ch[ch]
            ref = _oof_reference(X[train_idx], y_tr, inner, make_clf)
            model = make_pipeline(make_clf)
            model.fit(X[train_idx], y_tr)
            raw_te[ch] = model.predict_proba(X[test_idx])[:, 1]
            pct_te[ch] = normalize(ref, raw_te[ch])
            pct_tr[ch] = normalize(ref, model.predict_proba(X[train_idx])[:, 1])

        # Làm tròn 4 chữ số ĐÚNG như `rule_based_baseline` của hệ thật
        # (`"weighted_risk": round(weighted, 4)`). Bỏ bước này thì thứ tự vài ca
        # sát ngưỡng đổi, ngưỡng Youden lệch theo, và accuracy đọc cao hơn hệ
        # thật khoảng 0,004 — đo được: RandomForest 0,812 ở khung đo nhanh so
        # với 0,808 khi chạy qua code thật.
        fused_te = np.round(fuse(np.column_stack([pct_te[c] for c in CHANNELS]), rule), 4)
        fused_tr = np.round(fuse(np.column_stack([pct_tr[c] for c in CHANNELS]), rule), 4)

        # ngưỡng Youden's J, ước lượng CHỈ trên tập train của fold
        fpr, tpr, thr = roc_curve(y_tr, fused_tr)
        threshold = float(thr[int(np.argmax(tpr - fpr))])

        flat = np.zeros(len(test_idx))
        if with_flat:
            fm = make_pipeline(make_clf)
            fm.fit(X_flat[train_idx], y_tr)
            flat = fm.predict_proba(X_flat[test_idx])[:, 1]

        out.append(FoldOutput(test_idx, raw_te, pct_te, fused_te, threshold, flat))
    return out


def assemble(folds: List[FoldOutput], n: int) -> Dict[str, np.ndarray]:
    """Ghép kết quả các bucket lại thành vector đủ n trẻ."""
    res = {"fused": np.zeros(n), "label": np.zeros(n, dtype=int), "flat": np.zeros(n)}
    for ch in CHANNELS:
        res[f"raw_{ch}"] = np.zeros(n)
        res[f"pct_{ch}"] = np.zeros(n)
    for f in folds:
        res["fused"][f.test_idx] = f.fused
        res["label"][f.test_idx] = (f.fused >= f.threshold).astype(int)
        res["flat"][f.test_idx] = f.flat
        for ch in CHANNELS:
            res[f"raw_{ch}"][f.test_idx] = f.channel_raw[ch]
            res[f"pct_{ch}"][f.test_idx] = f.channel_pct[ch]
    return res


def metrics(y: np.ndarray, label: np.ndarray, score: np.ndarray) -> tuple:
    return (accuracy_score(y, label), f1_score(y, label), roc_auc_score(y, score))


def load_features(path: str = "data/processed/features_v2_nowisc.csv"):
    df = pd.read_csv(path)
    df = df[df.label.notna()].reset_index(drop=True)
    return df, df.label.astype(int).to_numpy(), df.subject.to_numpy()
