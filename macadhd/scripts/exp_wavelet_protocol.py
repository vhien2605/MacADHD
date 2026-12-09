"""
Vì sao Vimalajeewa et al. (2022) báo acc 84,3% còn khung đo của mình ra ~0,5?

Cùng đặc trưng wavelet (data/processed/features_lit.csv), so ba giao thức:
  A. ĐÚNG NHƯ BÀI: chọn 6 cửa sổ bằng Fisher trên CẢ 50 trẻ -> chia ngẫu nhiên 67/33
     (phân tầng) -> SVM. Lặp 1000 lần chia để thấy phân bố, kể cả lần "may".
  B. Như A nhưng chọn 6 cửa sổ CHỈ trên phần train của mỗi lần chia.
  C. Kiểm chứng rò rỉ: như A nhưng XÁO NHÃN trước — nhãn ngẫu nhiên mà vẫn ra
     accuracy cao nghĩa là con số đến từ bước chọn đặc trưng, không từ tín hiệu.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, warnings
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
warnings.filterwarnings("ignore")

base = pd.read_csv("data/processed/features.csv")[["subject", "group", "label"]]
lit = pd.read_csv("data/processed/features_lit.csv")
df = base.merge(lit, on=["subject", "group"]); df = df[df.label.notna()].reset_index(drop=True)
y0 = df.label.astype(int).to_numpy()
cols = [c for c in df.columns if c.startswith("pupil_wav_w") and df[c].notna().mean() >= 0.95]
X0 = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[cols]))


def fisher_top(X, y, k=6):
    a, b = X[y == 1], X[y == 0]
    F = (a.mean(0) - b.mean(0)) ** 2 / (a.var(0, ddof=1) + b.var(0, ddof=1))
    return np.argsort(-F)[:k]


def one(i, mode):
    rng = np.random.default_rng(i)
    y = rng.permutation(y0) if mode == "C" else y0
    tr, te = train_test_split(np.arange(len(y)), train_size=0.67, stratify=y, random_state=i)
    sel = fisher_top(X0[tr], y[tr]) if mode == "B" else fisher_top(X0, y)
    m = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced").fit(X0[tr][:, sel], y[tr])
    p = m.predict(X0[te][:, sel])
    return accuracy_score(y[te], p), recall_score(y[te], p), recall_score(y[te], p, pos_label=0)


print(f"{len(cols)} cửa sổ ứng viên, n = {len(y0)} trẻ, test = {len(y0) - int(round(.67 * len(y0)))} trẻ / lần chia\n")
for mode, name in [("A", "A. Như bài: Fisher trên cả 50 trẻ, rồi chia 67/33"),
                   ("B", "B. Fisher chỉ trên phần train"),
                   ("C", "C. Như A nhưng nhãn bị xáo ngẫu nhiên")]:
    r = np.array(Parallel(n_jobs=14)(delayed(one)(i, mode) for i in range(1000)))
    acc = r[:, 0]
    print(f"{name}\n   acc TB {acc.mean():.3f} · trung vị {np.median(acc):.3f} · P90 {np.quantile(acc, .9):.3f} · "
          f"max {acc.max():.3f} · tỉ lệ lần chia đạt ≥ 0,843: {(acc >= 0.843).mean():.1%} · "
          f"sens {r[:, 1].mean():.2f} spec {r[:, 2].mean():.2f}")
