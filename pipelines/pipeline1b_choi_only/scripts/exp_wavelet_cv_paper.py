"""
Cross-validation THEO HƯỚNG của Vimalajeewa et al. (2022), so với bản không rò rỉ.

  "như bài"   : chọn k cửa sổ bằng Fisher trên CẢ 50 trẻ (đúng bước 5 của bài, trước khi chia)
  "trong fold": chọn k cửa sổ chỉ trên tập train của từng fold
  "nhãn xáo"  : như bài nhưng nhãn bị hoán vị ngẫu nhiên — mức "ăn may" của bước chọn

5-fold StratifiedKFold x 20 seed (40-59), cùng ba model của bài: SVM, LR (ngưỡng
Youden trên train, như bài), KNN. k = 2..10 như Fig. 6 của bài.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, warnings
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
warnings.filterwarnings("ignore")

base = pd.read_csv("data/processed/features.csv")[["subject", "group", "label"]]
lit = pd.read_csv("data/processed/features_lit.csv")
df = base.merge(lit, on=["subject", "group"]); df = df[df.label.notna()].reset_index(drop=True)
Y = df.label.astype(int).to_numpy()
cols = [c for c in df.columns if c.startswith("pupil_wav_w") and df[c].notna().mean() >= 0.95]
X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[cols]))

MODELS = {
    "SVM": lambda: SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0),
    "LR": lambda: LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=5),
}


def fisher_top(Xs, y, k):
    a, b = Xs[y == 1], Xs[y == 0]
    F = (a.mean(0) - b.mean(0)) ** 2 / (a.var(0, ddof=1) + b.var(0, ddof=1))
    return np.argsort(-F)[:k]


def run(seed, k, model, mode):
    y = np.random.default_rng(1000 + seed).permutation(Y) if mode == "nhãn xáo" else Y
    glob = fisher_top(X, y, k)
    score, lab = np.zeros(len(y)), np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        sel = fisher_top(X[tr], y[tr], k) if mode == "trong fold" else glob
        m = MODELS[model]().fit(X[tr][:, sel], y[tr])
        s_tr, s_te = m.predict_proba(X[tr][:, sel])[:, 1], m.predict_proba(X[te][:, sel])[:, 1]
        if model == "LR":       # bài chọn ngưỡng bằng Youden
            fpr, tpr, thr = roc_curve(y[tr], s_tr); t = thr[np.argmax(tpr - fpr)]
        else:
            t = 0.5
        score[te], lab[te] = s_te, (s_te >= t).astype(int)
    sens = lab[y == 1].mean(); spec = 1 - lab[y == 0].mean()
    return dict(seed=seed, k=k, model=model, mode=mode, acc=accuracy_score(y, lab), sens=sens, spec=spec,
                auc=roc_auc_score(y, score))


jobs = [(s, k, m, md) for s in range(40, 60) for k in (2, 4, 6, 8, 10) for m in MODELS
        for md in ("như bài", "trong fold", "nhãn xáo")]
R = pd.DataFrame(Parallel(n_jobs=14)(delayed(run)(*j) for j in jobs))
out = Path("outputs/exp_wavelet_cv"); out.mkdir(parents=True, exist_ok=True)
R.to_csv(out / "per_seed.csv", index=False)
S = R.groupby(["mode", "model", "k"])[["acc", "sens", "spec", "auc"]].mean().round(3)
S.to_csv(out / "summary.csv")
pd.set_option("display.width", 200)
print(S.unstack("mode").swaplevel(axis=1).sort_index(axis=1).to_string())
best = R[R["mode"] == "như bài"].groupby(["model", "k"]).acc.mean().idxmax()
print("\nCấu hình tốt nhất 'như bài' (chọn k theo acc, như Fig. 6):", best)
for md in ("như bài", "trong fold", "nhãn xáo"):
    r = R[(R["mode"] == md) & (R.model == best[0]) & (R.k == best[1])]
    print(f"  {md:10s} acc {r.acc.mean():.3f} ± {r.acc.std():.3f} · sens {r.sens.mean():.2f} · spec {r.spec.mean():.2f} · AUC {r.auc.mean():.3f}")
