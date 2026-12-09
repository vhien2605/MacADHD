"""
Critic với KÊNH THÔNG TIN RIÊNG — kiểm điều kiện tiên quyết trước khi xây.

CƠ SỞ. Kamoi et al., "When Can LLMs Actually Correct Their Own Mistakes?" tổng
hợp ba điều kiện để self-correction có tác dụng, và nêu một tiêu chí công bằng:
so sánh chỉ công bằng khi bộ sinh có cùng tài nguyên với bộ phản biện — vì nhiều
báo cáo "critic hiệu quả" thực chất đã cho critic công cụ mà generator không có.
Với người thiết kế, câu đó đọc ngược lại: MỌI trường hợp critic nâng được độ
chính xác đều là trường hợp critic có thông tin generator không có.

Ba thí nghiệm trước của dự án này đã đo đúng chiều ngược: Critic chỉ đọc đầu ra
Specialist, không có kênh riêng, và cả ba lần đều âm (không đổi điểm; phân luồng
thua ngẫu nhiên; cân trọng số làm giảm AUC).

KÊNH NGOÀI CÓ SẴN. `feature_columns()` chỉ lấy cột tiền tố pupil_/gaze_/behav_
và loại QC_COLS, nên tám cột sau KHÔNG kênh Specialist nào nhìn thấy:
    pupil_valid_rate, gaze_center_offset          (QC, bị loại tường minh)
    n_trials_pupil, n_trials_load_low/high,
    n_trials_dist_emotional/none                  (đếm trial dùng được)
    age
Cộng thêm một đại lượng chưa ai tính: KHOẢNG CÁCH TỚI PHÂN BỐ HUẤN LUYỆN (OOD).
Trẻ nằm xa phân bố train thì điểm của Specialist kém đáng tin — đây đúng là thứ
một bộ phản biện nên phát hiện, và nó độc lập với ba điểm nguy cơ.

`age` ĐƯỢC ĐO RIÊNG, KHÔNG GỘP. Nếu tuổi dự báo được nhãn trong mẫu này thì đưa
nó vào tầng Critic là lén thêm một biến dự đoán chứ không phải thêm tín hiệu độ
tin cậy. Phải tách ra mới nói được.

ĐIỀU KIỆN TIÊN QUYẾT PHẢI THOẢ. Các kênh này phải dự báo được ca Board sai
VƯỢT TRÊN |điểm - ngưỡng| (đã đo: AUC 0,728). Không vượt thì thiết kế này chết
như ba thiết kế trước, và phải nói vậy.

Hệ nền giữ nguyên: điểm và nhãn vẫn do luật sinh, Critic chỉ quyết định CÓ KẾT
LUẬN HAY KHÔNG. Không lật nhãn.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts._bench import flat_columns, load_features  # noqa: E402

QC_CHANNEL = ["pupil_valid_rate", "gaze_center_offset"]
NTRIALS_CHANNEL = ["n_trials_pupil", "n_trials_load_low", "n_trials_load_high",
                   "n_trials_dist_emotional", "n_trials_dist_none"]
COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def ood_scores(df, y, groups, seeds, n_buckets=5, k=5) -> pd.DataFrame:
    """Khoảng cách tới phân bố huấn luyện, ước lượng TRONG FOLD.

    Trung bình khoảng cách tới k láng giềng gần nhất trong tập train, trên không
    gian đặc trưng đã impute + chuẩn hoá z bằng thống kê CỦA TẬP TRAIN. Không
    đụng nhãn, không đụng test khi ước lượng.
    """
    cols = flat_columns(df)
    X = df[cols].to_numpy(dtype=float)
    rows = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_buckets, shuffle=True, random_state=seed)
        for k_b, (tr, te) in enumerate(cv.split(df.index.to_numpy(), y, groups), start=1):
            imp = SimpleImputer(strategy="median").fit(X[tr])
            sc = StandardScaler().fit(imp.transform(X[tr]))
            Z_tr = sc.transform(imp.transform(X[tr]))
            Z_te = sc.transform(imp.transform(X[te]))
            nn = NearestNeighbors(n_neighbors=min(k, len(tr))).fit(Z_tr)
            d_te = nn.kneighbors(Z_te)[0].mean(axis=1)
            for pos, d in zip(te, d_te):
                rows.append({"seed": seed, "bucket": k_b,
                             "subject": int(df.loc[pos].subject), "ood": float(d)})
    return pd.DataFrame(rows)


def z(a):
    a = np.asarray(a, dtype=float)
    s = a.std()
    return (a - a.mean()) / (s if s > 0 else 1.0)


def auc_ci(err, score, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    pt = float(roc_auc_score(err, score))
    b = []
    for _ in range(n_boot):
        i = rng.integers(0, len(err), len(err))
        if 0 < err[i].sum() < len(i):
            b.append(roc_auc_score(err[i], score[i]))
    return pt, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def risk_coverage(err, score, repeats=200):
    out = {c: [] for c in COVERAGES}
    for r in range(repeats):
        rng = np.random.default_rng(r)
        order = np.lexsort((rng.random(len(score)), -np.asarray(score, dtype=float)))
        for cov in COVERAGES:
            keep = order[len(err) - int(round(cov * len(err))):]
            out[cov].append(1.0 - err[keep].mean())
    return {c: float(np.mean(v)) for c, v in out.items()}


def build(per_case_path, df, y, groups) -> pd.DataFrame:
    d = pd.read_csv(per_case_path)
    seeds = sorted(d.seed.unique())
    d = d.merge(ood_scores(df, y, groups, seeds), on=["seed", "bucket", "subject"], how="left")
    d = d.merge(df[["subject"] + QC_CHANNEL + NTRIALS_CHANNEL + ["age"]],
                on="subject", how="left")
    return d


def analyse(d: pd.DataFrame, title: str) -> pd.DataFrame:
    err = d.err.to_numpy()
    base = -np.abs(d.fused - d.threshold).to_numpy()          # U3, mốc của Board

    # kênh ngoài: hướng "đáng ngờ" = chất lượng thấp / lệch nhiều / ít trial / xa phân bố
    qc = z(-d.pupil_valid_rate) + z(np.abs(d.gaze_center_offset))
    ntr = z(-d[NTRIALS_CHANNEL].sum(axis=1))
    ood = z(d.ood)
    ext = z(qc) + z(ntr) + z(ood)

    cands = {
        "MỐC Board · |điểm − ngưỡng|": base,
        "Kênh ngoài · QC (valid_rate, lệch tâm)": qc,
        "Kênh ngoài · số trial dùng được": ntr,
        "Kênh ngoài · khoảng cách tới phân bố train": ood,
        "Kênh ngoài · gộp cả ba": ext,
        "Board + kênh ngoài": z(base) + z(ext),
        "(đo riêng) age": z(np.abs(d.age - d.age.mean())),
    }

    print(f"\n{title}")
    print(f"  n = {len(d)} lượt chấm · {int(err.sum())} ca sai · "
          f"accuracy nền {1 - err.mean():.3f}  ← GIỮ NGUYÊN, không đổi hệ")
    hdr = (f"\n  {'Thước đo “ca này Board dễ sai”':<46}{'AUC':>8}{'KTC 95%':>18}"
           + "".join(f"{int(c*100):>8d}%" for c in COVERAGES[1:]))
    print(hdr); print("  " + "-" * (len(hdr) - 3))
    rows = []
    for name, sc in cands.items():
        a, lo, hi = auc_ci(err, np.asarray(sc, dtype=float))
        rc = risk_coverage(err, sc)
        print(f"  {name:<46}{a:>8.3f}{f'{lo:.3f}–{hi:.3f}':>18}"
              + "".join(f"{rc[c]:>9.3f}" for c in COVERAGES[1:]))
        rows.append({"scorer": name, "auc": a, "ci_lo": lo, "ci_hi": hi,
                     **{f"cov_{int(c*100)}": rc[c] for c in COVERAGES}})
    return pd.DataFrame(rows)



# ------------------------------------------- kiểm chéo THEO TRẺ ---------------
CH_COLS = ["pupil_valid_rate", "agz", "nt", "ood"]


def _prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["nt"] = d[NTRIALS_CHANNEL].sum(axis=1)
    d["agz"] = np.abs(d.gaze_center_offset)
    return d


def child_level_cv(d: pd.DataFrame, repeats: int = 40) -> tuple:
    """Chia theo TRẺ, không theo dòng. Đây là phép thử bắt buộc ở đây.

    Bốn kênh ngoài là HẰNG SỐ theo trẻ (mỗi trẻ đúng một giá trị), nên phân tích
    trên 1000 dòng thực chất là 50 trẻ đếm 20 lần: cỡ mẫu hiệu dụng là 50, và
    bootstrap theo dòng cho khoảng tin cậy hẹp giả. Tệ hơn, 27/50 trẻ không bao
    giờ bị chấm sai và 5/50 luôn sai — nên một biến hằng-số-theo-trẻ có thể
    "dự báo" lỗi chỉ bằng cách trùng với danh tính mấy trẻ khó, mà không tổng
    quát hoá chút nào.

    Cách chặn: học CẢ DẤU lẫn thang chuẩn hoá trên 25 trẻ, rồi chấm trên 25 trẻ
    mô hình chưa từng thấy. Nếu tín hiệu chỉ là ghi nhớ danh tính thì nó không
    chuyển được sang nửa kia.
    """
    d = _prep(d)
    ch = d.groupby("subject").agg(label=("label", "first")).reset_index()
    auc = {"Board": [], "Kênh ngoài": [], "Board + kênh ngoài": []}
    cov = {"Board": {c: [] for c in COVERAGES},
           "Board + kênh ngoài": {c: [] for c in COVERAGES}}
    base = []
    for rep in range(repeats):
        for tr_i, te_i in StratifiedKFold(2, shuffle=True,
                                          random_state=rep).split(ch.subject, ch.label):
            A = d[d.subject.isin(set(ch.subject.values[tr_i]))]
            B = d[d.subject.isin(set(ch.subject.values[te_i]))]
            if not (0 < B.err.sum() < len(B)):
                continue
            pa, pb = [], []
            for c in CH_COLS:
                m, sd = A[c].mean(), A[c].std()
                sign = np.sign(roc_auc_score(A.err, A[c]) - 0.5) or 1.0
                pa.append(sign * (A[c].to_numpy(float) - m) / (sd or 1))
                pb.append(sign * (B[c].to_numpy(float) - m) / (sd or 1))
            exA, exB = np.sum(pa, axis=0), np.sum(pb, axis=0)
            boA = -np.abs(A.fused - A.threshold).to_numpy()
            boB = -np.abs(B.fused - B.threshold).to_numpy()
            comb = ((boB - boA.mean()) / (boA.std() or 1)
                    + (exB - exA.mean()) / (exA.std() or 1))
            err = B.err.to_numpy()
            base.append(1 - err.mean())
            auc["Board"].append(roc_auc_score(err, boB))
            auc["Kênh ngoài"].append(roc_auc_score(err, exB))
            auc["Board + kênh ngoài"].append(roc_auc_score(err, comb))
            for c in COVERAGES:
                cov["Board"][c].append(risk_coverage(err, boB, repeats=50)[c])
                cov["Board + kênh ngoài"][c].append(risk_coverage(err, comb, repeats=50)[c])
    return auc, cov, float(np.mean(base))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-case", default="outputs/exp_critic_abstain/per_case_report.csv")
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--out", default="outputs/exp_critic_external")
    args = ap.parse_args()

    df, y, groups = load_features(args.features)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    d = build(args.per_case, df, y, groups)
    t = analyse(d, "BÁO CÁO — seed 60-79 (chưa dùng cho bất kỳ quyết định nào)")

    g = lambda k: t[t.scorer.str.startswith(k)].iloc[0]
    b, e, c = g("MỐC"), g("Kênh ngoài · gộp"), g("Board + kênh")
    print(f"\nĐIỀU KIỆN TIÊN QUYẾT — kênh ngoài có thêm được gì vào mốc Board không?")
    print(f"  Board một mình        AUC {b.auc:.3f}  · giữ 70% -> {b.cov_70:.3f}")
    print(f"  Kênh ngoài một mình   AUC {e.auc:.3f}  · giữ 70% -> {e.cov_70:.3f}")
    print(f"  Board + kênh ngoài    AUC {c.auc:.3f}  · giữ 70% -> {c.cov_70:.3f}")
    ok = c.cov_70 > b.cov_70 and c.auc > b.auc
    print(f"  -> {'THOẢ: đáng xây tầng Critic có kênh riêng' if ok else 'KHÔNG THOẢ: kênh ngoài không thêm gì'}")

    from scipy.stats import wilcoxon
    auc, cov, base = child_level_cv(d)
    print(f"\nKIỂM CHÉO THEO TRẺ — dấu và thang học trên 25 trẻ, chấm trên 25 trẻ chưa thấy")
    print(f"  accuracy nền trên nửa giữ riêng: {base:.3f}  <- HỆ KHÔNG ĐỔI")
    print(f"\n  {'Thước đo':<26}{'AUC lỗi':>10}{'KTC95 giữa lần chia':>24}")
    print("  " + "-" * 60)
    for k, v in auc.items():
        v = np.asarray(v)
        print(f"  {k:<26}{v.mean():>10.3f}"
              f"{f'{np.percentile(v, 2.5):.3f} – {np.percentile(v, 97.5):.3f}':>24}")
    print(f"\n  {'Tỉ lệ ca hệ vẫn tự kết luận':<26}"
          + "".join(f"{int(c*100):>10d}%" for c in COVERAGES))
    print("  " + "-" * 88)
    for k in cov:
        print(f"  {k:<26}" + "".join(f"{np.mean(cov[k][c]):>11.3f}" for c in COVERAGES))
    print(f"  {'Δ':<26}" + "".join(
        f"{np.mean(cov['Board + kênh ngoài'][c]) - np.mean(cov['Board'][c]):>+11.3f}"
        for c in COVERAGES))
    print()
    for c in (0.9, 0.8, 0.7, 0.6, 0.5):
        a = np.asarray(cov["Board + kênh ngoài"][c]); b = np.asarray(cov["Board"][c])
        print(f"    giữ {int(c*100)}%: Δ={a.mean()-b.mean():+.3f} "
              f"thắng {int((a > b).sum())}/{len(a)} p={wilcoxon(a, b).pvalue:.4f}")

    d.to_csv(out_dir / "per_case.csv", index=False)
    t.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps({"precondition_met": bool(ok),
                    "rows": t.to_dict(orient="records")},
                   ensure_ascii=False, indent=2, default=float), encoding="utf8")
    print(f"\nĐã ghi: {out_dir}")


if __name__ == "__main__":
    main()
