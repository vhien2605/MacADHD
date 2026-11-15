"""
Critic có vô dụng không? — kiểm chứng giả thuyết "Critic là bộ phân loại ca khó".

Bối cảnh: `exp_critic_ablation.py` đã chứng minh Critic không chạm vào điểm số
(150/150 ca trùng khít). Nhưng "không đổi điểm" KHÔNG đồng nghĩa "không mang
thông tin". Critic nêu trung bình 5,2 vấn đề mỗi ca, và số vấn đề đó chỉ tương
quan -0,48 với overall_confidence — tức nó không phải bản sao của confidence.

Câu hỏi đúng phải hỏi: nếu hệ TỪ CHỐI KẾT LUẬN ở những ca Critic kêu nhiều
nhất và đẩy sang chuyên gia, thì độ chính xác trên phần còn lại có tăng không?
Đây là bài toán selective prediction (El-Yaniv & Wiener 2010, JMLR 11:1605-1641);
trong sàng lọc lâm sàng nó chính là phân luồng: hệ chỉ nên tự tin ở ca nó làm được.

Phép so sánh quyết định là với `overall_confidence` — đại lượng đã có sẵn MÀ
KHÔNG CẦN Critic. Nếu xếp hạng theo Critic không hơn xếp hạng theo confidence
thì Critic đúng là thừa, kể cả ở vai trò này. Đó là phép thử công bằng, không
phải phép thử dựng sẵn để Critic thắng.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def auc_with_ci(err: np.ndarray, score: np.ndarray, n_boot: int = 4000,
                seed: int = 0) -> tuple[float, tuple[float, float]]:
    """AUC kèm khoảng tin cậy bootstrap.

    Bắt buộc phải có ở đây: cỡ mẫu tính theo SỐ CA SAI chứ không theo số lượt
    chấm, mà ca sai chỉ chiếm ~18%. Báo AUC trần trụi ở cỡ này dễ dẫn tới kết
    luận quá tay theo cả hai chiều.
    """
    rng = np.random.default_rng(seed)
    point = float(roc_auc_score(err, score))
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(err), len(err))
        if 0 < err[i].sum() < len(i):
            boots.append(roc_auc_score(err[i], score[i]))
    return point, (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def risk_coverage(err: np.ndarray, score: np.ndarray, rng: np.random.Generator,
                  coverages=COVERAGES) -> dict:
    """Độ chính xác trên phần GIỮ LẠI khi bỏ dần các ca bị chấm là đáng ngờ nhất.

    `score` cao = đáng ngờ. Hoà điểm được phá ngẫu nhiên: các thước đo rời rạc
    (số vấn đề Critic chỉ nhận 1-4) có rất nhiều ca hoà, và nếu để nguyên thứ tự
    thì kết quả phụ thuộc thứ tự dòng trong file chứ không phụ thuộc thước đo.
    """
    out = {}
    order = np.lexsort((rng.random(len(score)), -score))  # đáng ngờ nhất lên đầu
    for cov in coverages:
        n_keep = int(round(cov * len(err)))
        keep = order[len(err) - n_keep:]
        out[cov] = float(1.0 - err[keep].mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--numeric", nargs="+",
                    default=["outputs/exp_critic_numeric/numeric.csv"],
                    help="Một hoặc nhiều file numeric.csv; gộp lại để tăng cỡ mẫu")
    ap.add_argument("--repeats", type=int, default=200, help="Số lần phá hoà ngẫu nhiên")
    ap.add_argument("--out", default="outputs/exp_critic_numeric/triage.json")
    args = ap.parse_args()

    d = pd.concat([pd.read_csv(f) for f in args.numeric], ignore_index=True)
    assert not d.duplicated(["seed", "subject"]).any(), "trùng (seed, subject) giữa các file"
    d["pred"] = (d.risk_full >= 0.5).astype(int)
    d["err"] = (d.pred != d.label).astype(int)

    print(f"n = {len(d)} lượt chấm ({d.seed.nunique()} seed x {d.subject.nunique()} trẻ)")
    print(f"Độ chính xác toàn bộ: {1 - d.err.mean():.3f}  ({int(d.err.sum())} ca sai)\n")

    print("A. Số vấn đề Critic có dự báo được ca sai không?")
    print(f"   {'Số vấn đề':<12}{'Số ca':>8}{'Tỉ lệ sai':>12}")
    print("   " + "-" * 32)
    for k, g in d.groupby("n_critic_issues"):
        print(f"   {int(k):<12}{len(g):>8}{g.err.mean():>12.3f}")
    auc_issues, ci_issues = auc_with_ci(d.err.to_numpy(), d.n_critic_issues.to_numpy(float))
    auc_conf, ci_conf = auc_with_ci(d.err.to_numpy(), -d.conf_full.to_numpy(float))
    print(f"\n   AUC dự báo LỖI bằng số vấn đề Critic : {auc_issues:.3f}  "
          f"KTC95% [{ci_issues[0]:.3f}, {ci_issues[1]:.3f}]")
    print(f"   AUC dự báo LỖI bằng (1 - confidence)  : {auc_conf:.3f}  "
          f"KTC95% [{ci_conf[0]:.3f}, {ci_conf[1]:.3f}]")
    for name, a, ci in [("số vấn đề Critic", auc_issues, ci_issues),
                        ("(1 - confidence)", auc_conf, ci_conf)]:
        if ci[0] > 0.5:
            verdict = "dự báo được lỗi (KTC nằm trên 0,5)"
        elif ci[1] < 0.5:
            verdict = "dự báo NGƯỢC chiều (KTC nằm dưới 0,5)"
        else:
            verdict = "chưa có bằng chứng — KTC còn chứa 0,5"
        print(f"     {name:<20} -> {verdict}")

    print(f"\n   Theo verdict:")
    for v, g in d.groupby("critic_verdict"):
        print(f"     {v:<8} n={len(g):>4}  tỉ lệ sai = {g.err.mean():.3f}")

    print("\nB. Phân luồng: giữ lại bao nhiêu % ca thì độ chính xác bao nhiêu?")
    err = d.err.to_numpy()
    scorers = {
        "Critic — số vấn đề": d.n_critic_issues.to_numpy(float),
        "Không Critic — (1 - confidence)": -d.conf_full.to_numpy(float),
        "Kết hợp cả hai": None,   # điền bên dưới
        "Ngẫu nhiên (mốc dưới)": None,
    }
    z = lambda a: (a - a.mean()) / (a.std() or 1.0)
    scorers["Kết hợp cả hai"] = z(d.n_critic_issues.to_numpy(float)) + z(-d.conf_full.to_numpy(float))

    results = {}
    for name, sc in scorers.items():
        runs = []
        for r in range(args.repeats):
            rng = np.random.default_rng(r)
            s = rng.random(len(err)) if sc is None else sc
            runs.append(risk_coverage(err, s, rng))
        results[name] = {c: float(np.mean([x[c] for x in runs])) for c in COVERAGES}

    hdr = f"   {'Cách chọn ca để từ chối':<34}" + "".join(f"{int(c*100):>9d}%" for c in COVERAGES)
    print(hdr); print("   " + "-" * (len(hdr) - 3))
    for name, res in results.items():
        print(f"   {name:<34}" + "".join(f"{res[c]:>10.3f}" for c in COVERAGES))
    print(f"   {'':<34}" + "".join(f"{'':>10}" for c in COVERAGES))
    print(f"   (cột = tỉ lệ ca hệ vẫn tự kết luận; phần còn lại đẩy sang chuyên gia)")

    gain_c = results["Critic — số vấn đề"][0.7] - results["Ngẫu nhiên (mốc dưới)"][0.7]
    gain_f = results["Không Critic — (1 - confidence)"][0.7] - results["Ngẫu nhiên (mốc dưới)"][0.7]
    print(f"\n   Ở mức giữ 70%: Critic +{gain_c:.3f} so với ngẫu nhiên · "
          f"confidence +{gain_f:.3f}")
    verdict = ("Critic có giá trị riêng ở vai trò phân luồng"
               if results["Critic — số vấn đề"][0.7] > results["Không Critic — (1 - confidence)"][0.7]
               else "confidence đã làm được việc này, Critic không thêm gì")
    print(f"   -> {verdict}")

    Path(args.out).write_text(json.dumps({
        "n": int(len(d)), "overall_acc": float(1 - d.err.mean()),
        "n_errors": int(d.err.sum()),
        "auc_err_critic_issues": float(auc_issues), "ci_critic_issues": list(ci_issues),
        "auc_err_inv_confidence": float(auc_conf), "ci_inv_confidence": list(ci_conf),
        "corr_issues_risk": float(d.n_critic_issues.corr(d.risk_full)),
        "risk_coverage": {k: {str(c): v for c, v in r.items()} for k, r in results.items()},
    }, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nĐã ghi: {args.out}")


if __name__ == "__main__":
    main()
