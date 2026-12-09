"""
Lối cuối còn mở cho Critic: đổi "CÓ NÊN quyết định không", không đổi "quyết định gì".

Vì sao đây là lối duy nhất còn lại. Critic chỉ đọc báo cáo Specialist và bản nháp
Board; nó không chạm dữ liệu thô nào mà Specialist chưa dùng. Về mặt thông tin nó
KHÔNG THỂ thêm thông tin vào điểm nguy cơ — chỉ có thể nắn lại thứ đã có. Thí
nghiệm nối trọng số (exp_critic_wiring) đã cho thấy nắn lại làm kết quả xấu đi ở
n=50. Còn lại đúng một chỗ: từ chối kết luận ở ca hệ dễ sai, đẩy sang chuyên gia.

Lần đo trước (exp_critic_triage) dùng SỐ VẤN ĐỀ Critic nêu và kết luận Critic thua
cả ngẫu nhiên. Nhưng đại lượng đó tương quan +0,57 với chính điểm nguy cơ — nó đo
"ca này nguy cơ cao", không đo "ca này dễ sai". Đó là lỗi chọn thước đo, không phải
kết luận về Critic. Ở đây thử các tín hiệu bất định THẬT của Critic:

  U1  bất đồng giữa ba kênh = max(pct) - min(pct)
      Phương sai của ensemble là ước lượng bất định epistemic kinh điển; đây đúng
      là thứ Critic được thiết kế để phát hiện (check `agreement`).
  U2  số kênh lệch khỏi nhãn đa số
  U4  1 - data_quality        (check `data_quality` của Critic)
  U5  1 - độ ổn định trung bình (check `evidence_consistency` của Critic)
  U6  gộp U1+U4+U5 đã chuẩn hoá z — CHỈ dùng tín hiệu Critic

ĐỐI CHỨNG BẮT BUỘC:
  U3  1 - |điểm hợp nhất - ngưỡng|  — độ tin cậy của BOARD, có sẵn không cần Critic
  U7  U3 + U6                       — Board cộng Critic

Câu hỏi quyết định là U7 có hơn U3 không. Nếu không thì Critic không thêm gì, kể
cả ở vai trò này. So U6 với U3 để biết Critic một mình mạnh yếu ra sao.

Giao thức seed giữ nguyên: chọn công thức trên seed 0-9, báo cáo trên seed 60-79.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.metrics import roc_curve

CHANNELS = ["Pupillometry", "Oculomotor", "Behavioral"]
COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def per_case(dump: pd.DataFrame) -> pd.DataFrame:
    """Gom dump (mỗi hàng một kênh) thành một hàng mỗi ca, kèm các tín hiệu bất định.

    Ngưỡng quyết định vẫn là Youden ước lượng trên tập train của fold, đúng như hệ
    thật — để "ca sai" ở đây là ca hệ thật sự sai, không phải hiện vật của ngưỡng khác.
    """
    rows = []
    for (seed, bucket), gb in dump.groupby(["seed", "bucket"]):
        wide = gb.pivot_table(index=["split", "subject", "label"], columns="channel",
                              values=["pct", "pred_label", "stability", "data_quality"])
        wide = wide.reset_index()
        pct = wide[[("pct", c) for c in CHANNELS]].to_numpy(float)
        fused = pct.mean(axis=1)
        wide["fused"] = fused
        wide["spread"] = pct.max(axis=1) - pct.min(axis=1)
        pl = wide[[("pred_label", c) for c in CHANNELS]].to_numpy(float)
        maj = (pl.mean(axis=1) >= 0.5).astype(float)
        wide["n_dissent"] = (pl != maj[:, None]).sum(axis=1)
        wide["stab"] = wide[[("stability", c) for c in CHANNELS]].to_numpy(float).mean(axis=1)
        wide["dq"] = wide[[("data_quality", c) for c in CHANNELS]].to_numpy(float).mean(axis=1)
        wide.columns = [c[0] if isinstance(c, tuple) and c[1] == "" else
                        (f"{c[0]}_{c[1]}" if isinstance(c, tuple) else c) for c in wide.columns]

        tr = wide[wide.split == "train"]
        fpr, tpr, thr = roc_curve(tr.label, tr.fused)
        t = float(thr[int(np.argmax(tpr - fpr))])

        te = wide[wide.split == "test"].copy()
        te["threshold"] = t
        te["pred"] = (te.fused >= t).astype(int)
        te["err"] = (te.pred != te.label).astype(int)
        te["seed"], te["bucket"] = seed, bucket
        rows.append(te)
    return pd.concat(rows, ignore_index=True)


def z(a: np.ndarray) -> np.ndarray:
    s = a.std()
    return (a - a.mean()) / (s if s > 0 else 1.0)


def scorers(d: pd.DataFrame) -> dict:
    """Điểm càng cao = càng đáng ngờ (dễ sai)."""
    u1 = d.spread.to_numpy(float)
    u2 = d.n_dissent.to_numpy(float)
    u3 = -np.abs(d.fused.to_numpy(float) - d.threshold.to_numpy(float))
    u4 = 1.0 - d.dq.to_numpy(float)
    u5 = 1.0 - d.stab.to_numpy(float)
    u6 = z(u1) + z(u4) + z(u5)
    return {
        "U1 · bất đồng giữa 3 kênh (Critic)": u1,
        "U2 · số kênh lệch đa số (Critic)": u2,
        "U4 · 1 − data_quality (Critic)": u4,
        "U5 · 1 − độ ổn định (Critic)": u5,
        "U6 · gộp CHỈ tín hiệu Critic": u6,
        "U3 · ĐỐI CHỨNG Board: khoảng cách tới ngưỡng": u3,
        "U7 · Board + Critic": z(u3) + z(u6),
    }


def risk_coverage(err, score, repeats=200) -> dict:
    out = {c: [] for c in COVERAGES}
    for r in range(repeats):
        rng = np.random.default_rng(r)
        order = np.lexsort((rng.random(len(score)), -np.asarray(score)))
        for cov in COVERAGES:
            keep = order[len(err) - int(round(cov * len(err))):]
            out[cov].append(1.0 - err[keep].mean())
    return {c: float(np.mean(v)) for c, v in out.items()}


def auc_ci(err, score, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    pt = float(roc_auc_score(err, score))
    b = []
    for _ in range(n_boot):
        i = rng.integers(0, len(err), len(err))
        if 0 < err[i].sum() < len(i):
            b.append(roc_auc_score(err[i], score[i]))
    return pt, (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def report(d: pd.DataFrame, title: str) -> pd.DataFrame:
    err = d.err.to_numpy()
    print(f"\n{title}")
    print(f"  n = {len(d)} lượt chấm · {int(err.sum())} ca sai · "
          f"accuracy toàn bộ {1 - err.mean():.3f}")
    rng = np.random.default_rng(0)
    rows = []
    rc_rand = risk_coverage(err, rng.random(len(err)))
    hdr = (f"\n  {'Thước đo bất định':<46}{'AUC lỗi':>9}{'KTC 95%':>18}"
           + "".join(f"{int(c*100):>8d}%" for c in COVERAGES[1:]))
    print(hdr); print("  " + "-" * (len(hdr) - 3))
    for name, sc in scorers(d).items():
        a, ci = auc_ci(err, np.asarray(sc, dtype=float))
        rc = risk_coverage(err, sc)
        print(f"  {name:<46}{a:>9.3f}{f'{ci[0]:.3f}–{ci[1]:.3f}':>18}"
              + "".join(f"{rc[c]:>9.3f}" for c in COVERAGES[1:]))
        rows.append({"scorer": name, "auc_err": a, "ci_lo": ci[0], "ci_hi": ci[1],
                     **{f"cov_{int(c*100)}": rc[c] for c in COVERAGES}})
    print(f"  {'(mốc dưới) chọn ngẫu nhiên':<46}{0.5:>9.3f}{'—':>18}"
          + "".join(f"{rc_rand[c]:>9.3f}" for c in COVERAGES[1:]))
    rows.append({"scorer": "ngẫu nhiên", "auc_err": 0.5, "ci_lo": None, "ci_hi": None,
                 **{f"cov_{int(c*100)}": rc_rand[c] for c in COVERAGES}})
    print(f"\n  (cột % = tỉ lệ ca hệ vẫn tự kết luận; phần còn lại đẩy sang chuyên gia)")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", default="outputs/exp_critic_wiring/dump_select.csv")
    ap.add_argument("--report", default="outputs/exp_critic_wiring/dump_report.csv")
    ap.add_argument("--out", default="outputs/exp_critic_abstain")
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    t_sel = report(per_case(pd.read_csv(args.select)),
                   "CHỌN CÔNG THỨC — seed 0-9")
    d_rep = per_case(pd.read_csv(args.report))
    t_rep = report(d_rep, "BÁO CÁO — seed 60-79 (chưa dùng cho bất kỳ quyết định nào)")

    g = lambda t, k: t[t.scorer.str.startswith(k)].iloc[0]
    u3, u6, u7 = g(t_rep, "U3"), g(t_rep, "U6"), g(t_rep, "U7")
    print(f"\nCÂU HỎI QUYẾT ĐỊNH — Critic có thêm gì vào cái Board đã có không?")
    print(f"  Board một mình (U3)      AUC {u3.auc_err:.3f} · giữ 70% -> {u3.cov_70:.3f}")
    print(f"  Critic một mình (U6)     AUC {u6.auc_err:.3f} · giữ 70% -> {u6.cov_70:.3f}")
    print(f"  Board + Critic (U7)      AUC {u7.auc_err:.3f} · giữ 70% -> {u7.cov_70:.3f}")
    print(f"  -> {'Critic THÊM được giá trị' if u7.cov_70 > u3.cov_70 else 'Critic không thêm gì vào Board'}")

    t_sel.to_csv(out_dir / "select.csv", index=False)
    t_rep.to_csv(out_dir / "report.csv", index=False)
    d_rep.to_csv(out_dir / "per_case_report.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps({"report": t_rep.to_dict(orient="records")},
                   ensure_ascii=False, indent=2, default=float), encoding="utf8")
    print(f"\nĐã ghi: {out_dir}")


if __name__ == "__main__":
    main()
