"""
Nối Critic vào tầng hợp nhất — cho nó một vai trò phản biện đo được.

VẤN ĐỀ. Board giả định ba kênh đáng tin như nhau: sum rule cho mỗi kênh đúng
1/3, bất kể kênh đó nói gì và bằng chứng của nó có tái lập hay không. Critic
hiện phát hiện được chỗ giả định đó sai, nhưng phát hiện ấy chỉ đi vào câu chữ.

Ý TƯỞNG. Cho Critic phản biện đúng giả định đó: kênh nào có bằng chứng kém ổn
định qua các fold thì bị hạ trọng số khi hợp nhất.

TÍN HIỆU NÀO DÙNG ĐƯỢC. Đo trước khi thiết kế (xem README của thí nghiệm):
  - data_quality  KHÔNG dùng được. Nó giống hệt nhau ở cả ba kênh vì
    `run_specialist` tính quality = available x pupil_valid_rate — lấy tỉ lệ
    hợp lệ của ĐỒNG TỬ để chấm chất lượng cho cả kênh gaze và kênh hành vi.
    SD giữa ba kênh đo được đúng bằng 0,0000.
  - small_sample  KHÔNG dùng được, cũng không đổi giữa các kênh.
  - shap_stability  DÙNG ĐƯỢC. Oculomotor 0,241 / Pupillometry 0,375 /
    Behavioral 0,476 — đúng thứ tự với AUC đo riêng của ba kênh.

RÀNG BUỘC. Mọi trọng số phải ước lượng TRONG FOLD TRAIN, không hằng số đặt tay.
shap_stability thoả: nó tính từ các fold trong của tập train, không nhìn test.

ĐỐI CHỨNG BẮT BUỘC. Biến thể V4 cân trọng số bằng AUC out-of-fold của từng kênh
— một ước lượng độ tin cậy KHÔNG CẦN CRITIC. Nếu V4 ngang hoặc hơn các biến thể
dùng Critic thì kết luận vẫn là Critic không thêm gì, chỉ khác là lần này ta đã
cho nó cơ hội thật. Không có đối chứng này thì thí nghiệm là dựng sẵn để thắng.

GIAO THỨC SEED. Chọn biến thể trên seed 0-9 (bộ vốn dùng để chọn cấu hình), báo
cáo trên seed 60-79 (bộ CHƯA đụng tới bao giờ). Seed 40-59 đã tiêu cho ba thí
nghiệm trước nên không dùng lại ở đây.

Script chạy hai pha: `dump` chạy pipeline thật (đắt, có SHAP) và ghi ra đặc
trưng từng ca; `eval` đọc file đó rồi chấm mọi biến thể (rẻ). Tách ra để thêm
biến thể mới không phải chạy lại pipeline.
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import (AGENTS, _shap_contributions, fit_agent,  # noqa: E402
                                make_model, run_specialist)
from scripts._bench import load_features  # noqa: E402

CHANNELS = list(AGENTS)


# ----------------------------------------------------------------- pha DUMP --
def _dump_one_seed(df, y, groups, seed, n_buckets) -> list:
    rows = []
    if True:
        cv = StratifiedGroupKFold(n_buckets, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(cv.split(df.index.to_numpy(), y, groups), start=1):
            df_tr, y_tr = df.iloc[tr], y[tr]
            inner = [i for i, _ in
                     StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
            agents = {n: fit_agent(df_tr, y_tr, n, inner) for n in AGENTS}
            norms = df_tr[df_tr.group == "Ctrl"]
            if norms.empty:
                norms = df[df.group == "Ctrl"]

            # AUC out-of-fold của từng kênh, ước lượng CHỈ trong tập train.
            # Đây là đối chứng V4: độ tin cậy kênh đo được mà không cần Critic.
            ch_auc = {}
            for name in CHANNELS:
                cols = agents[name].columns
                X_tr = df_tr[cols].to_numpy(dtype=float)
                oof = np.full(len(X_tr), np.nan)
                for fold_tr in inner:
                    m = make_model()
                    m.fit(X_tr[fold_tr], y_tr[fold_tr])
                    held = np.setdiff1d(np.arange(len(X_tr)), fold_tr)
                    oof[held] = m.predict_proba(X_tr[held])[:, 1]
                ok = np.isfinite(oof)
                ch_auc[name] = float(roc_auc_score(y_tr[ok], oof[ok])) if ok.sum() > 1 else 0.5

            # SHAP tính THEO LÔ, một explainer cho mỗi (bucket, kênh).
            # `run_specialist` dựng lại TreeExplainer cho từng trẻ -> 750 lần
            # dựng mỗi seed, chiếm gần hết thời gian chạy. Các đại lượng dưới
            # đây tái hiện đúng công thức của run_specialist (risk_score,
            # cohort_percentile, top-3 theo |SHAP|, data_quality), chỉ khác
            # cách gọi. 15 lần dựng explainer mỗi seed thay vì 750.
            for name in CHANNELS:
                agent = agents[name]
                X_all = df[agent.columns].to_numpy(dtype=float)
                risk_all = agent.model.predict_proba(X_all)[:, 1]
                contrib_all = _shap_contributions(agent.model, X_all)
                finite = np.isfinite(X_all)
                for split, idx in (("train", tr), ("test", te)):
                    for pos in idx:
                        row = df.loc[pos]
                        order = np.argsort(-np.abs(contrib_all[pos]))[:3]
                        quality = (finite[pos].mean()
                                   * float(row.get("pupil_valid_rate", 1.0) or 1.0))
                        rows.append({
                            "seed": seed, "bucket": k, "split": split,
                            "subject": int(row.subject), "label": int(row.label),
                            "channel": name,
                            "pct": agent.percentile(float(risk_all[pos])),
                            "raw": float(risk_all[pos]),
                            "pred_label": int(risk_all[pos] >= 0.5),
                            "stability": float(np.mean([agent.stability(j) for j in order])),
                            "data_quality": round(min(quality, 1.0), 3),
                            "fold_auc": ch_auc[name],
                        })
    return rows


def dump(df, y, groups, seeds, n_buckets, out_path: Path, jobs: int = 10) -> pd.DataFrame:
    """Chạy song song theo seed — mỗi seed độc lập, không chia sẻ trạng thái."""
    chunks = Parallel(n_jobs=jobs, verbose=5)(
        delayed(_dump_one_seed)(df, y, groups, s, n_buckets) for s in seeds)
    out = pd.DataFrame([r for c in chunks for r in c])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


# ----------------------------------------------------------------- pha EVAL --
def _norm(w: np.ndarray) -> np.ndarray:
    s = w.sum()
    return np.full(len(w), 1.0 / len(w)) if s <= 0 else w / s


VARIANTS = {
    "V0 · sum rule đều tay (hiện tại)":
        lambda P, S, Q, A: np.full(len(S), 1.0 / len(S)),
    "V1 · Critic: trọng số ∝ độ ổn định":
        lambda P, S, Q, A: _norm(S),
    "V2 · Critic: trọng số ∝ độ ổn định²":
        lambda P, S, Q, A: _norm(S ** 2),
    "V3 · Critic: loại kênh kém ổn định nhất":
        lambda P, S, Q, A: _norm((S > S.min()).astype(float)),
    "V4 · ĐỐI CHỨNG không Critic: ∝ AUC in-fold":
        lambda P, S, Q, A: _norm(np.clip(A - 0.5, 0, None)),
}


def fuse_variant(g: pd.DataFrame, weight_fn) -> float:
    """Một ca: lấy ba kênh theo đúng thứ tự rồi hợp nhất bằng trọng số của biến thể."""
    g = g.set_index("channel").loc[CHANNELS]
    P = g.pct.to_numpy(float)
    w = weight_fn(P, g.stability.to_numpy(float),
                  g.data_quality.to_numpy(float), g.fold_auc.to_numpy(float))
    return float(np.dot(w, P))


def evaluate(dump_df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for vname, wfn in VARIANTS.items():
        per_seed = []
        for seed, gs in dump_df.groupby("seed"):
            risk = np.zeros(0); lab = np.zeros(0, dtype=int); truth = np.zeros(0, dtype=int)
            for k, gb in gs.groupby("bucket"):
                tr = gb[gb.split == "train"]
                te = gb[gb.split == "test"]
                s_tr = np.array([fuse_variant(g, wfn) for _, g in tr.groupby("subject")])
                y_tr = np.array([g.label.iloc[0] for _, g in tr.groupby("subject")])
                fpr, tpr, thr = roc_curve(y_tr, s_tr)
                t = float(thr[int(np.argmax(tpr - fpr))])

                s_te = np.array([fuse_variant(g, wfn) for _, g in te.groupby("subject")])
                y_te = np.array([g.label.iloc[0] for _, g in te.groupby("subject")])
                risk = np.r_[risk, s_te]; truth = np.r_[truth, y_te]
                lab = np.r_[lab, (s_te >= t).astype(int)]
            per_seed.append((accuracy_score(truth, lab), f1_score(truth, lab),
                             roc_auc_score(truth, risk)))
        m = np.asarray(per_seed)
        out.append({"variant": vname, "n_seeds": len(m),
                    "acc": m[:, 0].mean(), "acc_sd": m[:, 0].std(),
                    "f1": m[:, 1].mean(), "f1_sd": m[:, 1].std(),
                    "auc": m[:, 2].mean(), "auc_sd": m[:, 2].std(),
                    "_per_seed_auc": m[:, 2].tolist(), "_per_seed_acc": m[:, 0].tolist()})
    return pd.DataFrame(out)


def show(tbl: pd.DataFrame, title: str) -> None:
    from scipy.stats import wilcoxon
    base = tbl[tbl.variant.str.startswith("V0")].iloc[0]
    print(f"\n{title}")
    print(f"{'Biến thể':<40}{'Accuracy':>16}{'F1':>16}{'AUC':>16}{'ΔAUC vs V0':>13}{'p':>9}")
    print("-" * 110)
    for _, r in tbl.iterrows():
        if r.variant.startswith("V0"):
            d, p = "      —     ", "    —    "
        else:
            da = np.asarray(r._per_seed_auc) - np.asarray(base._per_seed_auc)
            d = f"{da.mean():>+13.3f}"
            p = (f"{float(wilcoxon(r._per_seed_auc, base._per_seed_auc).pvalue):>9.4f}"
                 if np.any(da != 0) else "    1,000")
        print(f"{r.variant:<40}{r.acc:>9.3f} ±{r.acc_sd:<5.3f}{r.f1:>9.3f} ±{r.f1_sd:<5.3f}"
              f"{r.auc:>9.3f} ±{r.auc_sd:<5.3f}{d}{p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Nối Critic vào tầng hợp nhất rồi đo lại")
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--buckets", type=int, default=5)
    ap.add_argument("--select-seeds", type=int, nargs=2, default=[0, 10],
                    help="[đầu, số lượng] — bộ seed để CHỌN biến thể")
    ap.add_argument("--report-seeds", type=int, nargs=2, default=[60, 20],
                    help="[đầu, số lượng] — bộ seed để BÁO CÁO, chưa dùng bao giờ")
    ap.add_argument("--out", default="outputs/exp_critic_wiring")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--reuse-dump", action="store_true")
    args = ap.parse_args()

    df, y, groups = load_features(args.features)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    sel = list(range(args.select_seeds[0], args.select_seeds[0] + args.select_seeds[1]))
    rep = list(range(args.report_seeds[0], args.report_seeds[0] + args.report_seeds[1]))

    frames = {}
    for tag, seeds in (("select", sel), ("report", rep)):
        path = out_dir / f"dump_{tag}.csv"
        if args.reuse_dump and path.exists():
            frames[tag] = pd.read_csv(path)
            print(f"Dùng lại {path}")
        else:
            print(f"Chạy pipeline cho bộ {tag}: seed {seeds[0]}-{seeds[-1]}")
            frames[tag] = dump(df, y, groups, seeds, args.buckets, path, args.jobs)

    tbl_sel = evaluate(frames["select"])
    show(tbl_sel, f"CHỌN BIẾN THỂ — seed {sel[0]}-{sel[-1]} (bộ vốn dùng để chọn cấu hình)")

    critic = tbl_sel[tbl_sel.variant.str.contains("Critic")]
    best = critic.loc[critic.auc.idxmax()]
    print(f"\n-> Biến thể Critic tốt nhất trên bộ chọn: {best.variant}")

    tbl_rep = evaluate(frames["report"])
    show(tbl_rep, f"BÁO CÁO — seed {rep[0]}-{rep[-1]} (chưa dùng cho bất kỳ quyết định nào)")

    r_best = tbl_rep[tbl_rep.variant == best.variant].iloc[0]
    r_base = tbl_rep[tbl_rep.variant.str.startswith("V0")].iloc[0]
    r_ctrl = tbl_rep[tbl_rep.variant.str.startswith("V4")].iloc[0]
    print(f"\nKẾT LUẬN trên bộ báo cáo")
    print(f"  {'Critic (' + best.variant.split('·')[1].strip() + ')':<44}"
          f"AUC {r_best.auc:.3f}  acc {r_best.acc:.3f}")
    print(f"  {'Sum rule đều tay (hiện tại)':<44}AUC {r_base.auc:.3f}  acc {r_base.acc:.3f}")
    print(f"  {'Đối chứng không Critic (AUC in-fold)':<44}"
          f"AUC {r_ctrl.auc:.3f}  acc {r_ctrl.acc:.3f}")
    verdict = ("Critic có đóng góp đo được, và hơn cả đối chứng không Critic"
               if r_best.auc > r_base.auc and r_best.auc > r_ctrl.auc else
               "Critic vẫn chưa kiếm được chỗ đứng bằng số liệu")
    print(f"  -> {verdict}")

    for tag, t in (("select", tbl_sel), ("report", tbl_rep)):
        t.drop(columns=[c for c in t.columns if c.startswith("_")]).to_csv(
            out_dir / f"summary_{tag}.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps({
        "select_seeds": sel, "report_seeds": rep,
        "chosen_variant": best.variant,
        "report": tbl_rep.drop(columns=[c for c in tbl_rep.columns
                                        if c.startswith("_")]).to_dict(orient="records"),
    }, ensure_ascii=False, indent=2, default=float), encoding="utf8")
    print(f"\nĐã ghi: {out_dir}")


if __name__ == "__main__":
    main()
