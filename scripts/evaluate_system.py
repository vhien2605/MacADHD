"""
Đánh giá TOÀN HỆ MAS-ADHD theo giao thức bucket xoay vòng (kiểu evaluate_system.py
của MacDys) — khác với evaluate.py vốn chỉ đo tầng ML.

Cách làm:
  chia 50 trẻ thành K bucket (phân tầng theo nhãn, nhóm theo Subject)
  với mỗi bucket k:
      huấn luyện 3 specialist trên K-1 bucket còn lại
      chạy TRỌN workflow (Specialist -> Board -> Critic -> Board final) cho từng
      trẻ trong bucket k
  xoay vòng hết K bucket rồi gộp kết quả

Nhờ vậy mỗi trẻ được đánh giá bởi một hệ chưa từng thấy trẻ đó, và ta so được
trực tiếp: hệ multi-agent vs một RandomForest gộp phẳng, trên CÙNG bộ fold.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.board import rule_based_baseline
from agents.llm import LLMClient
from agents.specialist import AGENTS, QC_COLS, RF_PARAMS, fit_agent, run_specialist
from agents.workflow import build_graph
from scripts.run_assessment import wisc_context


def flat_rf_baseline(df, y, train_idx, test_idx) -> np.ndarray:
    """Baseline (vi): gộp toàn bộ đặc trưng vào MỘT RandomForest.

    Đây là bậc thang quan trọng nhất — nếu hệ multi-agent không vượt được nó thì
    việc phân rã agent không đem lại lợi ích về độ chính xác, và đóng góp phải
    được bảo vệ trên trục khả năng diễn giải.
    """
    cols = [c for c in df.columns
            if c.split("_")[0] in ("pupil", "gaze", "behav") and c not in QC_COLS]
    X = df[cols].to_numpy(dtype=float)
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(**RF_PARAMS)),
    ])
    model.fit(X[train_idx], y[train_idx])
    return model.predict_proba(X[test_idx])[:, 1]


def train_fold_threshold(df_tr, y_tr, agents, norms) -> float:
    """Ngưỡng quyết định tối ưu Youden's J, ước lượng CHỈ trên tập train của fold.

    Chạy được mà không cần LLM: điểm nguy cơ hợp nhất do tầng LUẬT sinh, nên
    hiệu chỉnh ngưỡng không tốn một lời gọi LLM nào.
    """
    risks = []
    for pos in df_tr.index:
        row = df_tr.loc[pos]
        reports = [run_specialist(agents[name], row, norms) for name in AGENTS]
        risks.append(rule_based_baseline(reports)["weighted_risk"])
    fpr, tpr, thr = roc_curve(y_tr, np.asarray(risks))
    return float(thr[int(np.argmax(tpr - fpr))])


def run_rotation(df, y, groups, norms_all, agents_cache, graph, llm, n_buckets, seed, verbose=True):
    """Một lượt xoay vòng đầy đủ qua tất cả bucket với một seed cho trước."""
    cv = StratifiedGroupKFold(n_buckets, shuffle=True, random_state=seed)
    system_risk = np.zeros(len(y))
    system_label = np.zeros(len(y), dtype=int)
    rf_risk = np.zeros(len(y))
    rows = []

    for k, (train_idx, test_idx) in enumerate(cv.split(df.index.to_numpy(), y, groups), start=1):
        t0 = time.time()
        df_tr, y_tr = df.iloc[train_idx], y[train_idx]

        # fold nội bộ CHỈ để ước lượng độ ổn định của SHAP, không để chọn gì
        inner = [tr for tr, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
        agents = {name: fit_agent(df_tr, y_tr, name, inner) for name in AGENTS}

        # nhóm chứng để chuẩn hoá z cũng lấy từ TRAIN, không được chạm vào test
        norms = df_tr[df_tr.group == "Ctrl"]
        if norms.empty:
            norms = norms_all

        rf_risk[test_idx] = flat_rf_baseline(df, y, train_idx, test_idx)
        threshold = train_fold_threshold(df_tr, y_tr, agents, norms)

        for pos in test_idx:
            row = df.loc[pos]
            result = graph.invoke({
                "subject_id": str(int(row.subject)),
                "group_truth": row.group,
                "row": row,
                "norms": norms,
                "agents": agents,
                "wisc_context": wisc_context(row),
                "llm": llm,
                "allow_revision": True,
            })
            report = result["final_report"]
            final = report["board_final"]
            system_risk[pos] = final["weighted_risk"]
            # nhãn theo ngưỡng đã hiệu chỉnh trên train, không phải 0,5 cứng
            system_label[pos] = int(final["weighted_risk"] >= threshold)
            rows.append({
                "seed": seed, "bucket": k, "subject": int(row.subject),
                "truth_group": row.group, "label": int(row.label),
                "system_risk": final["weighted_risk"], "system_label": system_label[pos],
                "confidence": final["overall_confidence"], "agreement": final["agreement_level"],
                "critic_verdict": report["critic_report"]["verdict"],
                "n_critic_issues": len(report["critic_report"]["issues"]),
                "rf_risk": rf_risk[pos],
                **{f"risk_{s['agent_name']}": s["risk_score"] for s in report["specialist_reports"]},
            })

        if verbose:
            acc_k = accuracy_score(y[test_idx], system_label[test_idx])
            print(f"    bucket {k}/{n_buckets}: {len(test_idx):2d} trẻ, acc={acc_k:.3f}, "
                  f"ngưỡng={threshold:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    return system_label, system_risk, rf_risk, rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Đánh giá toàn hệ MAS-ADHD theo bucket xoay vòng")
    ap.add_argument("--features", default="data/processed/features_v2_nowisc.csv")
    ap.add_argument("--buckets", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5, help="Số lần lặp toàn bộ vòng xoay bucket")
    ap.add_argument("--seed-start", type=int, default=0,
                    help="Seed bắt đầu. Dùng để báo cáo trên bộ seed KHÔNG tham gia chọn cấu hình.")
    ap.add_argument("--no-llm", action="store_true", help="Chỉ tầng luật — dùng cho ablation")
    ap.add_argument("--out", default="outputs/system_eval")
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    y = df.label.astype(int).to_numpy()
    groups = df.subject.to_numpy()
    norms_all = df[df.group == "Ctrl"]

    llm = None if args.no_llm else LLMClient()
    mode = "thuần luật" if (llm is None or not llm.available) else f"luật + {llm.model}"
    graph = build_graph()

    print(f"Đánh giá toàn hệ | {args.buckets} bucket xoay vòng | chế độ: {mode}")
    print(f"n={len(y)} trẻ ({(y == 0).sum()} Ctrl / {(y == 1).sum()} ADHD) | {args.seeds} seed\n")

    all_rows = []
    sys_metrics, rf_metrics = [], []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        print(f"  seed {seed}:")
        sys_label, sys_risk, rf_risk, rows = run_rotation(
            df, y, groups, norms_all, None, graph, llm, args.buckets, seed
        )
        all_rows.extend(rows)
        sys_metrics.append((accuracy_score(y, sys_label), f1_score(y, sys_label), roc_auc_score(y, sys_risk)))
        rf_label = (rf_risk >= 0.5).astype(int)
        rf_metrics.append((accuracy_score(y, rf_label), f1_score(y, rf_label), roc_auc_score(y, rf_risk)))
        print(f"    -> MAS-ADHD acc={sys_metrics[-1][0]:.3f} f1={sys_metrics[-1][1]:.3f} "
              f"auc={sys_metrics[-1][2]:.3f}\n", flush=True)

    sys_metrics = np.asarray(sys_metrics)
    rf_metrics = np.asarray(rf_metrics)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(all_rows).sort_values(["seed", "subject"])
    suffix = "rule" if (llm is None or not llm.available) else "llm"
    detail.to_csv(out_dir / f"per_subject_{suffix}.csv", index=False)

    def line(name, m):
        return (f"{name:<34}"
                f"{m[:, 0].mean():>8.3f} ±{m[:, 0].std():<5.3f}"
                f"{m[:, 1].mean():>8.3f} ±{m[:, 1].std():<5.3f}"
                f"{m[:, 2].mean():>8.3f} ±{m[:, 2].std():<5.3f}")

    print()
    hdr = f"{'Cấu hình':<34}{'Accuracy':>14}{'F1':>14}{'AUC':>14}"
    print(hdr); print("-" * len(hdr))
    print(line("RandomForest gộp phẳng", rf_metrics))
    print(line(f"Hệ MAS-ADHD", sys_metrics))
    delta = sys_metrics.mean(axis=0) - rf_metrics.mean(axis=0)
    print(f"{'chênh lệch':<34}{delta[0]:>+8.3f}{'':>6}{delta[1]:>+8.3f}{'':>6}{delta[2]:>+8.3f}")

    critic_revise = (detail.critic_verdict == "revise").sum()
    print(f"\nCritic yêu cầu sửa: {critic_revise}/{len(detail)} ca "
          f"(trung bình {detail.n_critic_issues.mean():.1f} vấn đề/ca)")
    print(f"Mức đồng thuận: " + ", ".join(
        f"{k}={v}" for k, v in detail.agreement.value_counts().items()))
    print(f"Chi tiết từng ca: {out_dir / f'per_subject_{suffix}.csv'}")

    summary = {
        "mode": mode, "buckets": args.buckets, "seeds": args.seeds, "seed_start": args.seed_start, "n": int(len(y)),
        "rf_flat": {"acc": [float(rf_metrics[:, 0].mean()), float(rf_metrics[:, 0].std())],
                    "f1": [float(rf_metrics[:, 1].mean()), float(rf_metrics[:, 1].std())],
                    "auc": [float(rf_metrics[:, 2].mean()), float(rf_metrics[:, 2].std())]},
        "macadhd": {"acc": [float(sys_metrics[:, 0].mean()), float(sys_metrics[:, 0].std())],
                    "f1": [float(sys_metrics[:, 1].mean()), float(sys_metrics[:, 1].std())],
                    "auc": [float(sys_metrics[:, 2].mean()), float(sys_metrics[:, 2].std())]},
        "critic_revise_rate": float(critic_revise / len(detail)),
        "agreement": {str(k): int(v) for k, v in detail.agreement.value_counts().items()},
    }
    (out_dir / f"summary_{suffix}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
