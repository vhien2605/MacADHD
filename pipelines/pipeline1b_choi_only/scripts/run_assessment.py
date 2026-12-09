"""
Chạy toàn bộ workflow MAS-ADHD cho một hoặc nhiều trẻ.

Mỗi ca được đánh giá bằng model KHÔNG hề thấy trẻ đó khi huấn luyện
(leave-one-subject-out), nên báo cáo sinh ra là trung thực chứ không phải
model đọc lại dữ liệu nó đã học.
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.board import fit_threshold, set_decision_threshold
from agents.llm import LLMClient
from agents.specialist import AGENTS, fit_agent
from agents.workflow import build_graph

WISC_KEYS = [
    ("Full_Scale_IQ", "Full-Scale IQ"),
    ("Freedom_from_distractibility", "Freedom from distractibility"),
    ("Processing_speed", "Processing speed"),
    ("Digit_span", "Digit span"),
]


def wisc_context(row: pd.Series) -> str:
    """WISC CHỈ dùng làm ngữ cảnh diễn giải — không bao giờ là đặc trưng dự đoán.

    Lý do: WISC là cổng tuyển chọn mẫu của chính nghiên cứu này, và các chỉ số
    khác biệt nhất (Freedom from distractibility, Processing speed) vốn là thang
    đo triệu chứng. Dùng nó để dự đoán chẩn đoán là lập luận vòng tròn.
    """
    parts = [f"{label}: {row[key]:.0f}" for key, label in WISC_KEYS
             if key in row and np.isfinite(row.get(key, np.nan))]
    if not parts:
        return "No WISC data for this child."
    # Thí nghiệm "WISC trong Board" (scripts/exp_mas_trace.py --wisc): cho Board dùng WISC
    # như một nguồn bằng chứng bổ sung. Tắt cờ thì giữ nguyên câu cấm như thiết kế gốc.
    if os.getenv("MASADHD_WISC_EVIDENCE") == "1":
        return (
            "; ".join(parts)
            + "\n(Population norm: mean 100, SD 15 for IQ/index scores; mean 10, SD 3 for subtests such as Digit span. "
              "You MAY use these scores as supplementary evidence when weighing the risk level, alongside the three "
              "specialist channels.)"
        )
    return (
        "; ".join(parts)
        + "\n(Background for interpretation only. It must NOT be used to raise or lower the risk level.)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Chạy workflow MAS-ADHD")
    ap.add_argument("--features", default="data/processed/features_v2_nowisc.csv")
    ap.add_argument("--subject", type=int, default=None, help="Mã trẻ; bỏ trống = chạy tất cả")
    ap.add_argument("--limit", type=int, default=None, help="Chỉ chạy N ca đầu")
    ap.add_argument("--out-dir", default="outputs/assessments")
    ap.add_argument("--no-llm", action="store_true", help="Chỉ dùng tầng luật, không gọi LLM")
    args = ap.parse_args()

    df_all = pd.read_csv(args.features)
    df = df_all[df_all.label.notna()].reset_index(drop=True)
    y = df.label.astype(int).to_numpy()
    norms = df[df.group == "Ctrl"]  # nhóm chứng làm gốc chuẩn hoá z

    llm = None if args.no_llm else LLMClient()
    if llm is not None and not llm.available:
        print("[cảnh báo] không đọc được khoá LLM — chạy ở chế độ thuần luật")
    graph = build_graph()

    targets = df[df.subject == args.subject] if args.subject else df
    if args.limit:
        targets = targets.head(args.limit)
    if targets.empty:
        print(f"Không tìm thấy trẻ {args.subject} trong bài toán T1.")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for pos in targets.index:
        row = df.loc[pos]
        subject = int(row.subject)
        t0 = time.time()

        # leave-one-subject-out: model không được thấy trẻ này
        train_mask = df.subject != subject
        df_tr, y_tr = df[train_mask], y[train_mask.to_numpy()]
        folds = [tr for tr, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
        agents = {name: fit_agent(df_tr, y_tr, name, folds) for name in AGENTS}
        set_decision_threshold(fit_threshold(df_tr, y_tr, agents, norms))

        result = graph.invoke({
            "subject_id": str(subject),
            "group_truth": row.group,
            "row": row,
            "norms": norms,
            "agents": agents,
            "wisc_context": wisc_context(row),
            "llm": llm,
            "allow_revision": True,
        })
        report = result["final_report"]
        (out_dir / f"subject_{subject:02d}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )

        final = report["board_final"]
        critic = report["critic_report"]
        correct = (final["final_risk_level"] == "high_risk") == (row.label == 1)
        summary.append({
            "subject": subject, "truth": row.group,
            "predicted": final["final_risk_level"],
            "confidence": final["overall_confidence"],
            "agreement": final["agreement_level"],
            "critic": critic["verdict"], "n_issues": len(critic["issues"]),
            "correct": correct,
        })
        print(
            f"[{subject:2d}] {row.group:9s} -> {final['final_risk_level']:10s} "
            f"conf={final['overall_confidence']:.2f} agree={final['agreement_level']:6s} "
            f"critic={critic['verdict']:6s}({len(critic['issues'])}) "
            f"{'ĐÚNG' if correct else 'SAI '} {time.time() - t0:5.1f}s",
            flush=True,
        )

    sdf = pd.DataFrame(summary)
    sdf.to_csv(out_dir / "summary.csv", index=False)
    print(f"\nĐộ chính xác hệ multi-agent: {sdf.correct.mean():.3f} trên {len(sdf)} ca")
    print(f"Critic yêu cầu sửa: {(sdf.critic == 'revise').sum()}/{len(sdf)} ca")
    print(f"Báo cáo lưu ở: {out_dir}")


if __name__ == "__main__":
    main()
