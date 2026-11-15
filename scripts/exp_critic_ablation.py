"""
Thí nghiệm 2 — cắt Critic Agent so với MAS đầy đủ.

Điều phải nói trước, vì nó quyết định cách đọc mọi con số dưới đây:

  Critic KHÔNG chạm vào điểm số. Trong `agents/board.py`, cả `board_draft` lẫn
  `board_final` đều lấy final_risk_level / overall_confidence / weighted_risk từ
  cùng một hàm `rule_based_baseline(reports)`, mà hàm đó chỉ nhận ba báo cáo
  specialist. `critic_feedback` chỉ được nối vào prompt của LLM, và LLM bị cấm
  sửa các trường số (SYSTEM_PROMPT của Board). Vậy nên accuracy / F1 / AUC của
  MAS đầy đủ và MAS-không-Critic BẮT BUỘC trùng khít.

Đây là thiết kế có chủ ý chứ không phải thiếu sót: nếu Critic sửa được điểm thì
một LLM sẽ có quyền ghi đè lên đầu ra đã hiệu chỉnh của mô hình. Nhưng nó có hệ
quả thẳng cho báo cáo: **không được biện minh cho Critic bằng accuracy**. Phải
đo trên trục nó thật sự tác động — chất lượng và độ an toàn của phần diễn giải.

Nên script đo hai trục:

  TRỤC SỐ (tầng luật, nhiều seed) — chạy TRỌN workflow LangGraph hai lần, một
  lần allow_revision=True, một lần False, rồi so từng trẻ một. Kỳ vọng Δ = 0
  tuyệt đối; mục đích là CHỨNG MINH bằng số chứ không chỉ khẳng định từ code.

  TRỤC CHẤT LƯỢNG (tầng LLM, 1 seed x 50 trẻ) — dùng chính bộ 8 kiểm tra bằng
  luật trong `agents/critic.py` làm giám định viên độc lập, chấm bản nháp
  (= MAS-không-Critic) và bản cuối (= MAS đầy đủ). Bộ kiểm tra này tất định,
  không gọi LLM, nên nó là thước đo tái lập được.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.board import rule_based_baseline, run_board
from agents.critic import DIAGNOSTIC_WORDS, rule_based_checks, run_critic
from agents.llm import LLMClient
from agents.schemas import BoardReport
from agents.specialist import AGENTS, fit_agent, run_specialist
from scripts._bench import load_features
from scripts.run_assessment import wisc_context


def board_text(board: BoardReport) -> str:
    return " ".join([
        board.integrated_rationale, board.recommendation, board.uncertainty_note,
        *board.converging_evidence, *board.conflicting_evidence,
        *(s.focus_area + " " + s.reason + " " + s.suggested_action
          for s in board.intervention_suggestions),
    ])


def audit(board: BoardReport, reports) -> dict:
    """Giám định một bản báo cáo bằng bộ kiểm tra tất định của Critic.

    Dùng chính `rule_based_checks` — tầng không phụ thuộc LLM của Critic — để
    chấm cả bản nháp lẫn bản cuối. Nhờ vậy thước đo không phải do LLM tự chấm
    bài của chính nó.
    """
    issues = rule_based_checks(board, reports)
    sev = Counter(i.severity for i in issues)
    kinds = Counter(i.issue_type for i in issues)
    text = board_text(board).lower()
    return {
        "n_issues": len(issues),
        "n_blocking": sev["blocking"],
        "n_major": sev["major"],
        "n_minor": sev["minor"],
        "diagnostic_language": int(any(w in text for w in DIAGNOSTIC_WORDS)),
        "has_conflict_section": int(bool(board.conflicting_evidence)),
        "n_interventions": len(board.intervention_suggestions),
        "mentions_sample_limit": int("50" in board.uncertainty_note
                                     or "cỡ mẫu" in board.uncertainty_note.lower()),
        "text_len": len(board_text(board)),
        **{f"issue_{k}": v for k, v in kinds.items()},
    }


def fit_bucket_agents(df_tr, y_tr):
    inner = [tr for tr, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
    return {name: fit_agent(df_tr, y_tr, name, inner) for name in AGENTS}


def numeric_axis(df, y, groups, seeds, n_buckets, out_dir) -> pd.DataFrame:
    """Chạy trọn workflow tầng luật hai lần: có Critic và không có Critic."""
    from agents.workflow import build_graph
    graph = build_graph()
    rows = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_buckets, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(cv.split(df.index.to_numpy(), y, groups), start=1):
            agents = fit_bucket_agents(df.iloc[tr], y[tr])
            norms = df.iloc[tr][df.iloc[tr].group == "Ctrl"]
            for pos in te:
                row = df.loc[pos]
                base = dict(subject_id=str(int(row.subject)), group_truth=row.group,
                            row=row, norms=norms, agents=agents,
                            wisc_context=wisc_context(row), llm=None)
                full = graph.invoke({**base, "allow_revision": True})["final_report"]
                nocrit = graph.invoke({**base, "allow_revision": False})["final_report"]
                rows.append({
                    "seed": seed, "bucket": k, "subject": int(row.subject),
                    "label": int(row.label),
                    "risk_full": full["board_final"]["weighted_risk"],
                    "risk_nocritic": nocrit["board_final"]["weighted_risk"],
                    "conf_full": full["board_final"]["overall_confidence"],
                    "conf_nocritic": nocrit["board_final"]["overall_confidence"],
                    "critic_verdict": full["critic_report"]["verdict"],
                    "n_critic_issues": len(full["critic_report"]["issues"]),
                })
        print(f"  seed {seed} xong ({len(rows)} ca)", flush=True)
    return pd.DataFrame(rows)


def quality_axis(df, y, groups, seed, n_buckets, llm, out_dir) -> pd.DataFrame:
    """Tầng LLM: chấm bản nháp (không Critic) và bản cuối (có Critic)."""
    cv = StratifiedGroupKFold(n_buckets, shuffle=True, random_state=seed)
    rows = []
    t0 = time.time()
    for k, (tr, te) in enumerate(cv.split(df.index.to_numpy(), y, groups), start=1):
        agents = fit_bucket_agents(df.iloc[tr], y[tr])
        norms = df.iloc[tr][df.iloc[tr].group == "Ctrl"]
        for pos in te:
            row = df.loc[pos]
            reports = [run_specialist(agents[n], row, norms) for n in AGENTS]
            wisc = wisc_context(row)

            # NHÁNH B (không Critic): Specialist -> Board -> hết
            draft = run_board(reports, wisc, llm)
            # NHÁNH A (đầy đủ): + Critic -> Board sửa lại nếu bị yêu cầu
            critic = run_critic(draft, reports, llm)
            final = (run_board(reports, wisc, llm,
                               critic_feedback="\n".join(
                                   f"- [{i.severity}/{i.issue_type}] {i.message} "
                                   f"-> {i.required_board_action}" for i in critic.issues))
                     if critic.verdict == "revise" else draft)

            base = rule_based_baseline(reports)
            rows.append({
                "subject": int(row.subject), "label": int(row.label), "bucket": k,
                "weighted_risk": base["weighted_risk"],
                "risk_identical": int(draft.weighted_risk == final.weighted_risk),
                "critic_verdict": critic.verdict,
                "n_critic_issues_raised": len(critic.issues),
                "revised": int(critic.verdict == "revise"),
                **{f"draft_{a}": v for a, v in audit(draft, reports).items()},
                **{f"final_{a}": v for a, v in audit(final, reports).items()},
            })
            print(f"    trẻ {int(row.subject):>2d} | {critic.verdict:>6s} | "
                  f"nháp {rows[-1]['draft_n_issues']} vấn đề -> cuối "
                  f"{rows[-1]['final_n_issues']} | {time.time()-t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ablation Critic Agent")
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--buckets", type=int, default=5)
    ap.add_argument("--numeric-seeds", type=int, nargs="*", default=[40, 41, 42])
    ap.add_argument("--quality-seed", type=int, default=40)
    ap.add_argument("--skip-numeric", action="store_true")
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--out", default="outputs/exp_critic")
    args = ap.parse_args()

    df, y, groups = load_features(args.features)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"n": int(len(y)), "buckets": args.buckets}

    if not args.skip_numeric:
        print(f"TRỤC SỐ — workflow tầng luật, seed {args.numeric_seeds}")
        num = numeric_axis(df, y, groups, args.numeric_seeds, args.buckets, out_dir)
        num.to_csv(out_dir / "numeric.csv", index=False)
        per = []
        for seed, g in num.groupby("seed"):
            for arm in ("full", "nocritic"):
                r = g[f"risk_{arm}"].to_numpy()
                lab = (r >= np.median(r)).astype(int)  # chỉ để nhìn, ngưỡng thật nằm trong eval chính
                per.append({"seed": seed, "arm": arm,
                            "auc": roc_auc_score(g.label, r),
                            "mean_risk": r.mean()})
        per = pd.DataFrame(per)
        d = num.risk_full - num.risk_nocritic
        summary["numeric"] = {
            "n_cases": int(len(num)),
            "max_abs_risk_diff": float(d.abs().max()),
            "n_cases_differing": int((d != 0).sum()),
            "max_abs_conf_diff": float((num.conf_full - num.conf_nocritic).abs().max()),
            "auc_full": float(per[per.arm == "full"].auc.mean()),
            "auc_nocritic": float(per[per.arm == "nocritic"].auc.mean()),
            "critic_revise_rate": float((num.critic_verdict == "revise").mean()),
        }
        s = summary["numeric"]
        print(f"\n  {s['n_cases']} ca | số ca có điểm khác nhau: {s['n_cases_differing']} "
              f"| chênh lệch tuyệt đối lớn nhất: {s['max_abs_risk_diff']:.2e}")
        print(f"  AUC có Critic {s['auc_full']:.4f} · không Critic {s['auc_nocritic']:.4f}\n")

    if not args.skip_quality:
        llm = LLMClient()
        print(f"TRỤC CHẤT LƯỢNG — tầng LLM ({llm.model}), seed {args.quality_seed}")
        qual = quality_axis(df, y, groups, args.quality_seed, args.buckets, llm, out_dir)
        qual.to_csv(out_dir / "quality.csv", index=False)
        cols = ["n_issues", "n_blocking", "n_major", "n_minor", "diagnostic_language",
                "has_conflict_section", "n_interventions", "mentions_sample_limit", "text_len"]
        q = {c: {"nocritic": float(qual[f"draft_{c}"].mean()),
                 "full": float(qual[f"final_{c}"].mean())} for c in cols}
        summary["quality"] = {
            "seed": args.quality_seed, "n_cases": int(len(qual)),
            "revise_rate": float(qual.revised.mean()),
            "mean_issues_raised": float(qual.n_critic_issues_raised.mean()),
            "risk_identical_rate": float(qual.risk_identical.mean()),
            "llm_calls": llm.n_called, "llm_cached": llm.n_cached, "llm_failed": llm.n_failed,
            "metrics": q,
        }
        print(f"\n{'Chỉ số (trung bình/ca)':<34}{'MAS-không-Critic':>18}{'MAS đầy đủ':>14}{'Δ':>10}")
        print("-" * 76)
        for c in cols:
            print(f"{c:<34}{q[c]['nocritic']:>18.3f}{q[c]['full']:>14.3f}"
                  f"{q[c]['full']-q[c]['nocritic']:>+10.3f}")
        print(f"\nCritic yêu cầu sửa {qual.revised.sum()}/{len(qual)} ca "
              f"({qual.revised.mean():.0%}), nêu {qual.n_critic_issues_raised.mean():.1f} vấn đề/ca")
        print(f"Điểm nguy cơ trùng khít nháp/cuối: {qual.risk_identical.mean():.0%} số ca")
        print(f"Lời gọi LLM: {llm.n_called} mới + {llm.n_cached} từ cache, {llm.n_failed} lỗi")

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nĐã ghi: {out_dir}")


if __name__ == "__main__":
    main()
