"""
Chạy workflow MAS-ADHD THẬT (LangGraph `build_graph`, cấu hình mặc định) và ghi
vết để trả lời hai câu hỏi:

  1. Critic có thật sự chạy trong MAS, hay chỉ tuỳ trường hợp?
     - node nào đã chạy (lấy từ `graph.stream`, không suy ra)
     - Critic dùng LLM thật hay rơi về luật (đọc `overall_comment` của fallback)
     - Critic ra `revise` bao nhiêu ca -> vòng Board-final có chạy không
     - issue đến từ luật hay từ LLM
  2. Agent có bịa thông tin không? -> lưu NGUYÊN VĂN báo cáo của Board/Critic
     cùng bằng chứng specialist để `viz_agent_vs_data.py` đối chiếu với dữ liệu gốc.

Nhãn và điểm do luật gộp chốt; Board/Critic (LLM) viết và kiểm lời giải thích. Chế độ Board-LLM chốt
nhãn kiểu MacDys (MASADHD_BOARD_MODE=macdys) đã gỡ ngày 27/10/2026 — kết quả cũ ở outputs/exp_mas_trace_macdys.

Trong lúc chạy mỗi ca ghi một file vào `cases/` (chống mất dữ liệu nếu dừng giữa
chừng); chạy xong gộp thành một `cases.json` và xoá thư mục `cases/`.

Chia fold giống mọi thí nghiệm khác: StratifiedGroupKFold 5 bucket theo `Subject`.

    # gpt-oss-120b qua Groq, 2 khoá xoay vòng khi 429
    .venv/bin/python scripts/exp_mas_trace.py --tag gptoss --out outputs/exp_mas_trace
    # Nemotron qua NVIDIA
    LLM_ENV_FILE=.env.bak LLM_BASE_URL=https://integrate.api.nvidia.com/v1 \\
    LLM_MODEL=nvidia/nemotron-3-super-120b-a12b LLM_SYSTEM_PREFIX="/no_think " \\
    .venv/bin/python scripts/exp_mas_trace.py --tag nemotron --out outputs/exp_mas_trace
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.board import fit_threshold, rule_based_baseline, set_decision_threshold  # noqa: E402
from agents.critic import rule_based_checks                           # noqa: E402
from agents.llm import LLMClient                                                   # noqa: E402
from agents.schemas import BoardReport, SpecialistReport                           # noqa: E402
from agents.specialist import AGENTS, Z_NORM, fit_agent                            # noqa: E402
from agents.workflow import build_graph                                            # noqa: E402
from scripts._bench import load_features                                           # noqa: E402
from scripts.run_assessment import wisc_context                                    # noqa: E402

BOARD_FALLBACK_MARK = "Không gọi được LLM"
CRITIC_FALLBACK_MARKS = ("Review thuần luật", "LLM không phản hồi")


def board_source(b: dict) -> str:
    return "rules" if BOARD_FALLBACK_MARK in b["uncertainty_note"] else "llm"


def critic_source(c: dict) -> str:
    return "rules" if any(m in c["overall_comment"] for m in CRITIC_FALLBACK_MARKS) else "llm"


def holdout_split(n, y, test_size, seed):
    """Holdout validation: một lần chia train/test phân tầng theo nhãn (dùng chung với results_table.py)."""
    return train_test_split(list(range(n)), test_size=test_size, stratify=y, random_state=seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features_v2_nowisc.csv")
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--buckets", type=int, default=5)
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--holdout", type=float, default=None,
                    help="holdout validation: MỘT lần chia train/test, tỉ lệ test này (vd 0.3), phân tầng "
                         "theo nhãn — mỗi Subject đúng 1 hàng nên không trẻ nào nằm cả hai bên")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tag", required=True, help="tên model, dùng làm thư mục con")
    ap.add_argument("--out", default="outputs/exp_mas_trace")
    ap.add_argument("--max-fallback", type=int, default=None,
                    help="dừng hẳn (không gộp kết quả) khi số ca có tầng rơi về luật vượt ngưỡng — "
                         "tránh sinh hàng loạt ca thuần luật khi endpoint cạn hạn mức")
    ap.add_argument("--wisc", default=None,
                    help="CSV WISC (data/processed/wisc.csv, scripts/extract_wisc.py) — gộp vào để Board "
                         "nhận WISC thật làm ngữ cảnh; features.csv không có cột WISC nên mặc định Board "
                         "chỉ thấy 'No WISC data'")
    args = ap.parse_args()

    df, y, groups = load_features(args.features)
    if args.wisc:
        from scripts.run_assessment import WISC_KEYS
        keys = [k for k, _ in WISC_KEYS]
        w = pd.read_csv(args.wisc)[["subject", "group"] + keys]
        df = df.merge(w, on=["subject", "group"], how="left")
        assert len(df) == len(y), "gộp WISC làm đổi số hàng"
        print(f"WISC: {df[keys].notna().all(axis=1).sum()}/{len(df)} trẻ có đủ {len(keys)} chỉ số", flush=True)
    llm = LLMClient()
    assert llm.available, "không có khoá LLM"
    graph = build_graph()
    out_dir = Path(args.out) / args.tag
    (out_dir / "cases").mkdir(parents=True, exist_ok=True)
    print(f"model {llm.model} ({len(llm.clients)} khoá) | seed {args.seed}\n", flush=True)

    rows = []
    if args.holdout:
        assert len(set(groups)) == len(df), "holdout giả định mỗi Subject đúng 1 hàng"
        splits = [holdout_split(len(df), y, args.holdout, args.seed)]
    else:
        splits = StratifiedGroupKFold(args.buckets, shuffle=True, random_state=args.seed).split(
            df.index.to_numpy(), y, groups)
    for k, (tr, te) in enumerate(splits, start=1):
        todo = [p for p in te if not args.subjects or int(df.loc[p].subject) in args.subjects]
        if not todo:
            continue
        df_tr, y_tr = df.iloc[tr], y[tr]
        inner = [i for i, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
        agents = {n: fit_agent(df_tr, y_tr, n, inner) for n in AGENTS}
        norms = df_tr[df_tr.group == "Ctrl"]
        set_decision_threshold(fit_threshold(df_tr, y_tr, agents, norms))

        def score_one(pos):
            row = df.loc[pos]
            t0 = time.time()
            trace, state = [], {}
            for update in graph.stream({
                "subject_id": str(int(row.subject)), "group_truth": row.group,
                "row": row, "norms": norms, "agents": agents,
                "wisc_context": wisc_context(row), "llm": llm, "allow_revision": True,
            }, stream_mode="updates"):
                for node, delta in update.items():
                    trace.append(node)
                    state.update(delta or {})
            rep = state["final_report"]
            draft, critic, final = rep["board_draft"], rep["critic_report"], rep["board_final"]
            base = rule_based_baseline([SpecialistReport(**s) for s in rep["specialist_reports"]])
            # issue nào luật đã tự phát hiện (Critic gộp luật + LLM vào một danh sách)
            hints = rule_based_checks(BoardReport(**draft),
                                      [SpecialistReport(**s) for s in rep["specialist_reports"]],
                                      state.get("decision_signal"))
            hint_keys = {(h.issue_type, h.message[:50]) for h in hints}
            for iss in critic["issues"]:
                iss["source"] = "rules" if (iss["issue_type"], iss["message"][:50]) in hint_keys else "llm"
            rep.update({
                "trace": trace, "seed": args.seed, "bucket": k, "label": int(row.label),
                "model": llm.model, "seconds": round(time.time() - t0, 1),
                "rule_risk_level": base["final_risk_level"],
                "board_draft_source": board_source(draft),
                "critic_source": critic_source(critic),
                "board_final_source": board_source(final),
                "revision_ran": "board_final" in trace,
                "claim_rounds": state.get("claim_rounds", 0), "claim_left": state.get("claim_left"),
                "text_changed": draft["integrated_rationale"] != final["integrated_rationale"],
                "board_decided": state["board_decided"].model_dump() if state.get("board_decided") else None,
                "completion_rounds": state.get("completion_rounds", 0),
                "completion_missing": state.get("completion_missing"),
                "board_raw_draft": state["board_raw_draft"].model_dump() if state.get("board_raw_draft") else None,
                "flip_guard": state.get("flip_guard"),
                "board_precomplete": state["board_precomplete"].model_dump() if state.get("board_precomplete") else None,
                "draft_completion_rounds": state.get("draft_completion_rounds"),
                "decision_signal": ({"neighbours": state["decision_signal"]["neighbours"]}
                                    if state.get("decision_signal") else None),
            })
            sid = int(row.subject)
            (out_dir / "cases" / f"subject_{sid:02d}.json").write_text(
                json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf8")
            n_rule = sum(i["source"] == "rules" for i in critic["issues"])
            return {
                "subject": sid, "bucket": k, "label": int(row.label),
                "pred": int(final["final_risk_level"] == "high_risk"),
                "lab_rule": int(base["final_risk_level"] == "high_risk"),
                "lab_draft": int(draft["final_risk_level"] == "high_risk"),
                "weighted_risk": final["weighted_risk"],
                "board_draft_source": rep["board_draft_source"],
                "critic_source": rep["critic_source"],
                "board_final_source": rep["board_final_source"] if rep["revision_ran"] else "",
                "critic_verdict": critic["verdict"], "revision_ran": int(rep["revision_ran"]),
                "text_changed": int(rep["text_changed"]),
                "n_issues": len(critic["issues"]), "n_issues_rules": n_rule,
                "n_issues_llm": len(critic["issues"]) - n_rule,
                "n_blocking_major_rules": sum(h.severity in ("blocking", "major") for h in hints),
                "trace": ">".join(trace), "seconds": rep["seconds"],
            }

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(score_one, todo):
                rows.append(r)
                n_fb = sum("rules" in (x["board_draft_source"], x["critic_source"], x["board_final_source"] or "llm")
                           for x in rows)
                if args.max_fallback is not None and n_fb > args.max_fallback:
                    print(f"\n[dừng] {n_fb} ca rơi về luật > {args.max_fallback} — endpoint có vẻ cạn hạn mức; "
                          f"không gộp kết quả", flush=True)
                    os._exit(3)
                print(f"  [{r['subject']:2d}] thật={r['label']} luật={r['lab_rule']} "
                      f"draft={r['lab_draft']} cuối={r['pred']} | "
                      f"draft={r['board_draft_source']:5s} critic={r['critic_source']:5s}"
                      f"/{r['critic_verdict']:6s} issues={r['n_issues_rules']}luật+"
                      f"{r['n_issues_llm']}llm | revision={'CÓ' if r['revision_ran'] else 'không'}"
                      f" | {r['seconds']:.0f}s", flush=True)

    d = pd.DataFrame(rows).sort_values("subject")
    d.to_csv(out_dir / "summary.csv", index=False)
    fl = d[d.lab_draft != d.pred]
    summary = {
        "model": llm.model, "seed": args.seed, "holdout": args.holdout, "n": int(len(d)),
        "z_norm": Z_NORM,
        "accuracy": float((d.label == d.pred).mean()),
        "accuracy_rule": float((d.label == d.lab_rule).mean()),
        "accuracy_draft": float((d.label == d.lab_draft).mean()),
        "llm_flipped_rule": int((d.lab_rule != d.lab_draft).sum()),
        "critic_changed_label": int(len(fl)),
        "critic_changed_to_correct": int((fl.pred == fl.label).sum()),
        "critic_node_ran": int(d.trace.str.contains("critic").sum()),
        "critic_llm": int((d.critic_source == "llm").sum()),
        "critic_rules_fallback": int((d.critic_source == "rules").sum()),
        "board_draft_llm": int((d.board_draft_source == "llm").sum()),
        "verdict_revise": int((d.critic_verdict == "revise").sum()),
        "revision_ran": int(d.revision_ran.sum()),
        "revise_forced_by_rules": int(((d.critic_verdict == "revise")
                                       & (d.n_blocking_major_rules > 0)).sum()),
        "text_changed": int(d.text_changed.sum()),
        "issues_rules": int(d.n_issues_rules.sum()), "issues_llm": int(d.n_issues_llm.sum()),
        "llm_calls": {"new": llm.n_called, "cached": llm.n_cached, "failed": llm.n_failed,
                      "key_switch": llm.n_key_switch},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    # gộp file từng ca -> một file, cho thư mục gọn
    merged = {p.stem.split("_")[1]: json.loads(p.read_text()) for p in sorted((out_dir / "cases").glob("*.json"))}
    (out_dir / "cases.json").write_text(json.dumps(merged, ensure_ascii=False), encoding="utf8")
    shutil.rmtree(out_dir / "cases")
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
