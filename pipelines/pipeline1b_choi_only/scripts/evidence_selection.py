"""
Agent CHỌN và BỎ đặc trưng nào trong số ứng viên Specialist đưa lên — và lựa chọn đó có hợp với dữ liệu không.

Ứng viên = mọi đặc trưng trong báo cáo Specialist của 3 kênh (top SHAP + localized, bỏ trùng; ~16 / trẻ).
Với mỗi ứng viên:
  dữ liệu     z của trẻ so với Ctrl fold train, chiều ADHD (AUC ADHD vs Ctrl fold train) -> points_to,
              SHAP của RF (fit lại đúng RF của fold, scripts/slides_results.rf_view)
  agent       có nhắc không; nhắc ở mục nào; suy ra nguy cơ ↑/↓ (agents/reasoning.py, theo mệnh đề)
  đánh giá    dùng đúng / dùng ngược / dùng khi dữ liệu không đủ / bỏ bằng chứng mạnh / bỏ bằng chứng yếu
"Mạnh" = chiều ADHD đáng tin (points_to higher/lower) và |z| >= 1.

    .venv/bin/python scripts/evidence_selection.py --tags nemotron nemotron_adhddir_v2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.reasoning import clause_of, risk_dir   # noqa: E402

ROOT = Path("outputs/exp_mas_trace_macdys")
TRUTH_TAG = "nemotron_adhddir_v2"   # báo cáo Specialist có points_to (Specialist tất định: giống hệt mọi lượt)
STRONG_Z = 1.0
PARTS = (("converging", "converging_evidence"), ("conflicting", "conflicting_evidence"),
         ("rationale", "integrated_rationale"), ("uncertainty", "uncertainty_note"),
         ("recommendation", "recommendation"))
PART_VI = {"converging": "hội tụ", "conflicting": "ngược", "rationale": "giải thích", "uncertainty": "bất định",
           "recommendation": "khuyến nghị", "intervention": "can thiệp"}


def candidates(truth_case: dict) -> list:
    """Ứng viên theo thứ tự kênh; mỗi đặc trưng một dòng (top SHAP ưu tiên nếu trùng với localized)."""
    out, seen = [], {}
    for r in truth_case["specialist_reports"]:
        top = [e["feature"] for e in r["top_evidence"]]
        for src, x in [("top", e) for e in r["top_evidence"]] + [("loc", x) for x in r["localized_findings"]]:
            f = x.get("feature") or x.get("metric")
            if f in seen:
                seen[f]["src"] = "top+loc"
                continue
            seen[f] = {"channel": r["agent_name"], "feature": f, "src": src,
                       "shap_rank": top.index(f) + 1 if f in top else None,
                       "shap": x.get("shap_value"), "stab": x.get("shap_stability"),
                       "z": x.get("contrast"), "points_to": x.get("points_to"), "auc": x.get("adhd_auc")}
            out.append(seen[f])
    return out


def mentions(board: dict, f: str) -> list:
    """Mọi lần báo cáo nhắc `f`: (mục, mệnh đề, chiều agent suy ra, cả câu)."""
    level = board["final_risk_level"]
    found = []
    items = [(p, board[k]) for p, k in PARTS] + [("intervention", [x["reason"] + " " + x["suggested_action"]
                                                                  for x in board["intervention_suggestions"]])]
    for part, val in items:
        for sent in (val if isinstance(val, list) else [val]):
            if re.search(re.escape(f) + r"(?![a-z0-9_])", sent):
                cl = clause_of(sent, f)
                # câu (tách theo ". ") chứa f — để TRÍCH đủ ý trên slide; chiều vẫn đọc theo mệnh đề `cl`
                whole = next((x for x in re.split(r"(?<=\.)\s+", sent) if f in x), sent)
                found.append((part, cl, risk_dir(part if part in ("converging", "conflicting") else "", cl, level),
                              whole))
    return found


def judge(c: dict, board: dict) -> dict:
    level = board["final_risk_level"]
    final = 1 if level == "high_risk" else -1
    truth = {"higher_risk": 1, "lower_risk": -1}.get(c["points_to"])
    strong = truth is not None and c["z"] is not None and abs(c["z"]) >= STRONG_Z
    ms = mentions(board, c["feature"])
    dirs = [d for _, _, d, _ in ms if d is not None]
    if ms:
        if truth is None:
            verdict = "used_unclear"
        elif any(d != truth for d in dirs):
            verdict = "used_wrong"
        elif dirs:
            verdict = "used_ok"
        else:
            verdict = "used_nodir"
    else:
        verdict = "omit_strong" if strong else "omit_weak"
    return {**c, "truth": truth, "strong": strong, "supports": None if truth is None else truth == final,
            "mentions": ms, "verdict": verdict}


def case_usage(case: dict, truth_case: dict) -> list:
    return [judge(c, case["board_final"]) for c in candidates(truth_case)]


def summarize(rows: pd.DataFrame) -> dict:
    v = rows.verdict.value_counts()
    n_used = int(rows.verdict.str.startswith("used").sum())
    strong = rows[rows.strong]
    return {"candidates": len(rows), "used": n_used,
            "used_ok": int(v.get("used_ok", 0)), "used_wrong": int(v.get("used_wrong", 0)),
            "used_unclear": int(v.get("used_unclear", 0)), "used_nodir": int(v.get("used_nodir", 0)),
            "strong": len(strong), "strong_used": int(strong.verdict.str.startswith("used").sum()),
            "omit_strong": int(v.get("omit_strong", 0)),
            "omit_strong_against": int(((rows.verdict == "omit_strong") & (rows.supports == False)).sum()),  # noqa: E712
            "omit_strong_support": int(((rows.verdict == "omit_strong") & (rows.supports == True)).sum()),   # noqa: E712
            "omit_weak": int(v.get("omit_weak", 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["nemotron", TRUTH_TAG])
    ap.add_argument("--out", default=str(ROOT / "evidence_selection.json"))
    ap.add_argument("--truth", default=TRUTH_TAG, help="lượt lấy báo cáo Specialist chuẩn (cùng cấu hình agent)")
    args = ap.parse_args()
    truth = {int(c["subject_id"]): c for c in json.loads((ROOT / args.truth / "cases.json").read_text()).values()}
    res, flat = {}, []
    for tag in args.tags:
        cases = {int(c["subject_id"]): c for c in json.loads((ROOT / tag / "cases.json").read_text()).values()}
        rows = pd.DataFrame([dict(r, subject=s, tag=tag, mentions=len(r["mentions"]))
                             for s, c in cases.items() for r in case_usage(c, truth[s])])
        flat.append(rows)
        s = summarize(rows)
        s["per_child"] = {k: round(v / len(cases), 2) for k, v in s.items() if isinstance(v, int)}
        res[tag] = s
        print(f"{tag:22s} ứng viên={s['candidates']} dùng={s['used']} (đúng {s['used_ok']}, ngược {s['used_wrong']}, "
              f"không đủ dữ liệu {s['used_unclear']}, không rõ chiều {s['used_nodir']}) | mạnh={s['strong']} dùng "
              f"{s['strong_used']} bỏ {s['omit_strong']} (chống kết luận {s['omit_strong_against']}, ủng hộ "
              f"{s['omit_strong_support']}) | bỏ yếu {s['omit_weak']}")
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    pd.concat(flat).to_csv(Path(args.out).with_suffix(".csv"), index=False)
    print("ghi:", args.out)


if __name__ == "__main__":
    main()
