"""
Đánh giá một kiến trúc trên 3 mặt (dùng cho so sánh fullev2 / fullev3 / arch4):

  1. QUYẾT ĐỊNH   accuracy, F1, số lần Board (nháp gốc) lật nhãn luật, cổng lật nhãn giữ / trả (đúng hay sai),
                  so với bản nháp gốc (McNemar exact)
  2. CRITIC SỬA GIẢI THÍCH   trước Critic (bản nháp sau cổng) -> sau Critic (trước bước bổ sung):
                  lỗi câu chữ sai dữ liệu (claim_check), ngôn ngữ chẩn đoán, lập luận "đếm", claim suy luận ngược
  3. GIẢI THÍCH CHUNG (bản cuối)   suy luận khớp dữ liệu, bằng chứng mạnh được nêu trong phần giải thích,
                  dùng đặc trưng ngược chiều, nhất quán giữa nhãn và lập luận

    .venv/bin/python scripts/eval_arch.py --tags nemotron_fullev2 nemotron_arch4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MASADHD_ADHD_DIRECTION", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import pandas as pd                                                      # noqa: E402
from sklearn.metrics import f1_score                                     # noqa: E402

import scripts.exp_reasoning_direction as E                              # noqa: E402
from agents.board import strong_evidence                                 # noqa: E402
from agents.claim_check import board_sentences, check_board_text         # noqa: E402
from agents.critic import DIAGNOSTIC_WORDS                               # noqa: E402
from agents.decision_check import COUNTING                               # noqa: E402
from agents.reasoning import clause_of, stated_dir                       # noqa: E402
from agents.schemas import BoardReport, SpecialistReport                 # noqa: E402
from scripts._bench import load_features                                 # noqa: E402
from scripts.evidence_selection import case_usage, summarize             # noqa: E402
from scripts.viz_agent_vs_data import feature_stats                      # noqa: E402

ROOT = Path("outputs/exp_mas_trace_macdys")
TMP = ROOT / "_runs" / "_eval_tmp"
HIGH = "high_risk"


def ok(b, c):
    return (b["final_risk_level"] == HIGH) == (c["label"] == 1)


def mcnemar(gain, loss):
    n = gain + loss
    if n == 0:
        return 1.0
    k = min(gain, loss)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def text_of(b):
    return " ".join([b["integrated_rationale"], *b["converging_evidence"], *b["conflicting_evidence"]])


def expl_errors(b, reps):
    br = BoardReport(**b)
    t = " ".join([br.integrated_rationale, br.recommendation, br.uncertainty_note, *br.converging_evidence]).lower()
    return (len(check_board_text(board_sentences(br), reps)), int(any(w in t for w in DIAGNOSTIC_WORDS)),
            int(bool(COUNTING.search(text_of(b)))))


def label_consistent(b):
    """Lập luận có nghiêng cùng phía nhãn không: đa số mệnh đề NÓI RÕ chiều nguy cơ trong phần giải thích."""
    dirs = [stated_dir(clause_of(s, s.split()[0])) for s in re.split(r"(?<=[.;])\s+", b["integrated_rationale"]) if s]
    dirs = [d for d in dirs if d]
    if not dirs:
        return None
    lean = 1 if sum(dirs) > 0 else -1 if sum(dirs) < 0 else 0
    return lean == (1 if b["final_risk_level"] == HIGH else -1) or lean == 0


def reasoning(cases, which, df, y, g, stats, holdout=None):
    TMP.mkdir(parents=True, exist_ok=True)
    d = TMP / "x"
    d.mkdir(exist_ok=True)
    (d / "cases.json").write_text(json.dumps(cases))
    (d / "summary.json").write_text(json.dumps({"accuracy": 0, "accuracy_draft": 0, "accuracy_rule": 0}))
    E.ROOT = TMP
    r = E.score_tag("x", df, y, g, stats, which, holdout)
    v = r.verdict.value_counts()
    m, mm = int(v.get("match", 0)), int(v.get("mismatch", 0))
    return m, mm


def evaluate(tag, df, y, g, stats):
    cs = json.loads((ROOT / tag / "cases.json").read_text())
    n = len(cs)
    ho = json.loads((ROOT / tag / "summary.json").read_text()).get("holdout")
    for c in cs.values():   # các trường chuẩn hoá giữa các kiến trúc
        c["raw"] = c.get("board_raw_draft") or c["board_draft"]          # nháp gốc của Board
        c["pre"] = c["board_draft"]                                       # trước Critic (sau cổng nếu có)
        c["post"] = c.get("board_decided") or c["board_final"]            # sau Critic, trước bước bổ sung
    vals = list(cs.values())
    y_true = [c["label"] for c in vals]
    pred = [int(c["board_final"]["final_risk_level"] == HIGH) for c in vals]
    out = {"tag": tag, "n": n,
           "acc": sum(ok(c["board_final"], c) for c in vals) / n,
           "acc_raw_draft": sum(ok(c["raw"], c) for c in vals) / n,
           "acc_rule": sum((c["rule_risk_level"] == HIGH) == (c["label"] == 1) for c in vals) / n,
           "f1": f1_score(y_true, pred)}
    flips = [c for c in vals if c["raw"]["final_risk_level"] != c["rule_risk_level"]]
    out["flips"] = len(flips)
    out["flips_correct"] = sum(ok(c["raw"], c) for c in flips)
    gk = [c for c in vals if (c.get("flip_guard") or {}).get("flip")]
    out["guard_keep"] = sum(c["flip_guard"]["keep"] for c in gk)
    out["guard_revert"] = sum(not c["flip_guard"]["keep"] for c in gk)
    out["guard_revert_good"] = sum((not c["flip_guard"]["keep"]) and ok(c["pre"], c) for c in gk)
    gain = sum(ok(c["board_final"], c) and not ok(c["raw"], c) for c in vals)
    loss = sum(ok(c["raw"], c) and not ok(c["board_final"], c) for c in vals)
    out.update(final_vs_raw_gain=gain, final_vs_raw_loss=loss, mcnemar_p=round(mcnemar(gain, loss), 3))
    # 2. Critic sửa giải thích
    pre = [expl_errors(c["pre"], [SpecialistReport(**r) for r in c["specialist_reports"]]) for c in vals]
    post = [expl_errors(c["post"], [SpecialistReport(**r) for r in c["specialist_reports"]]) for c in vals]
    for i, k in enumerate(("wording_err", "diag_cases", "counting_cases")):
        out[f"{k}_pre"], out[f"{k}_post"] = sum(p[i] for p in pre), sum(p[i] for p in post)
    m0, mm0 = reasoning(cs, "pre", df, y, g, stats, ho)
    m1, mm1 = reasoning(cs, "post", df, y, g, stats, ho)
    out.update(reason_mismatch_pre=mm0, reason_mismatch_post=mm1,
               reason_rate_pre=m0 / (m0 + mm0), reason_rate_post=m1 / (m1 + mm1))
    # 3. giải thích chung (bản cuối)
    m2, mm2 = reasoning(cs, "board_final", df, y, g, stats, ho)
    out.update(reason_rate_final=m2 / (m2 + mm2), reason_mismatch_final=mm2)
    tot = hit = 0
    for c in vals:
        ev = strong_evidence([SpecialistReport(**r) for r in c["specialist_reports"]])
        tot += len(ev)
        hit += sum(bool(re.search(re.escape(f) + r"(?![a-z0-9_])", c["board_final"]["integrated_rationale"]))
                   for f, *_ in ev)
    out["strong_in_rationale"] = hit / tot if tot else float("nan")
    sel = summarize(pd.DataFrame([r for c in vals for r in case_usage(c, c)]))
    out.update(used_wrong=sel["used_wrong"], used=sel["used"], omit_strong=sel["omit_strong"])
    fin_err = [expl_errors(c["board_final"], [SpecialistReport(**r) for r in c["specialist_reports"]]) for c in vals]
    out["wording_err_final"] = sum(p[0] for p in fin_err)
    out["diag_cases_final"] = sum(p[1] for p in fin_err)
    lc = [label_consistent(c["board_final"]) for c in vals]
    lc = [x for x in lc if x is not None]
    out["label_consistent"] = sum(lc) / len(lc) if lc else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "_runs" / "eval_arch.json"))
    args = ap.parse_args()
    df, y, g = load_features()
    stats = feature_stats(pd.read_csv("data/processed/features.csv").query("label == label"))
    res = [evaluate(t, df, y, g, stats) for t in args.tags]
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(res).set_index("tag").T.to_string())


if __name__ == "__main__":
    main()
