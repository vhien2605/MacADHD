"""
So các lượt MAS về độ trung thực của lời giải thích (không gọi LLM — chỉ đọc cases.json đã có).

Với mỗi lượt và mỗi mệnh đề nêu tên đặc trưng trong báo cáo cuối của Board:
  ✓ / ❌ / ⚠  theo scripts/slides_results.py · verdict_of (cùng quy tắc với slide 10)
  nguồn lỗi   top evidence · câu mô tả định vị · Board tự diễn giải
  từ mạnh     câu dùng "mạnh / rõ rệt / đáng kể ..." khi |z so với 22 Ctrl| < 1

Mỗi lượt được chấm bằng đúng công thức z của nó (--z meansd | rank) để so công bằng.

    .venv/bin/python scripts/exp_audit_compare.py \\
        --run "trước:<thư mục chứa nemotron*/cases.json>:rank" \\
        --run "sau:outputs/exp_mas_trace_macdys:rank"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import agents.specialist as S                 # noqa: E402
import scripts.slides_results as SR          # noqa: E402
import scripts.viz_agent_vs_data as V        # noqa: E402
from scripts._bench import load_features     # noqa: E402

TAGS = ["nemotron", "nemotron_s41", "nemotron_s42"]
FOREIGN = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\u0400-\u04ff\u0e00-\u0e7f\uac00-\ud7af]")
# bản tiếng Anh: câu còn chữ Việt có dấu cũng là lẫn ngôn ngữ (chỉ tính khi báo cáo đáng lẽ bằng tiếng Anh)
VIET = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯ\u1ea0-\u1ef9]")
# chỉ tính khi gọi NHÓM SO SÁNH là nhóm lâm sàng / bệnh — không tính "clinical assessment", "clinician"
WRONG_REF = re.compile(r"clinical group|clinical population|clinical sample|(?:than|vs\.?|versus|relative to) (?:the )?clinical|"
                       r"clínic|患病|nhóm bệnh|nhóm lâm sàng|patient group|(?:than|vs\.?|versus) (?:the )?ADHD group", re.I)
# Từ CƯỜNG ĐIỆU, không phải so sánh chiều: "mạnh hơn / yếu hơn nhóm chứng" là nói chiều (chính câu mô tả
# của Specialist dùng), nên không tính; câu phủ định ("không rõ rệt", "không đáng kể") cũng không tính.
STRONG = re.compile(r"rõ rệt|rõ ràng|mạnh mẽ|đáng kể|nổi bật|rất cao|rất thấp|nghiêm trọng|vượt trội|cực kỳ|"
                    r"tăng mạnh|giảm mạnh|biến động mạnh|dao động mạnh|marked|significant|substantial|strongly|severe|"
                    r"dramatic|greatly|considerabl|pronounced|extreme|very high|very low", re.I)
NEG_STRONG = re.compile(r"(?:không|chưa|not|no|without)\s+(?:\S+\s+){0,3}(?:rõ rệt|rõ ràng|đáng kể|mạnh|significant|marked|"
                        r"substantial|strong)", re.I)


def audit_run(root: Path, how: str, stats, rows):
    S.Z_NORM = how
    kinds, src, strong, n_strong = Counter(), Counter(), 0, 0
    n_sent = n_foreign = n_wrongref = 0
    accs = []
    for tag in TAGS:
        path = root / tag / "cases.json"
        if not path.exists():
            continue
        cases = {int(v["subject_id"]): v for v in json.loads(path.read_text()).values()}
        accs.append(np.mean([(c["board_final"]["final_risk_level"] == "high_risk") == (c["label"] == 1)
                             for c in cases.values()]))
        for sid, c in cases.items():
            b = c["board_final"]
            sents = [x for p in [b["integrated_rationale"], b["uncertainty_note"], b["recommendation"],
                                 *b["converging_evidence"], *b["conflicting_evidence"],
                                 *[i["reason"] for i in b["intervention_suggestions"]]]
                     for x in re.split(r"(?<=[.;])\s+", p or "") if x.strip()]
            n_sent += len(sents)
            n_foreign += sum(bool(FOREIGN.search(x)) for x in sents)
            n_wrongref += sum(bool(WRONG_REF.search(x)) for x in sents)
            zg_map = {f["metric"]: f for r in c["specialist_reports"] for f in r["localized_findings"]}
            top = {e["feature"]: e for r in c["specialist_reports"] for e in r["top_evidence"]}
            ctr = SR.train_ctrl_norms(c)
            for x in V.audit_case(c, stats, rows[sid]):
                if x["meta"] or x["feature"] not in stats:
                    continue
                f = x["feature"]
                v = rows[sid][f]
                zg = (zg_map[f]["contrast"] if f in zg_map else
                      top[f]["contrast"] if f in top and top[f].get("contrast") is not None else S.z_of(v, ctr[f]))
                za = S.z_of(v, stats[f]["ctrl"])
                k, _ = SR.verdict_of(x["status"], zg, za)
                kinds[k] += 1
                if STRONG.search(x["text"]) and not NEG_STRONG.search(x["text"]):
                    n_strong += 1
                    strong += int(np.isfinite(za) and abs(za) < 1)
                if k != "ok":
                    if f in zg_map:
                        note = zg_map[f]["note"]
                        copied = note[:14] in x["text"] or any(w in x["text"] for w in note.split()[:3])
                        src["câu mô tả định vị (chép)" if copied else "định vị · Board tự diễn giải"] += 1
                    elif f in top:
                        src["top evidence"] += 1
                    else:
                        src["khác"] += 1
    S.Z_NORM = "rank"
    n = sum(kinds.values())
    return dict(n=n, ok=kinds["ok"] / n, bad=kinds["bad"] / n, warn=kinds["warn"] / n, src=dict(src),
                strong=n_strong, strong_weak=strong / max(n_strong, 1), acc=accs,
                foreign=n_foreign / max(n_sent, 1), wrongref=n_wrongref, n_sent=n_sent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="tên:thư_mục:cách_tính_z")
    ap.add_argument("--json", default=None, help="ghi kết quả ra file (slide đọc để dựng bảng các bước sửa)")
    ap.add_argument("--tags", nargs="+", default=None, help="mặc định: 3 seed Nemotron")
    args = ap.parse_args()
    df = load_features()[0]
    stats = V.feature_stats(df)
    rows = {int(r.subject): r for _, r in df.iterrows()}
    global TAGS
    if args.tags:
        TAGS = args.tags
    out = {}
    for spec in args.run:
        name, root, how = spec.rsplit(":", 2)
        out[name] = audit_run(Path(root), how, stats, rows)
    print(f"{'':14s}{'mệnh đề':>8s}{'✓':>6s}{'❌':>6s}{'⚠':>6s}{'từ mạnh':>9s}{'…|z|<1':>8s}{'ngoại ngữ':>11s}{'sai nhóm':>9s}   accuracy từng seed")
    for name, r in out.items():
        print(f"{name:14s}{r['n']:>8d}{r['ok']:>6.0%}{r['bad']:>6.0%}{r['warn']:>6.0%}{r['strong']:>9d}"
              f"{r['strong_weak']:>8.0%}{r['foreign']:>11.1%}{r['wrongref']:>9d}   "
              f"{' / '.join(f'{a:.3f}' for a in r['acc'])} (TB {np.mean(r['acc']):.3f})")
    for name, r in out.items():
        tot = sum(r["src"].values())
        print(f"  nguồn lỗi {name} ({tot}): " + " · ".join(f"{k} {v} ({v / tot:.0%})" for k, v in
                                                          sorted(r["src"].items(), key=lambda x: -x[1])))


    if args.json:
        Path(args.json).write_text(json.dumps({"tags": TAGS, "stages": [
            {"name": k, **{kk: (float(vv) if isinstance(vv, (float, np.floating)) else vv) for kk, vv in r.items()
                          if kk != "acc"}, "acc": [float(a) for a in r["acc"]]} for k, r in out.items()]},
            ensure_ascii=False, indent=1))
        print("ghi:", args.json)


if __name__ == "__main__":
    main()
