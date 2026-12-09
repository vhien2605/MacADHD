"""
Độ bao phủ của báo cáo cho bác sĩ: trong gói bằng chứng (Specialist đưa Board + mục bổ sung MASADHD_FULL_COVERAGE),
bao nhiêu mục được NÊU (dẫn mã [E#]) ở đâu đó trong báo cáo — chung và riêng kênh ánh nhìn. Kèm accuracy / F1 / AUC
tính từ cases.json của lượt (báo cáo cho bác sĩ chạy SAU khi nhãn và điểm nguy cơ đã chốt, không ghi vào cases.json).

So sánh cùng một bộ mục: lấy gói của bản có bổ sung làm mẫu số cho cả hai bản (bản cũ không có mục bổ sung trong
gói nên mọi mục bổ sung tính là "không nêu").

    .venv/bin/python scripts/eval_report_coverage.py --tag nemotron_fullev2_newagents_s42 --old nemotron --new nemotron_cov
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path("outputs/exp_mas_trace_macdys")
CITE = re.compile(r"\[(E\d+)\]")


def texts(r):
    return [r["summary"], *[o["text"] for o in r["observations"]], *r["against"],
            *[o["text"] for o in r.get("other_observations", [])], r["uncertainty"], r["recommendation"],
            *[" ".join([i["focus_area"], i["reason"], i["suggested_action"]]) for i in r["interventions"]]]


def cited_features(r):
    ids = {i for t in texts(r) for i in CITE.findall(t)}
    return {e["feature"] for e in r["evidence"] if e["id"] in ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--old", default="nemotron")
    ap.add_argument("--new", default="nemotron_cov")
    args = ap.parse_args()
    run = ROOT / args.tag
    cases = json.loads((run / "cases.json").read_text())
    y = [c["label"] for c in cases.values()]
    p = [int(c["board_final"]["final_risk_level"] == "high_risk") for c in cases.values()]
    s = [c["board_final"]["weighted_risk"] for c in cases.values()]
    print(f"quyết định (cases.json, không đổi): acc {sum(a == b for a, b in zip(y, p)) / len(y):.3f} · "
          f"F1 {f1_score(y, p):.3f} · AUC {roc_auc_score(y, s):.3f}")
    old = json.loads((run / f"clinical_reports_{args.old}.json").read_text())
    new = json.loads((run / f"clinical_reports_{args.new}.json").read_text())
    tot = {"old": [0, 0, 0, 0], "new": [0, 0, 0, 0]}
    for sid, r in new.items():
        pack = {e["feature"]: e for e in r["evidence"]}
        gaze = {f for f, e in pack.items() if "eye" in e["domain"].lower()}
        line = [f"trẻ {sid}: {len(pack)} mục ({len(gaze)} ánh nhìn, {sum(e.get('added', False) for e in pack.values())} bổ sung)"]
        for name, rep in (("old", old.get(sid)), ("new", r)):
            if rep is None:
                continue
            got = cited_features(rep) & set(pack)
            t = tot[name]
            t[0] += len(got); t[1] += len(pack); t[2] += len(got & gaze); t[3] += len(gaze)
            line.append(f"{'cũ' if name == 'old' else 'mới'} nêu {len(got)}/{len(pack)} (ánh nhìn {len(got & gaze)}/{len(gaze)}"
                        f", lỗi kiểm tra {len(rep['check_errors'])}, nguồn {rep['source']})")
        print(" · ".join(line))
    for name, t in tot.items():
        if t[1]:
            print(f"{'cũ ' if name == 'old' else 'mới'}: nêu {t[0]}/{t[1]} = {t[0] / t[1]:.0%} · ánh nhìn {t[2]}/{t[3]} = "
                  f"{t[2] / max(t[3], 1):.0%}")


if __name__ == "__main__":
    main()
