"""Compare report coverage for one whole model, never cherry-pick by child.

Run from macadhd/: .venv/bin/python -m scripts.audit_oneb_visual_reports
"""

import json
import os
import re
from pathlib import Path

from scripts import slide_case_gaze as gaze
from scripts import slide_case_pupil as pupil

ROOT = Path(os.getenv("ONEB_AUDIT_ROOT", "outputs/oneb_unified_20261206"))
CHILDREN = tuple(tuple(int(x) for x in p.split(":")) for p in os.getenv("ONEB_CHILDREN", "3:2,18:17,30:46").split(","))
GOOD = {"Khớp với bảng", "Khớp với đồ thị"}


def audit(tag, report_name):
    reports = json.loads((ROOT / tag / report_name).read_text())
    cases = json.loads((ROOT / tag / "cases.json").read_text())
    os.environ.update(MASADHD_VIS_TRACE_ROOT=str(ROOT), MASADHD_VIS_TAG=tag,
                      MASADHD_VIS_REPORT_NAME=report_name)
    result = {"model": tag, "report": report_name, "passed": 0, "green": 0, "red": 0,
              "missing": 0, "unlocalizable": 0, "children": {}}
    for sid, index in CHILDREN:
        key = f"{sid:02d}"
        report = reports[key]
        valid = (report["source"] == "llm" and not report["check_errors"]
                 and cases[key]["board_final_source"] == "llm")
        result["passed"] += int(valid)
        parts = {}
        for kind, module in (("gaze", gaze), ("pupil", pupil)):
            text = module.build(index, f"AUDIT_{kind}_{sid}")
            labels = re.findall(r'<b class="gz-v"[^>]*>(.*?)</b>', text)
            counts = {"green": sum(label in GOOD for label in labels),
                      "red": sum(label in ("Không thấy", "Báo cáo bỏ sót") for label in labels),
                      "missing": labels.count("Báo cáo chưa nói"),
                      "unlocalizable": labels.count("Không có trên trial này")}
            parts[kind] = counts
            for name, count in counts.items():
                result[name] += count
        result["children"][key] = {"valid": valid, **parts}
    return result


if __name__ == "__main__":
    for tag in ("gptoss", "nemotron35", "glm53flash"):
        for file in ("clinical_reports_oneb.json", "clinical_reports_oneb_base.json",
                     "clinical_reports_oneb_full.json"):
            if (ROOT / tag / file).exists():
                print(json.dumps(audit(tag, file), ensure_ascii=False))
                break
