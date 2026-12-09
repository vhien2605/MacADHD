"""Select validated GPT-OSS clinical reports from the same 1b Board trace.

The initial reporter prompt/config is identical. #03/#30 passed on the first
attempt in oneb_base; #18 passed after one repair in oneb_fix18. Repair-round
settings only affect subsequent prompts, not the initial prompt or evidence.
"""

import json
from pathlib import Path

RUN = Path("outputs/oneb_unified_20261206/gptoss")
SOURCES = {"03": "oneb_base", "18": "oneb_fix18", "30": "oneb_base"}


def main():
    cases = json.loads((RUN / "cases.json").read_text())
    reports = {}
    for sid, name in SOURCES.items():
        source = RUN / f"clinical_reports_{name}.json"
        report = json.loads(source.read_text())[sid]
        assert sid in cases and cases[sid]["board_final_source"] == "llm"
        assert report["source"] == "llm" and not report["check_errors"], (sid, report["check_errors"])
        if name == "oneb_base":
            assert report["repair_rounds"] == 0, sid
        reports[sid] = report
    (RUN / "clinical_reports_oneb.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=1))
    (RUN / "clinical_reports_oneb_provenance.json").write_text(
        json.dumps({"trace": str(RUN / "cases.json"), "reporter": "GPT-OSS 120B",
                    "full_coverage": False, "max_tokens": 3000,
                    "source_per_subject": SOURCES,
                    "note": "Same initial reporter prompt; #18 alone needed a repair round."},
                   ensure_ascii=False, indent=2))
    print("Validated", sorted(reports), "from", SOURCES)


if __name__ == "__main__":
    main()
