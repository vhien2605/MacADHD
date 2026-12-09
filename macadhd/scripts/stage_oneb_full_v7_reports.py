"""Stage verified derived-v7 reports beside their new Choi-only Board trace."""

import json
import os
from pathlib import Path

ROOT = Path(os.getenv("ONEB_RUN", "outputs/oneb_full_v7_20261206"))
RUN = ROOT / "nemotron35"
V7 = ROOT / "v7_nemotron35"


def main():
    status = json.loads((V7 / "p4_status.json").read_text())
    reports = json.loads((V7 / "clinical_reports_S3_r1.json").read_text())
    packs = json.loads((ROOT / "packs_nemotron35.json").read_text())
    cases = json.loads((RUN / "cases.json").read_text())
    assert set(reports) == set(packs) == set(cases) == set(os.getenv("ONEB_SUBJECTS", "03,18,30").split(","))
    assert status["status_counts"] == {"ok": len(cases)} and status["source_counts"] == {"llm": len(cases)}
    for sid, rep in reports.items():
        assert status["per_case"][sid]["status"] == "ok"
        assert rep["source"] == "llm" and rep["evidence"] == packs[sid]["pack"]
        assert rep["risk_level"] == packs[sid]["board"]["final_risk_level"]
        assert cases[sid]["board_final"] == packs[sid]["board"]
    (RUN / "clinical_reports_oneb.json").write_text(json.dumps(reports, ensure_ascii=False, indent=1))
    (RUN / "clinical_reports_oneb_provenance.json").write_text(
        json.dumps({"kind": "derived-v7-method-on-new-choi-only-trace",
                    "source_run": str(V7), "input_packs": str(ROOT / "packs_nemotron35.json"),
                    "not_the_old_50_case_v7_gate_run": True}, ensure_ascii=False, indent=2))
    print("staged", list(reports), "verified against new Board and evidence pack")


if __name__ == "__main__":
    main()
