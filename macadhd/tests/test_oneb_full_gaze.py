"""Repeated E# claims in distinct clauses must remain separate gaze cards."""

import json
from collections import Counter
from pathlib import Path

from scripts import slide_case_gaze as gaze


def test_repeated_claims_are_not_collapsed():
    root = Path(__file__).resolve().parents[1]
    G = json.loads((root / "outputs/case_replay/gaze_17.json").read_text())
    reports = json.loads((root / "outputs/oneb_full_v7_20261206/nemotron35/"
                          "clinical_reports_oneb.json").read_text())
    rows = [row for card in gaze.cards(G, reports["18"], 17) for row in card["rows"]]
    counts = Counter(row["id"] for row in rows)
    assert counts["E9"] >= 2 and counts["E10"] >= 2, counts


if __name__ == "__main__":
    test_repeated_claims_are_not_collapsed()
