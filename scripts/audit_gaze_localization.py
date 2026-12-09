"""Read-only audit: why 3 gaze rows of the oneb_full_v7_20261206 run are not localizable.

Pre-declared rule (written before looking at per-trial results; no report text, colour or verdict is read):
a session-wide gaze claim is "localizable on trial k" iff the SAME marker condition used by slide_case_gaze.panel()
holds on an eligible trial (Load==1, probe_ok, valid>=.7 in all 3 panels = candidate_trials' eligibility):
  long/horiz/vert: some 20 ms point of a dot phase with >=30% long 1 ms steps (HALF) ; off: some dot-phase point |x| or |y|>100.
Counts only. Writes JSON; does NOT touch slides, packs, reports or the gaze_XX.json files.

    PYTHONPATH=. .venv/bin/python -m scripts.audit_gaze_localization
"""
import json
from pathlib import Path

import numpy as np

from scripts import build_case_gaze as B
from core.loader import load_sessions

OUT = Path("outputs/oneb_full_v7_20261206/gaze_localization_audit")
HALF = .3


def audit(index):
    s = next(load_sessions(B.MAT, [index]))
    vp, valid, onsets, center = B.prep(s)
    st = B.session_stats(s, vp)
    probe_ok = [t["probe_ok"] for t in json.loads((B.OUT / "ctrl_ref.json").read_text())["trial"]]
    shown = json.loads((B.OUT / f"gaze_{index:02d}.json").read_text())["trial"]
    rows, n_elig = [], 0
    for k, o in enumerate(onsets[:160]):
        if s.trials["Load"][k] != 1 or not probe_ok[k]:
            continue
        tp = B.trial_paths(s, valid, o, center, st)
        if min(w["valid"] for w in tp) < .7:
            continue
        n_elig += 1
        full = B.full_path(s, valid, o, center, st)
        arr = [p for p in full if p and p[4].startswith("a")]
        rows.append({"trial": k + 1,
                     "long": any(p[2] >= HALF or p[3] >= HALF for p in arr),
                     "horiz": any(p[2] >= HALF for p in arr), "vert": any(p[3] >= HALF for p in arr),
                     "off": any(max(abs(p[0]), abs(p[1])) > 100 for p in arr),
                     "off_frac": round(max((w["off"] or 0) for w in tp), 3)})
    summ = {q: sum(r[q] for r in rows) for q in ("long", "horiz", "vert", "off")}
    return {"index": index, "subject": s.subject, "n_eligible": n_elig, "shown_trial": shown,
            "shown_trial_flags": next((r for r in rows if r["trial"] == shown), None),
            "trials_with_event": summ, "per_trial": rows}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for idx in (2, 17, 46):
        r = audit(idx)
        (OUT / f"loc_{idx:02d}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print(idx, r["subject"], "eligible", r["n_eligible"], "shown", r["shown_trial"], r["shown_trial_flags"],
              "events", r["trials_with_event"], flush=True)
