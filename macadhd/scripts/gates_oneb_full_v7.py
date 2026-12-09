"""Gate 1 (facts) on the NEW run oneb_full_v7_20261206 (report + its own Board/cases), frozen evaluator code untouched.

nguon_1b.build(trace=...) is a parameter; we point it at the new trace dir. Nothing from the old v5.1 trace is read.
    macadhd/.venv/bin/python -B macadhd/scripts/gates_oneb_full_v7.py gate1
"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipelines.xai.fas1b.r6.evalharness_g2fix import gate1_pinned as G1

RUN = ROOT / os.getenv("ONEB_RUN", "macadhd/outputs/oneb_full_v7_20261206")
NEW_TRACE = RUN / "nemotron35"
REPORTS = NEW_TRACE / "clinical_reports_oneb.json"
OUT = ROOT / os.getenv("ONEB_GATES_OUT", "reports/ONEB_full_v7_20261206/gates")
SUBJECTS = set(os.getenv("ONEB_SUBJECTS", "03,18,30").split(","))

def run_gate1():
    orig = G1.load_modules
    def lm(reports):
        D, N = orig(reports)
        ob = N.build
        N.build = lambda: ob(trace=NEW_TRACE)
        return D, N
    G1.load_modules = lm
    sys.argv = ["gate1_pinned", "facts", "--reports", str(REPORTS), "--out", str(OUT / "gate1")]
    G1.main()


if __name__ == "__main__" and sys.argv[1:2] == ["gate1"]:
    run_gate1()


def run_gate2():
    """Gate 2 (ERASER) with the frozen eraser_1b code, trace pointed at the NEW run. 3 cases; descriptive only."""
    import os
    os.environ["FAS1B_REPORTS"] = str(REPORTS)
    os.environ["FAS1B_OUT"] = str(OUT / "gate2")
    sys.path.insert(0, str(ROOT / "pipelines/xai/fas1b"))
    import eraser_1b as E
    E.TRACE = NEW_TRACE
    ob = E.N.build
    E.N.build = lambda *a, **k: ob(trace=NEW_TRACE)
    s = E.run()
    print(json.dumps(s, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__" and sys.argv[1:2] == ["gate2"]:
    run_gate2()


def run_gate3():
    """Gate 3 (EC) with frozen ec_arm formulas. Only the input pins are re-pointed: cases.json pin -> the new run's cases.json
    (its own sha), and the case-set check (50 old Board / 31 dev) -> the 3 cases of this run. Metric code untouched."""
    import hashlib
    sys.path.insert(0, str(ROOT / "pipelines/xai/fas1b"))
    from pipelines.xai.fas1b.r6.evalharness_g2fix import ec_arm as EC
    cj = NEW_TRACE / "cases.json"
    EC.TRACE = NEW_TRACE
    EC.PINS = {str(cj): hashlib.sha1(cj.read_bytes()).hexdigest()[:8], str(EC.FAS / "doc_1b.py"): "0326be89"}
    EC.check_case_set = lambda ids: ("oneb_full_v7_3cases", len(ids)) if set(ids) == SUBJECTS else (_ for _ in ()).throw(SystemExit("bad case set"))
    sys.argv = ["ec_arm", "--run", "--reports", str(REPORTS), "--eraser", str(OUT / "gate2/eraser_per_case.csv"),
                "--out", str(OUT / "gate3_ec")]
    EC.main()


if __name__ == "__main__" and sys.argv[1:2] == ["gate3"]:
    run_gate3()
