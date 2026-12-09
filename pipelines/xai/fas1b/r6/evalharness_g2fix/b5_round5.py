"""R6-P6 B5 round5: sidecar E2 cho S-arm (r1–r3, release A8, đã dựng); baseline B0/B1/B2 chỉ ghi trạng thái KHÔNG ÁP DỤNG.

Baseline: bản ghi legacy, verify_record(schema) = CHƯA XÁC MINH (unsupported_schema); release A8 không áp được (khác identity);
không có per_sentence_source theo ca -> mọi fact 'missing', E2 không tính được. Các trạng thái này được GHI RÕ.
Chỉ đọc run record và báo cáo; không gọi API; không mạng; không held-out.

  b5_round5.py   -> out_b5_sidecar_r5/S/<r>/ và out_b5_sidecar_r5/baseline/<B>/<r>/
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))

# Nạp pin TRƯỚC khi import mô-đun cục bộ (pin_a7 từ chối tệp cục bộ ngoài closure).
from pipelines.xai.fas1b.r6.evalharness_g2fix import gate1_pinned as G1  # noqa: E402
D, N = G1.load_modules(str(ROOT / "macadhd/outputs/exp_mas_trace/nemotron35_choi_shape/clinical_reports_nemotron_cov_v4.json"))
cases = N.build()["cases"]
sys.path.insert(0, str(HERE))
import b5_pilot_sidecar as bp  # noqa: E402
from pipelines.xai.fas1b.r6.evalharness_g2fix import pin_a7  # noqa: E402,F401
from pipelines.xai.fas1b.r6.obs_g2fix import runrec as RR  # noqa: E402
from pipelines.xai.fas1b.r6.p4_g2fix import cases as CS  # noqa: E402

SP = sys.modules["agents.specialist"].SEQ_SIGNAL_FEATURE
OUT = HERE / "out_b5_sidecar_r5"
S_RUNS = {"r1": ROOT / "reports/R6_P4_pilot_v2_live_20261201", "r2": ROOT / "reports/R6_P5_S_k3/r2",
          "r3": ROOT / "reports/R6_P5_S_k3/r3"}
BASE = ROOT / "reports/R6_P5_baseline_k3"


BASELINE_E2 = ("KHÔNG ÁP DỤNG — bản ghi baseline không có provenance theo câu (per_sentence_source); "
               "E2 là endpoint của Reporter có provenance")


def baseline_status(name, rdir):
    """Baseline: KHÔNG dựng sidecar, KHÔNG ghim events_sha1 (run_end legacy không có), KHÔNG tạo luật ghim mới.
    Chỉ ghi trạng thái: verify schema, release A8 không áp dụng, provenance theo ca, E2 không áp dụng."""
    rdir = Path(rdir)
    ver = RR.verify_record(rdir, scope="schema")
    rec = RR.read_record(rdir)
    prov_cases = sum(1 for c in rec["cases"].values() if c["final"] and c["final"].get("per_sentence_source"))
    closed = sum(1 for c in rec["cases"].values() if c["final"])
    end = rec["end"] or {}
    return {"arm": name, "run": rdir.name, "sidecar": None, "e2": {"status": "KHÔNG ÁP DỤNG", "reason": BASELINE_E2},
            "record_status": ver.get("status"), "record_problems": ver.get("problems"),
            "verify_scope": "schema", "identity": "KHÔNG ÁP DỤNG (release A8 khác identity)",
            "run_end_has_events_sha1": "events_sha1" in end, "closed_cases": closed, "provenance_cases": prov_cases,
            "pin_rule": "không áp dụng cho baseline (không tạo luật ghim mới)"}


def load_s_results(run):
    """Kết quả S-arm đã ghi ở lượt trước (không chạy lại)."""
    return json.loads((OUT / "S" / run / "b5_verify_result.json").read_text(encoding="utf8"))


def main():
    results = {"S": {}, "baseline": {}}
    for run in S_RUNS:
        results["S"][run] = load_s_results(run)
    for name in ("B0", "B1", "B2"):
        for run in ("r1", "r2", "r3"):
            res = baseline_status(name, BASE / name / run)
            results["baseline"].setdefault(name, {})[run] = res
            print("baseline", name, run, res["record_status"], res["e2"]["status"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "round5_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
                                             encoding="utf8")
    print("round5_results.json written", flush=True)


if __name__ == "__main__":
    main()
