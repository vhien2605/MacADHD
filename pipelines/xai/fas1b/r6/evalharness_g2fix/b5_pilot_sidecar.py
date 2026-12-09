"""R6-P6 B5 (bản nối pilot): đưa annotate_facts trên run.jsonl thật vào fact_sidecar, rồi verify.

Chỉ ĐỌC run record (run.jsonl + blobs/). Không sửa run record, không gọi API, không mạng.
Đường nạp: gate1_pinned.load_modules (pin_a7, đóng băng closure) → D, N; N.build() cho C và seq của từng ca;
extract_facts_with_trace (attribution, bóng quan sát) → annotate_facts (cùng attribution) trên report giao
(blob) + per_sentence_source của bản ghi; ghi sidecar ghim events_sha1 của run_end; rồi verify_sidecar.

Fail-closed: nếu verify_record của run record không ĐẠT thì KHÔNG ghi sidecar cho arm đó.

  b5_pilot_sidecar.py --arms S1a,S1,S2,S3 --pilot-root R --out O
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipelines.xai.fas1b.r6.evalharness_g2fix import fact_sidecar as fs  # noqa: E402

KEEP = ("fact_id", "branch", "e2_eligible", "sentence_source", "attribution_status", "fact_source")
DEFAULT_PILOT = ROOT / "reports" / "R6_P4_pilot_v2_live_20261201"
DEFAULT_OUT = HERE / "out_b5_sidecar"
DEFAULT_REPORTS = str(ROOT / "macadhd/outputs/exp_mas_trace/nemotron35_choi_shape/clinical_reports_nemotron_cov_v4.json")


def sidecar_rows(annotated, case_id, arm):
    """Lấy đúng trường hợp đồng của sidecar từ dòng annotate_facts; bỏ văn bản và ứng viên.
    fact_index = vị trí trong danh sách claims của ca (cùng thứ tự với gate1 pinned facts); verdict = nhãn S/NS/UK
    lấy từ cùng claims. gate1 pinned output không có fact_id, nên khoá nối ổn định là (case_id, fact_index, kind, section, idx, eid)."""
    out = []
    for i, r in enumerate(annotated):
        d = {k: r.get(k) for k in KEEP}
        d["case_id"] = case_id
        d["arm"] = arm
        d["fact_index"] = i
        d["fact_kind"] = r.get("kind")
        d["section"] = r.get("section")
        d["idx"] = r.get("idx")
        d["eid"] = r.get("eid")
        d["verdict"] = r.get("label")
        out.append(d)
    return out


def build_arm_sidecar(rows, run_jsonl, out_path):
    fs._check_facts(rows)  # kiểm giá trị trước khi đọc run record
    doc = fs.build_sidecar(run_jsonl, rows, out_path)
    return {"n_facts": doc["n_facts"], "n_e2_eligible": doc["n_e2_eligible"],
            "events_sha1": doc["events_sha1"], "out": str(out_path)}


def verify_arm_sidecar(sidecar_path, run_jsonl):
    try:
        facts = fs.verify_sidecar(sidecar_path, run_jsonl)
    except fs.SidecarError as exc:
        return {"valid": False, "n_facts": None, "n_e2_eligible": None, "reason": str(exc)}
    return {"valid": True, "n_facts": len(facts), "n_e2_eligible": sum(bool(f["e2_eligible"]) for f in facts),
            "reason": "khớp events_sha1 của run_end"}


def annotate_case(D, case, report, final, case_id, arm):
    """annotate_facts trên một ca. Trả (rows, problems); ca không exact vẫn giữ mọi dòng (như diagnostics)."""
    from pipelines.xai.fas1b.r6.evalharness_g2fix import attribution as A
    frozen, trace = A.extract_facts_with_trace(report, case["C"], case["seq"], D=D)
    try:
        rows = A.annotate_facts(report, frozen, trace, final["per_sentence_source"], case_id=case_id, arm=arm)
        problems = []
    except A.AttributionError as exc:
        rows, problems = exc.rows, exc.problems
    return rows, problems


PILOT_TRUSTED_IDENTITY = {"path": str(ROOT / "coord/r6_g2fix_release_identity_A8_20261201.json"),
                          "sha1": "e47aadd6f60edc9cabe3e223ff0ca907775508e4"}
E2_THRESHOLD = 10   # khai trước: tối thiểu 10 cặp hữu hiệu mỗi tập


def catalogue_check(pack, C):
    """Ca tái dựng được catalogue C nếu tập id và feature của pack pilot trùng C (không thừa, không thiếu, không lệch)."""
    pack_map = {e["id"]: e["feature"] for e in pack}
    if set(pack_map) != set(C):
        return {"ok": False, "reason": f"tập id khác: thiếu {sorted(set(C) - set(pack_map))[:3]}, thừa {sorted(set(pack_map) - set(C))[:3]}"}
    bad = [i for i in pack_map if C[i].get("feature") != pack_map[i]]
    if bad:
        return {"ok": False, "reason": f"feature lệch tại {bad[:3]}"}
    return {"ok": True, "reason": "catalogue khớp"}


def seq_check(pack, frozen_seq, phase_feature):
    """Ca tái dựng được seq nếu các pha mạng chuỗi (pha, share) của bản đóng băng khớp đúng mục model_reliance của pack pilot.
    Không có pha ở cả hai phía là hợp lệ. Mọi lệch (thiếu, thừa, share khác) -> unavailable kèm lý do."""
    frozen = {}
    for ph in frozen_seq or []:
        feat = phase_feature.get(ph.get("phase"))
        if feat is None:
            return {"ok": False, "reason": f"pha không biết trong bản đóng băng: {ph.get('phase')!r}"}
        frozen[feat] = f"about {100 * float(ph['share']):.0f}% of its contribution"
    pilot = {}
    for e in pack:
        text = e.get("model_reliance") or ""
        if "of its contribution" in text:
            pilot.setdefault(e["feature"], text)
    if set(pilot) != set(frozen):
        return {"ok": False, "reason": f"tập pha khác: bản đóng băng {sorted(frozen)}, pilot {sorted(pilot)}"}
    for feat, prefix in frozen.items():
        if not pilot[feat].startswith(prefix):
            return {"ok": False, "reason": f"share khác ở {feat}: đóng băng '{prefix}', pilot '{pilot[feat][:40]}'"}
    return {"ok": True, "reason": "seq khớp"}


def e2_status(valid, n_e2_eligible, threshold=E2_THRESHOLD):
    """E2 chỉ tính trên sidecar hợp lệ; dưới ngưỡng khai trước -> KHÔNG ĐỦ DỮ LIỆU."""
    if not valid or n_e2_eligible is None or n_e2_eligible < threshold:
        return "KHÔNG ĐỦ DỮ LIỆU"
    return "ĐỦ DỮ LIỆU"


def collect_rows(arm, arm_dir, D, cases, phase_feature):
    """Dựng lại toàn bộ dòng sidecar của arm từ run record (chỉ đọc). Trả (rows, unavailable, n_closed)."""
    from pipelines.xai.fas1b.r6.obs_g2fix import runrec as RR
    from pipelines.xai.fas1b.r6.p4_g2fix import cases as CS
    rec = RR.read_record(arm_dir)
    blobs = RR.BlobStore(arm_dir / "blobs")
    rows, unavailable, n_closed = [], {}, 0
    for sid in sorted(rec["cases"], key=int):
        final = rec["cases"][sid]["final"]
        if final is None:
            unavailable[sid] = "ca chưa đóng trong run record"
            continue
        n_closed += 1
        pack = CS.load_cases([sid])[sid]["pack"]
        cat = catalogue_check(pack, cases[sid]["C"])
        sq = seq_check(pack, cases[sid]["seq"], phase_feature)
        if not cat["ok"] or not sq["ok"]:
            unavailable[sid] = ("catalogue: " + cat["reason"]) if not cat["ok"] else ("seq: " + sq["reason"])
            continue
        report = json.loads(blobs.get_bytes(final["report_blob"]).decode("utf8"))
        annotated, _problems = annotate_case(D, cases[sid], report, final, sid, arm)
        rows.extend(sidecar_rows(annotated, sid, arm))
    return rows, unavailable, n_closed


def matches_rebuild(sidecar_path, rebuilt_rows, run_jsonl):
    """Sidecar hợp lệ VÀ băm nội dung facts trùng với bản dựng lại từ run record (so sánh chuẩn hoá)."""
    base = verify_arm_sidecar(sidecar_path, run_jsonl)
    if not base["valid"]:
        return {"valid": False, "rebuild_match": False, "reason": base["reason"]}
    doc = json.loads(Path(sidecar_path).read_text(encoding="utf8"))
    rebuilt_digest = fs.facts_digest(rebuilt_rows)
    ok = rebuilt_digest == doc["facts_sha1"]
    return {"valid": ok, "rebuild_match": ok, "rebuilt_facts_sha1": rebuilt_digest,
            "reason": "khớp dựng lại từ run record" if ok else "nội dung sidecar khác bản dựng lại từ run record"}


def baseline_e2_status(record_ok, provenance_cases, n_cases, threshold=E2_THRESHOLD):
    """Baseline: E2 chỉ tính khi bản ghi ĐẠT VÀ có provenance theo câu (per_sentence_source) đủ ca; nếu không -> không đủ dữ liệu."""
    if not record_ok or not provenance_cases:
        return "KHÔNG ĐỦ DỮ LIỆU"
    return e2_status_cases(True, n_cases, threshold)


def e2_fact_count(rows):
    return sum(1 for r in rows if r.get("e2_eligible") is True)


def e2_case_count(rows):
    """Số CA có ít nhất một fact e2_eligible (đếm theo ca, khai trước: 10 cặp hữu hiệu mỗi tập)."""
    return len({r["case_id"] for r in rows if r.get("e2_eligible") is True})


def e2_status_cases(valid, n_cases, threshold=E2_THRESHOLD):
    if not valid or n_cases is None or n_cases < threshold:
        return "KHÔNG ĐỦ DỮ LIỆU"
    return "ĐỦ DỮ LIỆU"


def run_arm(arm, arm_dir, D, cases, out_dir, phase_feature):
    from pipelines.xai.fas1b.r6.obs_g2fix import runrec as RR
    from pipelines.xai.fas1b.r6.p4_g2fix import cases as CS
    arm_dir = Path(arm_dir)
    run = arm_dir / "run.jsonl"
    # release-verify với identity A8 đã ĐẠT cho pilot (coord identity A8, sha e47aadd6). Fail-closed nếu không ĐẠT.
    ver = RR.verify_record(arm_dir, scope="release", trusted_identity=PILOT_TRUSTED_IDENTITY)
    result = {"arm": arm, "record_status": ver.get("status"), "verify_scope": "release", "identity": "A8",
              "sidecar": None, "verify": None, "cases": None, "coverage": None, "e2": None}
    if ver.get("status") != "ĐẠT":
        result["note"] = "run record không ĐẠT (release/A8): không ghi sidecar (fail-closed)"
        result["e2"] = {"status": e2_status(False, None), "n_e2_eligible": None, "threshold": E2_THRESHOLD}
        return result
    rows, unavailable, n_closed = collect_rows(arm, arm_dir, D, cases, phase_feature)
    n_avail = n_closed - len(unavailable)
    out_path = Path(out_dir) / f"fact_sidecar_{arm}.json"
    result["sidecar"] = build_arm_sidecar(rows, run, out_path)
    result["verify"] = verify_arm_sidecar(out_path, run)
    # kiểm lại độc lập: dựng lại toàn bộ facts từ run record rồi so băm với sidecar đã ghi
    rederived, _u, _n = collect_rows(arm, arm_dir, D, cases, phase_feature)
    result["rebuild"] = matches_rebuild(out_path, rederived, run)
    n_e2 = result["sidecar"]["n_e2_eligible"]
    n_e2_cases = e2_case_count(rows)
    result["cases"] = {"closed": n_closed, "available": n_avail, "unavailable": len(unavailable)}
    result["coverage"] = {"available_share": round(n_avail / n_closed, 4) if n_closed else None,
                          "unavailable_reasons": unavailable}
    result["e2"] = {"status": e2_status_cases(result["verify"]["valid"] and result["rebuild"]["rebuild_match"], n_e2_cases),
                   "n_e2_cases": n_e2_cases, "n_e2_facts": n_e2, "threshold": E2_THRESHOLD, "unit": "ca"}
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(prog="b5_pilot_sidecar")
    ap.add_argument("--arms", default="S1a,S1,S2,S3")
    ap.add_argument("--pilot-root", default=str(DEFAULT_PILOT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    from pipelines.xai.fas1b.r6.evalharness_g2fix import gate1_pinned as G1
    D, N = G1.load_modules(DEFAULT_REPORTS)
    cases = N.build()["cases"]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for arm in a.arms.split(","):
        from pipelines.xai.fas1b.r6.evalharness_g2fix import pin_a7  # noqa: F401  (đã nạp closure)
        sp = sys.modules["agents.specialist"].SEQ_SIGNAL_FEATURE
        results.append(run_arm(arm, Path(a.pilot_root) / arm, D, cases, out_dir, sp))
    (out_dir / "b5_verify_result.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                                   encoding="utf8")
    print(json.dumps([{k: r[k] for k in ("arm", "record_status")} | {"verify_valid": (r["verify"] or {}).get("valid")}
                      for r in results], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
