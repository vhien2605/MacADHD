"""R6-P6 Gate 2 — việc 1: bảng độ nhạy 5 chính sách giá trị thay (gate2_sensitivity.tsv).

Chính sách (khai trước, KHÔNG tự đặt): gate2_core.POLICIES = median_ctrl, mean_ctrl, median_adhd, zero, resample;
định nghĩa tại gate2_core.replacement_values, INTERFACE_gate23_baseline.md §1, R6_P2_khai_truoc_researcher §9 (Gate 2).

Nguồn: eraser_per_case.csv đóng băng (sha1 0c9907ba..., pipelines/xai/fas1b/out/). Chỉ ĐỌC nguồn.
Tái dựng từ per-case:
  - median_ctrl: đúng chính sách đóng băng của eraser_1b (median trẻ đối chứng fold-train). Giá trị Comp/Suff/random
    đã nằm trong per-case → SAO CHÉP nguyên chuỗi, không tính lại.
  - mean_ctrl, median_adhd, zero, resample: KHÔNG tái dựng được từ per-case. Per-case chỉ chứa Comp/Suff dưới
    median_ctrl; Comp dưới giá trị thay khác cần chạy lại mô hình trên ma trận đặc trưng và giá trị thay tương ứng
    (không có trong per-case). Ghi NA + lý do, không bịa.
  - ood_ratio: cho mọi chính sách NA, cần hàng train (không có trong per-case).
Đầu ra: 50 ca × 5 chính sách = 250 dòng. Chỉ stdlib.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

from gate2_core import POLICIES

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE.parents[1] / "out" / "eraser_per_case.csv"
DEFAULT_OUT = HERE / "out_gate2_sensitivity"
EXPECTED_SHA1_PREFIX = "0c9907ba"
FROZEN_POLICY = "median_ctrl"

COLUMNS = ["subject", "policy", "status", "n_cited", "p_pool", "comp_cited", "comp_random_mean",
           "suff_cited", "suff_random_mean", "ood_ratio", "reason"]

REASON_FROZEN = ("TÁI_DỰNG: chép từ eraser_per_case.csv (median_ctrl = chính sách đóng băng); "
                 "ood_ratio NA: cần hàng train, không có trong per-case")
REASON_OTHER = ("KHÔNG_TÁI_DỰNG từ per-case: per-case chỉ chứa Comp/Suff dưới median_ctrl; Comp dưới giá trị thay "
                "khác cần chạy lại mô hình trên ma trận đặc trưng (không có trong per-case); "
                "ood_ratio NA: cần hàng train")


class SourceError(RuntimeError):
    pass


def load_source(path, expected_prefix=EXPECTED_SHA1_PREFIX):
    """Đọc per-case, kiểm sha1 đầu vào. Trả (rows, sha1_đầy_đủ). Sai sha → SourceError (không đọc tiếp)."""
    data = Path(path).read_bytes()
    sha = hashlib.sha1(data).hexdigest()
    if not sha.startswith(expected_prefix):
        raise SourceError(f"sha1 {sha} không khớp tiền tố {expected_prefix}")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf8"))))
    return rows, sha


def build_rows(per_case_rows):
    """Một dòng cho mỗi (ca, chính sách), theo thứ tự ca rồi POLICIES."""
    out = []
    for s in per_case_rows:
        for p in POLICIES:
            base = {"subject": s["subject"], "policy": p, "n_cited": s["n_cited"], "p_pool": s["p_pool"],
                    "ood_ratio": "NA"}
            if p == FROZEN_POLICY:
                row = {**base, "status": "TÁI_DỰNG", "comp_cited": s["comp"], "comp_random_mean": s["comp_random"],
                       "suff_cited": s["suff"], "suff_random_mean": s["suff_random"], "reason": REASON_FROZEN}
            else:
                row = {**base, "status": "KHÔNG_TÁI_DỰNG", "comp_cited": "NA", "comp_random_mean": "NA",
                       "suff_cited": "NA", "suff_random_mean": "NA", "reason": REASON_OTHER}
            out.append(row)
    return out


def summarize(rows, source_sha1):
    per = {}
    for p in POLICIES:
        mine = [r for r in rows if r["policy"] == p]
        per[p] = {"n_rows": len(mine),
                  "n_reproduced": sum(r["status"] == "TÁI_DỰNG" for r in mine),
                  "n_na": sum(r["comp_cited"] == "NA" for r in mine),
                  "sign_flip_vs_median_ctrl": "NA: cần Comp dưới chính sách này"
                  if p != FROZEN_POLICY else "0 (chuẩn)"}
    return {"source": "eraser_per_case.csv", "source_sha1": source_sha1, "n_rows": len(rows),
            "n_cases": len({r["subject"] for r in rows}), "policies": list(POLICIES), "per_policy": per}


def write_outputs(rows, summary, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "gate2_sensitivity.tsv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r[c] for c in COLUMNS])
    (out_dir / "gate2_sensitivity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf8")


def run(source, out_dir, expected_prefix=EXPECTED_SHA1_PREFIX):
    rows, sha = load_source(source, expected_prefix)
    out = build_rows(rows)
    summary = summarize(out, sha)
    write_outputs(out, summary, out_dir)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gate2_sensitivity")
    ap.add_argument("--source", default=str(DEFAULT_SOURCE))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    try:
        s = run(a.source, a.out)
    except SourceError as exc:
        print(f"LỖI nguồn: {exc}", file=sys.stderr)
        return 2
    print(f"gate2_sensitivity: {s['n_rows']} dòng, {s['n_cases']} ca, sha nguồn {s['source_sha1'][:8]}")
    for p in POLICIES:
        print(f"  {p}: tái dựng {s['per_policy'][p]['n_reproduced']}/{s['per_policy'][p]['n_rows']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
