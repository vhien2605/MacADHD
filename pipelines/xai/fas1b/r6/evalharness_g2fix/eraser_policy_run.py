"""R6-P6 Gate 2, việc 1 (bản đầy đủ): chạy eraser_1b ĐÓNG BĂNG OFFLINE (CPU, không API, không mạng)
với từng chính sách giá trị thay, rồi ghép TSV 50 ca × 5 chính sách kèm sign-flip so với median_ctrl.

Cách làm: nạp pipelines/xai/fas1b/eraser_1b.py bằng importlib (KHÔNG sửa tệp), kiểm sha đóng băng 30fff6a0,
rồi thay hàm _ref_values (chỉ trong bộ nhớ của tiến trình này) bằng chính sách khai trước:
  median_ctrl: giữ nguyên hàm đóng băng (median trẻ đối chứng fold-train)  → phải trùng byte bản đóng băng
  mean_ctrl / median_adhd / zero / resample: gate2_core.replacement_values (định nghĩa khai trước),
      nhãn 0 = Ctrl, 1 = off-ADHD (label của features_v2_nowisc.csv), seed 40 cho resample.
Mọi thứ khác (fold, mô hình, 100 lần random, seed 40, Wilcoxon) giữ nguyên.

  eraser_policy_run.py run   --policy P --out D      chạy 1 chính sách, ghi D/eraser_per_case.csv, eraser.json, policy_run.json
  eraser_policy_run.py table --runs-root R --out O   ghép R/<policy>/eraser_per_case.csv → O/gate2_sensitivity.tsv + summary
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAS = HERE.parents[1]
ERASER = FAS / "eraser_1b.py"
FROZEN = FAS / "out"
ERASER_SHA8 = "30fff6a0"
PER_CASE_SHA8 = "0c9907ba"
ERASER_JSON_SHA8 = "7542012f"
DEFAULT_RUNS = HERE / "out_gate2_sensitivity" / "runs"
DEFAULT_TABLE = HERE / "out_gate2_sensitivity"

POLICIES = ("median_ctrl", "mean_ctrl", "median_adhd", "zero", "resample")
AGENTS = ("Pupillometry", "Oculomotor", "Behavioral")
# Trạng thái thật: median_ctrl đã kiểm trùng byte với bản đóng băng; bốn chính sách còn lại chạy offline theo khai trước.
STATUS = {"median_ctrl": "OK_TAI_LAP_TRUNG_BYTE", "mean_ctrl": "CHAY_OFFLINE_THEO_CHINH_SACH",
          "median_adhd": "CHAY_OFFLINE_THEO_CHINH_SACH", "zero": "CHAY_OFFLINE_THEO_CHINH_SACH",
          "resample": "CHAY_OFFLINE_THEO_CHINH_SACH"}
COLUMNS = ["subject", "policy", "status", "n_cited", "p_pool", "comp_cited", "comp_random_mean",
           "suff_cited", "suff_random_mean", "comp_Pupillometry", "comp_Oculomotor", "comp_Behavioral",
           "sign_flip_pooled", "sign_flip_channels"]


def _block_network(*args, **kwargs):
    raise RuntimeError("socket bị chặn: chạy offline")


def block_network():
    socket.socket.connect = _block_network
    socket.socket.connect_ex = _block_network


def sha8(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:8]


def sign_flip(a, b):
    """Đổi dấu theo ngưỡng 0: dương so với không dương (0 và âm cùng nhóm)."""
    return (float(a) > 0) != (float(b) > 0)


def make_ref(policy, seed=40):
    """Trả hàm thay thế _ref_values(df_tr, norms, cols) cho chính sách; None = giữ hàm đóng băng."""
    if policy == "median_ctrl":
        return None
    if policy not in POLICIES:
        raise ValueError(f"chính sách không hợp lệ: {policy}")
    from gate2_core import replacement_values

    def ref(df_tr, norms, cols):
        rows = df_tr.to_dict("records")
        labels = [int(v) for v in df_tr["label"].tolist()]
        return replacement_values(rows, labels, list(cols), policy, seed)
    return ref


def _load_frozen_eraser():
    got = sha8(ERASER)
    if got != ERASER_SHA8:
        raise RuntimeError(f"eraser_1b.py sai sha {got} (cần {ERASER_SHA8})")
    spec = importlib.util.spec_from_file_location("eraser_1b_frozen", ERASER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_policy(policy, out_dir, reps=100, seed=40):
    block_network()
    mod = _load_frozen_eraser()
    ref = make_ref(policy, seed)
    if ref is not None:
        mod._ref_values = ref
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = mod.run(reps=reps, seed=seed, out_dir=out_dir)
    pc = out_dir / "eraser_per_case.csv"
    doc = {"policy": policy, "eraser_1b_sha8": ERASER_SHA8, "seed": seed, "reps": reps,
           "per_case_sha8": sha8(pc), "eraser_json_sha8": sha8(out_dir / "eraser.json"),
           "n_cases": summary["coverage"]["n_cases"], "integrity_status": summary["status"],
           "note": "eraser.json giữ nguyên chuỗi 'median' của bản đóng băng; chính sách thật ghi ở đây"}
    (out_dir / "policy_run.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                             encoding="utf8")
    return doc


def _read_per_case(path):
    with open(path, newline="", encoding="utf8") as fh:
        return {r["subject"]: r for r in csv.DictReader(fh)}


def build_table(runs, out_dir):
    """runs: {policy: thư mục chứa eraser_per_case.csv}. Ghi gate2_sensitivity.tsv + gate2_sensitivity_summary.json."""
    missing = [p for p in POLICIES if p not in runs]
    if missing:
        raise RuntimeError(f"thiếu lượt chạy: {missing}")
    per = {p: _read_per_case(Path(runs[p]) / "eraser_per_case.csv") for p in POLICIES}
    subjects = sorted(per["median_ctrl"], key=int)
    for p in POLICIES:
        if sorted(per[p], key=int) != subjects:
            raise RuntimeError(f"tập ca của {p} khác median_ctrl")
        for s in subjects:  # p0 và p_pool không phụ thuộc chính sách thay thế
            if per[p][s]["p_pool"] != per["median_ctrl"][s]["p_pool"]:
                raise RuntimeError(f"p_pool lệch giữa {p} và median_ctrl tại ca {s}")
    rows = []
    stats = {p: {"flip_pooled": 0, "flip_channels": 0, "n_channel_cells": 0, "comp_sum": 0.0} for p in POLICIES}
    for p in POLICIES:
        for s in subjects:
            r, base = per[p][s], per["median_ctrl"][s]
            flip_pool = sign_flip(r["comp"], base["comp"])
            flip_ch = sum(sign_flip(r[f"{a}_comp"], base[f"{a}_comp"]) for a in AGENTS)
            stats[p]["flip_pooled"] += int(flip_pool)
            stats[p]["flip_channels"] += flip_ch
            stats[p]["n_channel_cells"] += len(AGENTS)
            stats[p]["comp_sum"] += float(r["comp"])
            rows.append({"subject": s, "policy": p, "status": STATUS[p], "n_cited": r["n_cited"],
                         "p_pool": r["p_pool"], "comp_cited": r["comp"], "comp_random_mean": r["comp_random"],
                         "suff_cited": r["suff"], "suff_random_mean": r["suff_random"],
                         "comp_Pupillometry": r["Pupillometry_comp"], "comp_Oculomotor": r["Oculomotor_comp"],
                         "comp_Behavioral": r["Behavioral_comp"], "sign_flip_pooled": int(flip_pool),
                         "sign_flip_channels": flip_ch})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "gate2_sensitivity.tsv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r[c] for c in COLUMNS])
    n = len(subjects)
    per_policy = {}
    for p in POLICIES:
        st = stats[p]
        per_policy[p] = {"n_rows": n, "flip_pooled": st["flip_pooled"],
                         "flip_pooled_share": st["flip_pooled"] / n,
                         "flip_channels": st["flip_channels"], "n_channel_cells": st["n_channel_cells"],
                         "flip_channels_share": st["flip_channels"] / st["n_channel_cells"],
                         "mean_comp_pooled": st["comp_sum"] / n}
    summary = {"n_rows": len(rows), "n_cases": n, "policies": list(POLICIES), "per_policy": per_policy,
               "flip_rule": "đổi dấu = (Comp_p > 0) khác (Comp_median_ctrl > 0); kênh = 3 Specialist trên 50 ca"}
    (out_dir / "gate2_sensitivity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="eraser_policy_run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--policy", required=True, choices=POLICIES)
    r.add_argument("--out", required=True)
    t = sub.add_parser("table")
    t.add_argument("--runs-root", default=str(DEFAULT_RUNS))
    t.add_argument("--out", default=str(DEFAULT_TABLE))
    a = ap.parse_args(argv)
    if a.cmd == "run":
        doc = run_policy(a.policy, a.out)
        print(json.dumps(doc, ensure_ascii=False, indent=2))
        return 0
    runs = {p: Path(a.runs_root) / p for p in POLICIES}
    s = build_table(runs, a.out)
    print(f"TSV {s['n_rows']} dòng, {s['n_cases']} ca")
    return 0


if __name__ == "__main__":
    sys.exit(main())
