"""R6-P6 B4 (dev1, A7): CLI Gate 2 / Gate 3 trên đường ghim.

  run_gate23.py gate2 --reports P --out D
      Chạy eraser_1b.py ĐÓNG BĂNG (sha 30fff6a0) qua môi trường FAS1B_REPORTS=P, FAS1B_OUT=D.
      Đầu ra: D/eraser.json, D/eraser_per_case.csv.
  run_gate23.py gate3 --reports P --out D
      Chạy gate2 vào D rồi ec_arm.py (EC). IW (iw_arm) CHƯA PORT: lệnh thoát mã 4 sau khi ghi EC.
  run_gate23.py bytecheck [--out SCRATCH]
      Chạy lại gate2 và EC trên báo cáo 25b56f1a rồi so với bản đóng băng (fas1b/out, gate3_ec/out_EC).
      Mã thoát: 0 TRÙNG; 1 LỆCH; 2 thiếu tệp hoặc sai sha đầu vào.
Không gọi API. Không held-out. Không sửa tệp đóng băng."""
import argparse, filecmp, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAS = HERE.parents[1]
ROOT = FAS.parents[2]
PY = str(ROOT / "macadhd/.venv/bin/python")
ERASER = FAS / "eraser_1b.py"
EC_ARM = HERE / "ec_arm.py"
IW_ARM = HERE / "iw_arm.py"
MAP_TABLE = FAS / "gate3_iw" / "out_map" / "map_table.csv"
FROZEN_IW = FAS / "gate3_iw" / "out_IW"
FROZEN_REPORTS = ROOT / "macadhd/outputs/exp_mas_trace/nemotron35_choi_shape/clinical_reports_nemotron_cov_v4.json"
FROZEN_OUT = FAS / "out"
FROZEN_EC = FAS / "gate3_ec" / "out_EC"
PINS = {ERASER: "30fff6a0", FAS / "doc_1b.py": "0326be89", FAS / "nguon_1b.py": "a902804c", FAS / "gate3_ec" / "ec_score.py": "8a06f550",
        FAS / "gate3_iw" / "iw_cov.py": "39ae3f0e", MAP_TABLE: "9b54db94"}
REPORTS_SHA = "25b56f1a"
ERASER_CSV_SHA = "0c9907ba"
EC_DROP = ("pins", "inputs_sha8")   # khoá do arm thêm/đổi; so sánh phần còn lại


def strip(o):
    """Bỏ khoá không tất định (cpu_seconds) và khoá I/O của arm; đệ quy."""
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in EC_DROP and k != "cpu_seconds"}
    if isinstance(o, list):
        return [strip(x) for x in o]
    return o


def sha8(p):
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()[:8]


def check_frozen_code():
    bad = {str(p.relative_to(ROOT)): sha8(p) for p, h in PINS.items() if h is not None and (not p.exists() or sha8(p) != h)}
    if bad:
        print("sha mã đóng băng sai:", bad, file=sys.stderr); sys.exit(2)


def need_reports(p):
    if not Path(p).is_file():
        print(f"thiếu báo cáo: {p}", file=sys.stderr); sys.exit(2)


def run_gate2(reports, out):
    need_reports(reports); check_frozen_code()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "FAS1B_REPORTS": str(Path(reports).resolve()), "FAS1B_OUT": str(out.resolve())}
    cp = subprocess.run([PY, "-B", str(ERASER)], cwd=str(ROOT), env=env, capture_output=True, text=True)
    (out / "eraser_stdout.log").write_text(cp.stdout + cp.stderr, encoding="utf8")
    if cp.returncode or not (out / "eraser_per_case.csv").exists():
        print("eraser_1b lỗi, xem", out / "eraser_stdout.log", file=sys.stderr); sys.exit(1)
    return out / "eraser_per_case.csv"


def run_ec(reports, eraser_csv, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cp = subprocess.run([PY, "-B", str(EC_ARM), "--run", "--reports", str(Path(reports).resolve()),
                         "--eraser", str(Path(eraser_csv).resolve()), "--out", str(out.resolve())],
                        cwd=str(ROOT), capture_output=True, text=True)
    (out / "ec_stdout.log").write_text(cp.stdout + cp.stderr, encoding="utf8")
    if cp.returncode:
        print("ec_arm lỗi, xem", out / "ec_stdout.log", file=sys.stderr); sys.exit(1)


def cmd_gate2(a):
    run_gate2(a.reports, a.out); print("gate2 ghi", a.out)
    print("gate2_sensitivity.tsv CHƯA PORT (policy median_ctrl/mean_ctrl/median_adhd/zero/resample)", file=sys.stderr); sys.exit(4)


def run_iw(reports, eraser_csv, map_csv, out):
    out = Path(out)
    cp = subprocess.run([PY, "-B", str(IW_ARM), "--run", "--reports", str(Path(reports).resolve()),
                         "--eraser", str(Path(eraser_csv).resolve()), "--map", str(Path(map_csv).resolve()),
                         "--out", str(out.resolve())], cwd=str(ROOT), capture_output=True, text=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "iw_stdout.log").write_text(cp.stdout + cp.stderr, encoding="utf8")
    if cp.returncode:
        print("iw_arm lỗi, xem", out.parent / "iw_stdout.log", file=sys.stderr); sys.exit(1)


def cmd_gate3(a):
    out = Path(a.out)
    eraser_csv = run_gate2(a.reports, out)
    run_ec(a.reports, eraser_csv, out / "ec")
    run_iw(a.reports, eraser_csv, MAP_TABLE, out / "iw")
    print("gate3 ghi", out, "(EC + IW)")
    sys.exit(0)


def cmd_bytecheck(a):
    if sha8(FROZEN_REPORTS) != REPORTS_SHA:
        print("báo cáo 25b56f1a sai sha", file=sys.stderr); sys.exit(2)
    check_frozen_code()
    scratch = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="g23_"))
    scratch.mkdir(parents=True, exist_ok=True)
    eraser_csv = run_gate2(FROZEN_REPORTS, scratch / "gate2")
    diffs = []
    for name in ("eraser_per_case.csv", "eraser.json"):
        if not filecmp.cmp(scratch / "gate2" / name, FROZEN_OUT / name, shallow=False):
            diffs.append(f"gate2/{name}")
    run_ec(FROZEN_REPORTS, eraser_csv, scratch / "ec")
    for f in sorted(FROZEN_EC.glob("ec_items_*.csv")):
        if not filecmp.cmp(scratch / "ec" / f.name, f, shallow=False):
            diffs.append(f"ec/{f.name}")
    if strip(json.loads((scratch / "ec" / "ec_summary.json").read_text())) != strip(json.loads((FROZEN_EC / "ec_summary.json").read_text())):
        diffs.append("ec/ec_summary.json (ngoài khoá pins/inputs_sha8)")
    run_iw(FROZEN_REPORTS, eraser_csv, MAP_TABLE, scratch / "iw")
    if not filecmp.cmp(scratch / "iw" / "iw_items_scope.csv", FROZEN_IW / "iw_items_scope.csv", shallow=False):
        diffs.append("iw/iw_items_scope.csv")
    if strip(json.loads((scratch / "iw" / "iw_summary.json").read_text())) != strip(json.loads((FROZEN_IW / "iw_summary.json").read_text())):
        diffs.append("iw/iw_summary.json (ngoài pins/inputs_sha8/cpu_seconds)")
    if diffs:
        print("bytecheck LỆCH:", diffs); sys.exit(1)
    n = len(json.loads((FROZEN_REPORTS).read_text()))
    print(f"bytecheck gate2+EC+IW: TRÙNG (eraser_per_case.csv, eraser.json, 5 ec_items, ec_summary, iw_items_scope, iw_summary; {n} ca)")
    sys.exit(0)


def main():
    ap = argparse.ArgumentParser(prog="run_gate23")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("gate2", cmd_gate2), ("gate3", cmd_gate3)):
        p = sub.add_parser(name); p.add_argument("--reports", required=True); p.add_argument("--out", required=True); p.set_defaults(fn=fn)
    b = sub.add_parser("bytecheck"); b.add_argument("--out", default=None); b.set_defaults(fn=cmd_bytecheck)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
