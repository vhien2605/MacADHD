"""R6 addendum bổ sung (coord/R6_SUPP_ADDENDUM_20261202.md, sha1 54b9b493): phân tích Pupillometry, DEV 31 ca, 13 lượt.

Không sửa iw_arm.py / iw_cov.py / eraser_1b.py. Chỉ đổi trong tiến trình: đường dẫn đầu vào/ra, phạm vi A_w/X_w
(thêm Pupillometry: None, giữ nguyên các phạm vi mặc định) và báo cáo của ca (cho phần 'cited' của Gate 2 quan hệ).
Mục 'make' dựng báo cáo 31 ca của từng lượt; mục 'iw' chạy iw_arm.run() MỘT lần cho một lượt.

  supp_pupil_iw.py make            (dựng đầu vào các lượt)
  supp_pupil_iw.py iw <lượt>       (chạy Gate 3 IW cho một lượt; ghi ra reports/R6_SUPP_pupil_iw/dev/<lượt>/)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
OUT_ROOT = ROOT / "reports" / "R6_SUPP_pupil_iw" / "dev"
INPUTS = OUT_ROOT / "inputs"
G1 = ROOT / "reports" / "R6_P5_gate1_per_arm"
PILOT_S1 = ROOT / "reports" / "R6_P4_pilot_v2_live_20261201"
BASE = ROOT / "reports" / "R6_P5_baseline_k3"
# 13 lượt dev: S1a, S1, S2, S3 (r1 = pilot v2) và B0/B1/B2 r1–r3 (clinical_reports baseline)
RUNS = {"S1a": ("s", PILOT_S1 / "S1a"), "S1": ("s", PILOT_S1 / "S1"), "S2": ("s", PILOT_S1 / "S2"), "S3": ("s", PILOT_S1 / "S3"),
        **{f"{b}_{r}": ("b", BASE / b / r / f"clinical_reports_{b}_{r}.json") for b in ("B0", "B1", "B2") for r in ("r1", "r2", "r3")}}


def make_inputs():
    import hashlib
    from pipelines.xai.fas1b.r6.obs_g2fix import runrec as RR
    INPUTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm, (kind, src) in RUNS.items():
        if kind == "s":
            rec = RR.read_record(src)
            blobs = RR.BlobStore(src / "blobs")
            reps = {sid: json.loads(blobs.get_bytes(c["final"]["report_blob"]).decode("utf8"))
                    for sid, c in sorted(rec["cases"].items(), key=lambda kv: int(kv[0])) if c["final"]}
        else:
            reps = json.loads(src.read_text(encoding="utf8"))
        out = INPUTS / f"{arm}.json"
        out.write_text(json.dumps(reps, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf8")
        rows.append((arm, len(reps), hashlib.sha1(out.read_bytes()).hexdigest()))
    for arm, n, sha in rows:
        print(f"{arm}\t{n} ca\t{sha}")
    return rows


def run_iw(arm):
    import iw_arm as IW
    from pipelines.xai.fas1b.r6.evalharness_g2fix import gate1_pinned  # noqa: F401  (không dùng; giữ đường nạp như đã duyệt)
    reports = json.loads((INPUTS / f"{arm}.json").read_text(encoding="utf8"))
    src = IW.E.N.build()
    cases2 = {sid: ({**c, "report": reports[sid]} if sid in reports else c) for sid, c in src["cases"].items()}
    IW.E.N.build = lambda: {"cases": cases2}          # báo cáo của ca = báo cáo của lượt (cho cited/Gate 2 quan hệ)
    IW.REPORTS_PATH = INPUTS / f"{arm}.json"
    IW.ERASER_PATH = G1 / "gate2" / arm / "eraser_per_case.csv"
    IW.OUT_DIR = OUT_ROOT / arm / "iw"
    IW.SCOPE_AW = {**IW.SCOPE_AW, "Pupillometry": None}   # tham số phạm vi MỚI (chỉ thêm, trong tiến trình)
    IW.run()


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make_inputs()
    elif sys.argv[1] == "iw":
        run_iw(sys.argv[2])
    else:
        raise SystemExit("lệnh không hợp lệ")
