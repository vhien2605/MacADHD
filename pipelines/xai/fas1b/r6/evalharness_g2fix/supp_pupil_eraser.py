"""Gate 2 theo lượt cho addendum R6_SUPP (dev 31 ca): chạy eraser_1b ĐÓNG BĂNG (median_ctrl, seed 40, 100 lần) với
báo cáo CỦA LƯỢT. Không sửa eraser_1b.py: chỉ thay N.build trong tiến trình (báo cáo của ca = báo cáo của lượt).
  supp_pupil_eraser.py <lượt>   -> reports/R6_SUPP_pupil_iw/dev/<lượt>/eraser/
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE.parents[1]))  # fas1b: eraser_1b
OUT_ROOT = ROOT / "reports" / "R6_SUPP_pupil_iw" / "dev"


def run_eraser(arm):
    import eraser_1b as E
    reports = json.loads((OUT_ROOT / "inputs" / f"{arm}.json").read_text(encoding="utf8"))
    src = E.N.build()
    cases2 = {sid: ({**c, "report": reports[sid]} if sid in reports else c) for sid, c in src["cases"].items()}
    E.N.build = lambda: {"cases": cases2}
    out = OUT_ROOT / arm / "eraser"
    out.mkdir(parents=True, exist_ok=True)
    s = E.run(reps=100, seed=40, out_dir=out)
    return {"arm": arm, "status": s["status"], "n_cases": s["coverage"]["n_cases"],
            "pupil_comp_mean": s["by_agent"]["Pupillometry"]["comp_cited"]["mean"]}


if __name__ == "__main__":
    print(json.dumps(run_eraser(sys.argv[1]), ensure_ascii=False))
