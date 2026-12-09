"""Regression: summary citations count as report coverage on pupil slides."""

import os
from pathlib import Path

from scripts import slide_case_pupil


def test_summary_pupil_evidence_is_not_called_missing():
    root = Path(__file__).resolve().parents[1] / "outputs/oneb_unified_20261206"
    env = {key: os.environ.get(key) for key in
           ("MASADHD_VIS_TRACE_ROOT", "MASADHD_VIS_TAG", "MASADHD_VIS_REPORT_NAME")}
    os.environ.update(MASADHD_VIS_TRACE_ROOT=str(root), MASADHD_VIS_TAG="gptoss",
                      MASADHD_VIS_REPORT_NAME="clinical_reports_oneb.json")
    old = Path.cwd()
    try:
        os.chdir(Path(__file__).resolve().parents[1])
        slide = slide_case_pupil.build(2, "CHECK")
        assert "Báo cáo không nhắc: phản ứng đồng tử lúc trả lời thất thường" not in slide
        assert "Báo cáo không nhắc: đồng tử lúc nghỉ to hơn" not in slide
        assert "pupil response varied more from turn to turn" in slide
    finally:
        os.chdir(old)
        for key, value in env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    test_summary_pupil_evidence_is_not_called_missing()
