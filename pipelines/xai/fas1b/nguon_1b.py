"""Dựng nguồn C cho bộ chấm 1b: giá trị trẻ, trung vị đối chứng, khoảng p10–p90,
thứ hạng và hướng mô hình — tính lại từ bảng đặc trưng + fold + code Reporter.

KHÔNG đọc bất kỳ con số nào trong báo cáo. Mã E# chỉ là con trỏ id → feature, và
con trỏ được kiểm chéo với gói bằng chứng dựng lại: lệch feature, lệch giá trị trẻ,
lệch giá trị đối chứng hoặc lệch thứ hạng → loại ca khỏi phép chấm (ghi lý do).

Đây là kiểm việc TÁI DỰNG nguồn, không phải kiểm câu văn.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1] / "pipeline1b_choi_only"
if str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))

# Báo cáo v4 của 1b được sinh ở chế độ phủ đủ; hằng số đọc lúc import.
os.environ.setdefault("MASADHD_FULL_COVERAGE", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from agents.reporter import DIRECTION, evidence_pack, fmt_value, meaning_of  # noqa: E402
from agents.schemas import SpecialistReport  # noqa: E402
from scripts._bench import load_features  # noqa: E402

TRACE = PIPE / "outputs/exp_mas_trace/nemotron35_choi_shape"
FEATURES = PIPE / "data/processed/features_v2_nowisc.csv"


def _num(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(s))
    return float(m.group(0).replace(",", ".")) if m else None


def _rank(comparison: Optional[str]) -> Optional[tuple]:
    """'higher than 16 of 17 control children' -> ('higher', 16, 17)."""
    if not comparison:
        return None
    m = re.search(r"(higher|lower) than (\d+)\s*(?:of|/)\s*(\d+)", comparison)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3))
    m = re.search(r"(higher|lower) than all (\d+)", comparison)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(2))
    return None


def build(trace: Path = TRACE, features: Path = FEATURES) -> Dict[str, Any]:
    cases = json.loads((trace / "cases.json").read_text())
    reports = json.loads((__import__("pathlib").Path(__import__("os").environ.get("FAS1B_REPORTS", str(trace / "clinical_reports_nemotron_cov_v4.json")))).read_text())
    seed = json.loads((trace / "summary.json").read_text())["seed"]
    df, y, groups = load_features(str(features))

    out: Dict[str, Any] = {"seed": seed, "cases": {}, "excluded": {}}
    for b, (tr, te) in enumerate(
        StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(
            df.index.to_numpy(), y, groups
        ),
        1,
    ):
        train = df.iloc[tr]
        norms = train[train.group == "Ctrl"]
        for pos in te:
            sid = f"{int(df.loc[pos].subject):02d}"
            if sid not in cases or sid not in reports:
                continue
            case, report = cases[sid], reports[sid]
            if int(case.get("bucket", -1)) != b:
                out["excluded"][sid] = f"bucket {case.get('bucket')} ≠ {b}"
                continue
            row = df.loc[pos]
            pack = evidence_pack(
                [SpecialistReport(**s) for s in case["specialist_reports"]],
                row, norms, train,
            )
            table = [e for e in report.get("evidence", []) if isinstance(e, dict)]
            if [e.feature for e in pack] != [e.get("feature") for e in table]:
                out["excluded"][sid] = "thứ tự feature của gói dựng lại khác bảng báo cáo"
                continue
            bad = [
                a.id for a, t in zip(pack, table)
                if (a.child or None) != (t.get("child") or None)
                or (a.typical or None) != (t.get("typical") or None)
                or (a.comparison or None) != (t.get("comparison") or None)
            ]
            if bad:
                out["excluded"][sid] = f"lệch khi dựng lại: {bad}"
                continue

            C: Dict[str, Dict[str, Any]] = {}
            for e in pack:
                unit = meaning_of(e.feature)[1]
                ref = norms[e.feature].to_numpy(dtype=float) if e.feature in norms else np.array([])
                lo = hi = None
                if len(ref):
                    p10, _, p90 = np.nanpercentile(ref, [10, 50, 90])
                    lo, hi = fmt_value(p10, unit), fmt_value(p90, unit)
                C[e.id] = {
                    "feature": e.feature,
                    "child_str": e.child,
                    "typical_str": (e.typical or "").split(" (")[0] or None,
                    "child": _num(e.child),
                    "typical": _num((e.typical or "").split(" (")[0]),
                    "p10_str": lo,
                    "p90_str": hi,
                    "rank": _rank(e.comparison),
                    "points_to": e.points_to,
                    "link": e.link,
                    "strength": e.strength,
                    "phrases": DIRECTION.get(e.feature),
                }

            seq = []
            for s in case["specialist_reports"]:
                for p in s.get("seq_net_phases") or []:
                    seq.append({"phase": p.get("phase"), "share": p.get("share")})

            out["cases"][sid] = {
                "bucket": b,
                "report": report,
                "C": C,
                "seq": seq,
                "n_control": int(len(norms)),
            }
    return out
