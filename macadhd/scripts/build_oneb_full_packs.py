"""Build v7-compatible evidence packs from a NEW Choi-only 1b trace.

Run from pipelines/pipeline1b_choi_only with the three full-explanation flags
set. This does not reuse the old v5.1 Board or its evidence pack.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipelines/pipeline1b_choi_only"))
from agents.reporter import evidence_pack
from agents.schemas import SpecialistReport
from scripts._bench import load_features
from sklearn.model_selection import StratifiedGroupKFold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cases = json.loads((args.trace / "cases.json").read_text())
    assert set(cases) == set(os.getenv("ONEB_SUBJECTS", "03,18,30").split(","))
    assert all(c["board_final_source"] == "llm" for c in cases.values())
    df, y, groups = load_features("data/processed/features_v2_nowisc.csv")
    packs = {}
    for bucket, (tr, te) in enumerate(
            StratifiedGroupKFold(5, shuffle=True, random_state=40).split(df.index.to_numpy(), y, groups), 1):
        train = df.iloc[tr]
        norms = train[train.group == "Ctrl"]
        for pos in te:
            sid = f"{int(df.loc[pos].subject):02d}"
            if sid not in cases:
                continue
            case = cases[sid]
            assert case["bucket"] == bucket and case["seed"] == 40
            specialists = [SpecialistReport(**r) for r in case["specialist_reports"]]
            pack = [e.model_dump() for e in evidence_pack(specialists, df.loc[pos], norms, train)]
            assert any(e.get("adhd_auc") is not None for e in pack), "ADHD_DIRECTION must be enabled"
            packs[sid] = {"board": case["board_final"], "pack": pack, "bucket": bucket}
    assert set(packs) == set(cases)
    # cờ kiểm ở mức cả run: một trẻ có thể không cần mục bổ sung nào (vd #16, #24) dù FULL_COVERAGE bật
    assert os.environ.get("MASADHD_FULL_COVERAGE") == "1", "FULL_COVERAGE must be enabled"
    assert len(packs) < 3 or any(e.get("added") for v in packs.values() for e in v["pack"]), "FULL_COVERAGE must be enabled"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(packs, ensure_ascii=False, indent=1))
    print("new Choi-only packs", {k: len(v["pack"]) for k, v in sorted(packs.items())})


if __name__ == "__main__":
    main()
