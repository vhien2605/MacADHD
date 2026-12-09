"""Run the unchanged v7 Reporter method on NEW Choi-only Board/evidence inputs.

This is a derived input run, NOT the pinned v7 release or its Gate result.
Usage from repo root:
    macadhd/.venv/bin/python -m macadhd.scripts.run_oneb_full_v7_derived \
      --packs macadhd/outputs/oneb_full_v7_20261206/packs_nemotron35.json \
      --out macadhd/outputs/oneb_full_v7_20261206/v7_nemotron35
"""

import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    assert not args.out.exists(), f"refuse to overwrite {args.out}"
    raw = args.packs.read_bytes()
    packs = json.loads(raw)
    assert set(packs) == set(os.getenv("ONEB_SUBJECTS", "03,18,30").split(","))
    os.environ.setdefault("MASADHD_FULL_COVERAGE", "1")
    os.environ.setdefault("MASADHD_ADHD_DIRECTION", "1")
    os.environ.setdefault("MASADHD_FULL_EVIDENCE", "1")
    # Pinned v7 evaluation uses feature-model ablations only; no network is
    # trained here. The reporter receives the new pack, including Choi phases.
    os.environ.setdefault("MASADHD_PUPIL_SEQ", "")
    if not any(os.environ.get(k) for k in ("GROQ_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY")):
        env_file = Path("macadhd/.env.bak")
        key = next((line.split("=", 1)[1].strip().strip("\"'") for line in env_file.read_text().splitlines()
                    if line.startswith(("key=", "key-nvidia="))), "")
        assert key, "NVIDIA key missing"
        os.environ["LLM_API_KEY"] = key

    from pipelines.xai.fas1b.r6.reporter_v7_repair.run import run_v7 as runner

    def load_new(ids):
        ids = list(ids)
        assert set(ids) == set(packs), "partial/cherry-picked case set"
        return {sid: packs[sid] for sid in ids}

    runner.load_cases = load_new
    summary = runner.run("S3", 1, args.out, sorted(packs), live=True)
    provenance = {
        "kind": "derived-v7-method-on-new-1b-choi-only-inputs",
        "not_official_pinned_v7_release": True,
        "packs_path": str(args.packs),
        "packs_sha256": hashlib.sha256(raw).hexdigest(),
        "method": "reporter_v7_repair S3, unchanged code; load_cases overridden for new packs",
        "gate_scores": "none; original 50-case v7 Gate scores do not apply",
        "summary": summary,
    }
    (args.out / "derived_inputs.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    print(json.dumps({k: summary[k] for k in ("n_cases", "status_counts", "source_counts")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
