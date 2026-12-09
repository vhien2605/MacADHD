"""R6 v7 dev runner: same flow as p4_g2fix/cases.py run_cases, bound to reporter_v7 + obs_v7.

Only DEV split ids are accepted (split v3, 31 ids). Live calls need --live and the existing
coord/R6_G2_PASSED flag (checked by obs_v7.live_client.gate). The frozen p4_g2fix runner,
reporter_v6_g2fix and obs_g2fix are not modified or imported here.

  macadhd/.venv/bin/python -B -m pipelines.xai.fas1b.r6.reporter_v7_repair.run.run_v7 \
      --arm S3 --repeat 1 --out DIR --live
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from pipelines.xai.fas1b.r6.reporter_v7_repair.obs_v7 import adapter as _adapter
from pipelines.xai.fas1b.r6.reporter_v7_repair.obs_v7 import live_client as _live
from pipelines.xai.fas1b.r6.reporter_v7_repair.obs_v7 import runrec as _obs
from pipelines.xai.fas1b.r6.reporter_v7_repair.reporter_v7 import pipeline as _pipeline
from pipelines.xai.fas1b.r6.reporter_v7_repair.reporter_v7 import resources as _resources
from pipelines.xai.fas1b.r6.reporter_v7_repair.reporter_v7 import runrecord as _runrecord

ROOT = Path(__file__).resolve().parents[6]
R6 = ROOT / "pipelines/xai/fas1b/r6"
SPLIT_PATH = ROOT / "reports/R6_split_dev_heldout_v3_20261201.json"
SPLIT_SHA1 = "74362974e2771a762d40659e4a26f996c87a522b"
PACKS_PATH = R6 / "p4/packs_v51_4e1a97cf.json"
PACKS_SHA1 = "a583c3d9dfedefedd487b3bfd6cc27a4c0e28d21"
RELEASE_CONFIG = R6 / "reporter_v7_repair/release_v7.json"
RELEASE_CONFIG_SHA1 = R6 / "reporter_v7_repair/release_v7.sha1"
ARMS = ("S1a", "S1", "S2", "S3")
RUN_CONFIG = {"model": _live.MODEL, "system_prefix": _live.SYSTEM_PREFIX, "extra_body": _live.EXTRA_BODY}


def _sha1(data):
    return hashlib.sha1(data).hexdigest()


def _read_pinned(path, pin):
    raw = path.read_bytes()
    if _sha1(raw) != pin:
        raise _obs.RecordError("pinned input drift: " + path.name)
    return raw


def release_config():
    raw = RELEASE_CONFIG.read_bytes()
    if _sha1(raw) != RELEASE_CONFIG_SHA1.read_text(encoding="ascii").strip():
        raise _obs.RecordError("release config sha1 drift")
    return json.loads(raw)


def load_cases(ids):
    """DEV split only (split v3). Packs are the frozen v5.1 packs, pinned by sha1."""
    split = json.loads(_read_pinned(SPLIT_PATH, SPLIT_SHA1).decode("utf-8"))
    allowed = set(split["dev"])
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids):
        raise _obs.RecordError("case ids empty or duplicated")
    if any(cid not in allowed for cid in ids):
        raise _obs.RecordError("case id outside split dev")
    packs = json.loads(_read_pinned(PACKS_PATH, PACKS_SHA1).decode("utf-8"))
    cases = {}
    for cid in ids:
        if cid not in packs:
            raise _obs.MissingBlob("pack missing for case " + cid)
        item = packs[cid]
        cases[cid] = {"board": item["board"], "pack": item["pack"], "bucket": item["bucket"]}
    return cases


def dev_ids():
    split = json.loads(_read_pinned(SPLIT_PATH, SPLIT_SHA1).decode("utf-8"))
    return sorted(split["dev"])


def _aborted_final(name):
    return {
        "delivery_status": "code_error", "source": None,
        "code_errors": [{"rule_id": "RunAborted", "class": "run", "severity": "S0", "unit": "run",
                         "code": "", "evidence": "run aborted: " + name, "blocking": True,
                         "owner": "run"}],
        "per_claim_source": {}, "per_sentence_source": {}, "draft_provenance": [],
    }


def _seal_aborted(rec, out, arm, run_id, status, counts, exc):
    name = type(exc).__name__
    closed_open_case = False
    writer = getattr(rec, "_writer", None)
    try:
        if writer is not None and not writer.f.closed:
            if writer._case is not None:
                writer.case_end(_aborted_final(name), report=None)
                closed_open_case = True
            writer.close(extra={"status": "aborted", "error_type": name,
                                "open_case_closed_aborted": closed_open_case})
    except Exception:
        pass
    try:
        summary = {"run_id": run_id, "arm": arm, "status": "aborted", "error_type": name,
                   "open_case_closed_aborted": closed_open_case, "n_cases_done": len(status),
                   "llm_totals": counts, "per_case": status}
        (out / "p4_status.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    except Exception:
        pass


def run(arm, repeat, out, cases_ids, *, live):
    if arm not in ARMS:
        raise ValueError("arm")
    release = release_config()
    identity_ref = release["trusted_identity"]
    identity, spec, pins = _obs._identity(identity_ref)
    res = _resources.load_v51_constants()
    model = RUN_CONFIG["model"]
    env_model = os.environ.get("LLM_MODEL")
    if env_model not in (None, model):
        raise _obs.RecordError("LLM_MODEL must equal the pinned model when set")
    base_inner = _live.make_live_inner(live is True)
    cases = load_cases(cases_ids)
    run_id = f"{arm}_r{repeat}_{time.strftime('%Y%m%dT%H%M%S')}"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    counts = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def counting(system, user, max_tokens):
        outcome = base_inner(system, user, max_tokens)
        counts["calls"] += 1
        counts["prompt_tokens"] += outcome.get("prompt_tokens") or 0
        counts["completion_tokens"] += outcome.get("completion_tokens") or 0
        return outcome

    counting.is_fake = False
    obs = _obs.ObservedLLM(counting, out / "cache", model, RUN_CONFIG["system_prefix"],
                           RUN_CONFIG["extra_body"], run_salt=run_id)
    llm = _adapter.Adapter(obs, model, is_fake=False)
    cfg = _pipeline.Config(arm=arm, model=model, run_salt=run_id, seen_scope="case",
                           force_repeat_retry=False)
    resolved_max_tokens = spec.resolve_config(cfg)["max_tokens"]
    fields = dict(release["fields"])
    fields.update(
        run_id=run_id, started_at=time.strftime("%Y-%m-%dT%H:%M:%S"), arm=arm,
        repeat_index=repeat, split="dev", case_list_sha1=_sha1(",".join(cases).encode("utf-8")),
        model=model, run_salt=run_id, cache_dir=str(out / "cache"), max_tokens=resolved_max_tokens,
        max_tokens_source="spec-resolved", extra_body=RUN_CONFIG["extra_body"], seen_scope="case",
        force_repeat_retry=False)
    header = _obs.build_run_header(fields, trusted_identity=identity_ref,
                                   execution_kind="live", test_mode=False)
    payloads = {"identity": identity, "effective_spec": spec.effective, "dependency_manifest": pins}
    rec = _runrecord.RunRecorder(str(out), header=header, header_payloads=payloads)
    runner = _pipeline.CaseRunner(spec, res, cfg, llm, rec, seen_keys=None)
    reports, status = {}, {}

    try:
        for cid, item in cases.items():
            obs.reset_scope()
            r = runner.run(cid, item["board"], item["pack"])
            final = (r.get("record") or {}).get("final") or {}
            status[cid] = {"status": r["status"], "source": final.get("source"),
                           "code_errors": r.get("code_errors")}
            if r.get("report") is not None:
                reports[cid] = r["report"]
            print(json.dumps({"case": cid, **status[cid], "calls_total": counts["calls"]}), flush=True)
    except BaseException as exc:
        _seal_aborted(rec, out, arm, run_id, status, counts, exc)
        raise
    rec.close()
    (out / f"clinical_reports_{arm}_r{repeat}.json").write_text(
        json.dumps(dict(sorted(reports.items())), ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {"run_id": run_id, "arm": arm, "repeat": repeat, "n_cases": len(cases), "status": "completed",
               "max_tokens": resolved_max_tokens,
               "status_counts": {k: sum(v["status"] == k for v in status.values())
                                 for k in {v["status"] for v in status.values()}},
               "source_counts": {k: sum(v["source"] == k for v in status.values())
                                 for k in {v["source"] for v in status.values()}},
               "llm_totals": counts, "per_case": status}
    (out / "p4_status.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reporter_v7_repair.run.run_v7")
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args(argv)
    ids = a.cases if a.cases else dev_ids()
    summary = run(a.arm, a.repeat, a.out, ids, live=a.live)
    print(json.dumps({k: summary[k] for k in ("run_id", "n_cases", "status_counts", "source_counts", "llm_totals")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
