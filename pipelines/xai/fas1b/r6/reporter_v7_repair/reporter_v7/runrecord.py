"""Thin Reporter recorder: CaseRunner record -> obs_g2fix append-only writer.

The Reporter owns no persistence format. It forwards the case record, the
per-stage raw/parsed/draft/audit payloads and the delivered report to the one
production writer. A thin recorder never rewrites expected hashes to match a
payload; a mismatch is a hard RecordError.

``header=None`` is accepted for development/schema fixtures. Construction of
the underlying writer is deferred until ``bind_context`` so the phase labels
(``test_mode``/``test_override``) come from the actual spec/config, not from a
guess made before the runner exists.
"""
import copy
import time
from pathlib import Path

from pipelines.xai.fas1b.r6.g2fix_contract.canonical import canon_bytes
from pipelines.xai.fas1b.r6.reporter_v7_repair.obs_v7 import runrec as _obs

RecordError = _obs.RecordError


def _prompt(attempt):
    if not isinstance(attempt, dict):
        return None
    return attempt["system"] + "\n" + attempt["user"]


class RunRecorder:
    def __init__(self, run_dir, header, *, header_payloads=None):
        self.dir = Path(run_dir)
        self._header = copy.deepcopy(header)
        self._payloads = copy.deepcopy(header_payloads)
        self._writer = None
        if header is not None:
            # Explicit header: validate refs/payloads and create run.jsonl now.
            self._writer = _obs.RunRecorder(self.dir, self._header,
                                            header_payloads=self._payloads)

    def bind_context(self, spec, cfg, llm):
        # Kept for the CaseRunner seam; the thin recorder does not inspect the
        # LLM. Only build the deferred schema header when none was supplied.
        if self._writer is not None:
            return
        defaults = spec.effective["config_defaults"]
        fields = dict(
            run_id="thin-" + time.strftime("%Y%m%dT%H%M%S"),
            started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            model=getattr(cfg, "model", ""),
            run_salt=getattr(cfg, "run_salt", ""),
            extra_body=getattr(cfg, "extra_body", ""),
            arm=getattr(cfg, "arm", "S3"),
            max_tokens=defaults["max_tokens"],
            seen_scope=defaults["seen_scope"],
            force_repeat_retry=bool(getattr(cfg, "force_repeat_retry", False)),
            test_override=bool(getattr(cfg, "test_override", False)),
            spec_sha1=spec.sha1,
            source_hashes=copy.deepcopy(spec.source_hashes),
        )
        header = _obs.build_run_header(fields, trusted_identity=None,
                                       execution_kind="synthetic", test_mode=True)
        payloads = {"identity": None,
                    "effective_spec": copy.deepcopy(spec.effective),
                    "dependency_manifest": None}
        self._header, self._payloads = header, payloads
        self._writer = _obs.RunRecorder(self.dir, header, header_payloads=payloads)

    def write(self, record):
        if self._writer is None:
            raise RecordError("RunRecorder requires a bound context before write")
        writer = self._writer
        payloads = record.get("_payloads") or {}
        stages = record["stages"]
        stage_payloads = payloads.get("stages") or []
        if len(stages) != len(stage_payloads):
            raise RecordError("Stage/payload count mismatch")
        writer.case_begin(record["case_id"], record["pack_sha1"], record["board_sha1"],
                          pack=payloads.get("pack"), board=payloads.get("board"))
        for stage, payload in zip(stages, stage_payloads):
            fields = copy.deepcopy(stage)
            fields.pop("case_id", None)
            fields.pop("seq", None)
            attempt = fields.get("attempt")
            raw = payload.get("raw_bytes")
            if (raw is None and fields.get("call_state") == "completed"
                    and fields.get("raw_origin") == "synthetic_parsed"
                    and payload.get("parsed") is not None):
                # Compatibility-only legacy dict fake: persist a canonical
                # synthetic byte image so the schema writer can seal it. The
                # ``synthetic_parsed`` origin keeps it out of raw certification.
                raw = canon_bytes(payload["parsed"])
            writer.stage(prompt=_prompt(attempt),
                         raw_bytes=raw,
                         parsed=payload.get("parsed"),
                         draft=payload.get("draft"),
                         audit_states=copy.deepcopy(payload.get("audit_states")),
                         **fields)
        writer.case_end(copy.deepcopy(record["final"]),
                        report=payloads.get("report"),
                        candidate_report=payloads.get("candidate_report"))
        return record

    def close(self, *, lock=False):
        # ``lock`` is a historical caller hint (obs writer already seals 0400).
        if self._writer is not None:
            self._writer.close()
