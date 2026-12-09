"""Append-only byte-sealed records, whole-run verification and offline replay.

Checksums detect corruption, not malicious resealing. Release identity is always
supplied out-of-band; neither this module nor a record grants MARK or permission.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time
from pipelines.xai.fas1b.r6.g2fix_contract.canonical import canon_bytes, sha1_bytes, sha1_text, sha1_obj
from pipelines.xai.fas1b.r6.g2fix_contract.errors import LoopDetected
from pipelines.xai.fas1b.r6.g2fix_contract.provenance import validate_provenance
from .adapter import parse_raw

ROOT = Path(__file__).resolve().parents[6]
SCHEMA = "r6-g2fix-record-v1"
HASH = "r6-g2fix-json-v1"
CALL_FIELDS = ("cached", "tokens_prompt", "tokens_completion", "latency_s", "finish_reason",
               "prompt_sha1", "prompt_blob", "response_sha1", "response_blob", "cache_key", "max_tokens")
META = ("http_attempts", "model_returned", "transport_error", "raw_origin", "parse_status",
        "parse_error", "contract_status", "raw_text_mismatch")
DECISIONS = ("accept", "retry", "restore_best", "claim_fallback", "report_fallback",
             "loop_detected", "code_error", "repair_accept", "repair_reject")
_UNSET = object()


class RecordError(ValueError):
    pass


class MissingBlob(RecordError):
    pass


def _sha(value):
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{40}", value) is None:
        raise RecordError("Invalid SHA-1 reference")
    return value


def _json(data):
    try:
        value = json.loads(data)
        canon_bytes(value)
        return value
    except (ValueError, TypeError, UnicodeError) as exc:
        raise RecordError("Invalid strict JSON") from exc


def _project_path(path):
    if not isinstance(path, str) or Path(path).is_absolute():
        raise RecordError("Expected project-relative identity path")
    resolved = (ROOT / path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise RecordError("Identity path escape")
    return resolved


class BlobStore:
    def __init__(self, directory):
        # Construction and reads are non-mutating, including missing directories.
        self.d = Path(directory)

    def _path(self, sha):
        _sha(sha)
        path = self.d / sha
        if path.is_symlink() or not path.resolve().is_relative_to(self.d.resolve()):
            raise RecordError("Blob symlink/path escape")
        return path

    def get_bytes(self, sha):
        path = self._path(sha)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise RecordError("Blob is not a regular file")
                data = stream.read()
        except FileNotFoundError as exc:
            raise MissingBlob(sha) from exc
        except OSError as exc:
            raise RecordError("Cannot safely read blob") from exc
        if sha1_bytes(data) != sha:
            raise RecordError("Blob hash mismatch: " + sha)
        return data

    def put_bytes(self, data):
        if type(data) is not bytes:
            raise TypeError("Blob payload must be bytes")
        sha = sha1_bytes(data)
        path = self._path(sha)
        self.d.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400)
        except FileExistsError:
            if self.get_bytes(sha) != data:
                raise RecordError("Existing blob differs")
        else:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        return sha

    def put(self, text):
        if not isinstance(text, str):
            raise TypeError("Blob text must be str")
        return self.put_bytes(text.encode("utf-8", errors="strict"))

    def get(self, sha):
        return self.get_bytes(sha).decode("utf-8", errors="strict")


def _bind(store, mapping, stem, data):
    """Fill absent refs; a declared expected hash is never rewritten."""
    actual = sha1_bytes(data)
    for key in (stem + "_blob", stem + "_sha1"):
        if mapping.get(key) is not None and mapping[key] != actual:
            raise RecordError(key + " disagrees with supplied payload")
    store.put_bytes(data)
    mapping[stem + "_blob"] = mapping[stem + "_sha1"] = actual


def _audit(store, steps, states):
    if states is not None and not isinstance(states, dict):
        raise RecordError("audit_states must be ordinal mapping")
    ordinals = []
    for step in steps:
        ordinal = step.get("ordinal")
        if type(ordinal) is not int or ordinal < 0 or ordinal in ordinals:
            raise RecordError("Invalid/duplicate local audit ordinal")
        ordinals.append(ordinal)
        for key in ("name", "units_changed", "state_path", "reason", "before_kind", "after_kind", "status"):
            if key not in step:
                raise RecordError("Missing post_step key: " + key)
        if step["status"] == "skipped":
            if not step["reason"] or (states is not None and ordinal in states):
                raise RecordError("Skipped audit has states or no reason")
            for side in ("before", "after"):
                for suffix in ("_blob", "_sha1"):
                    key = side + suffix
                    if step.get(key) is not None:
                        raise RecordError("Skipped audit has refs")
                    step[key] = None
            continue
        if step["status"] != "executed":
            raise RecordError("Invalid audit status")
        pair = states.get(ordinal, _UNSET) if states is not None else _UNSET
        if states is not None and pair is _UNSET:
            raise RecordError("Missing audit ordinal")
        if pair is not _UNSET and (not isinstance(pair, dict) or set(pair) != {"before", "after"}):
            raise RecordError("Audit snapshot sides must be present")
        for side in ("before", "after"):
            kind = step[side + "_kind"]
            if kind not in ("json", "bytes"):
                raise RecordError("Invalid audit state domain")
            if pair is not _UNSET:
                value = pair[side]
                if kind == "bytes" and type(value) is not bytes:
                    raise RecordError("Byte audit requires bytes")
                data = value if kind == "bytes" else canon_bytes(value)
                _bind(store, step, side, data)
            else:
                sha = step.get(side + "_sha1")
                if sha is None or step.get(side + "_blob") != sha:
                    raise RecordError("Audit refs missing or disagree")
                data = store.get_bytes(sha)
                if kind == "json" and canon_bytes(_json(data)) != data:
                    raise RecordError("Noncanonical audit object")
    if states is not None and (any(type(k) is not int for k in states) or set(states) - set(ordinals)):
        raise RecordError("Unexpected audit ordinal")


def _identity(trust):
    if not isinstance(trust, dict) or set(trust) != {"path", "sha1"}:
        raise RecordError("Invalid trusted identity")
    path = Path(trust["path"])
    if not path.is_absolute():
        raise RecordError("Trusted identity must have absolute path")
    _sha(trust["sha1"])
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise MissingBlob("identity_required_artifact") from exc
    if sha1_bytes(raw) != trust["sha1"]:
        raise RecordError("Trusted identity hash mismatch")
    value = _json(raw)
    if set(value) != {"schema_version", "source_hashes", "spec", "dependency_pins"}:
        raise RecordError("Identity shape mismatch")
    if value["schema_version"] != "r6-g2fix-identity-v1" or not value["source_hashes"]:
        raise RecordError("Incomplete identity")
    for name, expected in value["source_hashes"].items():
        src = _project_path(name)
        if src == path.resolve():
            raise RecordError("Self-referential identity")
        try:
            data = src.read_bytes()
        except FileNotFoundError as exc:
            raise MissingBlob("source artifact: " + name) from exc
        if sha1_bytes(data) != _sha(expected):
            raise RecordError("Source identity drift: " + name)
    from pipelines.xai.fas1b.r6.reporter_v7_repair.reporter_v7.spec_loader import Spec
    info = value["spec"]
    if len(info["addenda"]) != 5 or len(info["fix_docs"]) != 3:
        raise RecordError("Spec identity closure incomplete")
    try:
        for entry in [info["base"], *info["addenda"], *info["fix_docs"]]:
            try:
                data = _project_path(entry["path"]).read_bytes()
            except FileNotFoundError as exc:
                raise MissingBlob("spec artifact: " + str(entry["path"])) from exc
            if sha1_bytes(data) != _sha(entry["sha1"]):
                raise RecordError("Spec/source document identity drift")
        spec = Spec(_project_path(info["base"]["path"]),
                    addenda=[_project_path(x["path"]) for x in info["addenda"]],
                    fix_docs=[_project_path(x["path"]) for x in info["fix_docs"]])
    except (KeyError, TypeError) as exc:
        raise RecordError("Spec identity shape invalid") from exc
    except MissingBlob:
        raise
    except ValueError as exc:
        raise RecordError("Spec identity invalid: " + str(exc)) from exc
    if spec.effective_sha1 != info["effective_sha1"]:
        raise RecordError("Effective spec identity mismatch")
    from pipelines.xai.fas1b.r6.evalharness_g2fix.pin_runtime import verify_pins
    pin = value["dependency_pins"]
    pinpath = _project_path(pin["path"])
    try:
        pinraw = pinpath.read_bytes()
    except FileNotFoundError as exc:
        raise MissingBlob("dependency artifact: " + str(pin["path"])) from exc
    if sha1_bytes(pinraw) != _sha(pin["sha1"]):
        raise RecordError("Dependency identity mismatch")
    verify_pins(pinpath)
    # Closure must contain actual opt-in source, not test-owned stand-ins.
    required = ("obs_v7/runrec.py", "obs_v7/adapter.py", "evalharness_g2fix/pin_runtime.py",
                "g2fix_contract/canonical.py", "g2fix_contract/errors.py",
                "g2fix_contract/provenance.py", "reporter_v7/pipeline.py",
                "reporter_v7/spec_loader.py")
    for suffix in required:
        if not any(p.endswith("/" + suffix) for p in value["source_hashes"]):
            raise RecordError("Identity source closure missing " + suffix)
    return value, spec, _json(pinraw)


def build_run_header(fields, *, trusted_identity, execution_kind, test_mode):
    if execution_kind not in ("synthetic", "live") or type(test_mode) is not bool:
        raise RecordError("Invalid execution/test label")
    header = copy.deepcopy(fields)
    header.update(schema_version=SCHEMA, hash_contract=HASH,
                  execution_kind=execution_kind, test_mode=test_mode)
    if trusted_identity is None:
        if not test_mode or execution_kind != "synthetic":
            raise RecordError("Schema-only header requires synthetic test_mode=True")
        header.setdefault("dependency_pins", {})
        header.setdefault("identity_sha1", None)
        header.setdefault("identity_blob", None)
        if "effective_spec_sha1" not in header:
            from pipelines.xai.fas1b.r6.reporter_v7_repair.reporter_v7.spec_loader import Spec
            spec = Spec(ROOT / "pipelines/xai/fas1b/r6/spec/reporter_spec_v6_draft5.json")
            header["effective_spec_sha1"] = spec.effective_sha1
            header.setdefault("source_hashes", spec.source_hashes)
        header.setdefault("effective_spec_blob", header["effective_spec_sha1"])
    else:
        identity, spec, pins = _identity(trusted_identity)
        fixed = dict(source_hashes=identity["source_hashes"],
                     identity_sha1=trusted_identity["sha1"], identity_blob=sha1_obj(identity),
                     effective_spec_sha1=spec.effective_sha1, effective_spec_blob=spec.effective_sha1,
                     dependency_pins={
                         "manifest_path": identity["dependency_pins"]["path"],
                         "manifest_sha1": identity["dependency_pins"]["sha1"],
                         "manifest_blob": sha1_obj(pins)})
        for key, value in fixed.items():
            if key in header and header[key] != value:
                raise RecordError("Header differs from trusted identity: " + key)
            header[key] = value
    return header


class RunRecorder:
    def __init__(self, run_dir, header, *, header_payloads=None):
        self.dir = Path(run_dir)
        self.path = self.dir / "run.jsonl"
        if self.path.exists():
            raise RecordError("run.jsonl already exists")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.blobs = BlobStore(self.dir / "blobs")
        h = copy.deepcopy(header)
        if not isinstance(h, dict):
            raise RecordError("Header must be an object")
        payloads = header_payloads or {}
        for name, ref in (("identity", "identity_blob"), ("effective_spec", "effective_spec_blob")):
            if payloads.get(name) is not None:
                actual = sha1_obj(payloads[name])
                if h.get(ref) != actual:
                    raise RecordError("Header payload mismatch: " + name)
                self.blobs.put_bytes(canon_bytes(payloads[name]))
        if payloads.get("dependency_manifest") is not None:
            actual = sha1_obj(payloads["dependency_manifest"])
            if h.get("dependency_pins", {}).get("manifest_blob") != actual:
                raise RecordError("Dependency header payload mismatch")
            self.blobs.put_bytes(canon_bytes(payloads["dependency_manifest"]))
        self.f = self.path.open("xb")
        self.header = h
        self._case = None
        self._cases = set()
        self._seq = self._attempt = self._events = 0
        self._seal = hashlib.sha1()
        self._models = set()
        self._emit("run_header", h)

    def _emit(self, event, fields):
        value = dict(fields, ev=event, type=event)
        raw = canon_bytes(value) + b"\n"
        self.f.write(raw)
        self.f.flush()
        os.fsync(self.f.fileno())
        if event != "run_end":
            self._seal.update(raw)
            self._events += 1
        return value

    def case_begin(self, case_id, pack_sha1, board_sha1, *, pack=None, board=None):
        if self._case is not None or case_id in self._cases or not isinstance(case_id, str):
            raise RecordError("Invalid/duplicate case begin")
        event = {"case_id": case_id, "pack_sha1": pack_sha1, "board_sha1": board_sha1}
        _bind(self.blobs, event, "pack", canon_bytes(pack))
        _bind(self.blobs, event, "board", canon_bytes(board))
        self._emit("case_begin", event)
        self._case, self._attempt = case_id, 0
        self._cases.add(case_id)

    def stage(self, prompt=None, response=None, *, raw_bytes=None, parsed=_UNSET,
              draft=_UNSET, audit_states=None, **stage_fields):
        if self._case is None:
            raise RecordError("Stage outside case")
        s = copy.deepcopy(stage_fields)
        s.update(case_id=self._case, seq=self._seq + 1)
        for name in (*CALL_FIELDS, *META, "parsed_blob", "parsed_sha1"):
            s.setdefault(name, None)
        for name in ("errors", "fixed_keys", "persist_keys", "new_keys", "post_steps"):
            s.setdefault(name, [])
        state = s.get("call_state")
        if state not in ("completed", "no_response", "blocked", "not_called"):
            raise RecordError("Missing/invalid call_state")
        attempt = s.get("attempt")
        if state != "not_called":
            if not isinstance(attempt, dict):
                raise RecordError("Attempt required")
            if attempt.get("index", self._attempt) != self._attempt:
                raise RecordError("Attempt index not sequential")
            attempt["index"] = self._attempt
            attempted_prompt = (attempt["system"] + "\n" + attempt["user"]).encode("utf-8")
            _bind(self.blobs, attempt, "prompt", attempted_prompt)
            if prompt is not None and prompt.encode("utf-8") != attempted_prompt:
                raise RecordError("Prompt differs from attempt")
        elif attempt is not None:
            raise RecordError("not_called has attempt")
        if state in ("completed", "no_response"):
            for key in ("prompt_sha1", "prompt_blob", "max_tokens", "cache_key"):
                if s.get(key) is not None and s[key] != attempt.get(key):
                    raise RecordError("Call fields differ from attempt")
                s[key] = attempt.get(key)
            if raw_bytes is None and response is not None:
                raw_bytes = response.encode("utf-8")  # text compatibility; never parsed serialization
            if state == "completed":
                if type(raw_bytes) is not bytes:
                    raise RecordError("Completed call requires original raw bytes")
                _bind(self.blobs, s, "response", raw_bytes)
            elif raw_bytes is not None or s["response_blob"] is not None:
                raise RecordError("no_response has response bytes")
            if parsed is _UNSET:
                parsed = parse_raw(raw_bytes)[0]
            _bind(self.blobs, s, "parsed", canon_bytes(parsed))
        else:
            for key in (*CALL_FIELDS, "parsed_blob", "parsed_sha1",
                        "parse_status", "parse_error", "contract_status"):
                if s.get(key) is not None:
                    raise RecordError("Non-call has call/parse fields: " + key)
            s["http_attempts"] = 0 if state == "blocked" else None
            s["raw_origin"] = "no_response" if state == "blocked" else None
            s["model_returned"] = None
        if draft is not _UNSET:
            _bind(self.blobs, s, "draft", canon_bytes(draft))
        elif s.get("draft_blob") is not None:
            self.blobs.get_bytes(s["draft_blob"])
        elif s.get("draft_sha1") is None:
            _bind(self.blobs, s, "draft", b"null")
        else:
            s["draft_blob"] = s["draft_sha1"]
            self.blobs.get_bytes(s["draft_blob"])
        _audit(self.blobs, s["post_steps"], audit_states)
        _validate_stage(s)
        self._emit("stage", s)
        self._seq += 1
        if state != "not_called":
            self._attempt += 1
        if s["model_returned"] is not None:
            self._models.add(s["model_returned"])
        return s

    def case_end(self, final, *, report=_UNSET, candidate_report=_UNSET):
        if self._case is None:
            raise RecordError("End outside case")
        f = copy.deepcopy(final)
        if report is not _UNSET:
            _bind(self.blobs, f, "report", canon_bytes(report))
        elif f.get("report_blob") is None:
            raise RecordError("Delivered report payload/ref missing")
        if candidate_report is not _UNSET and candidate_report is not None:
            _bind(self.blobs, f, "candidate_report", canon_bytes(candidate_report))
        else:
            f.setdefault("candidate_report_blob", None)
        self._emit("case_end", {"case_id": self._case, "final": f})
        self._case = None
        return f

    def close(self, extra=None):
        if self.f.closed:
            return
        if self._case is not None:
            raise RecordError("Cannot seal open case")
        footer = dict(extra or {})
        footer.update(events_sha1=self._seal.hexdigest(), n_events_before_end=self._events,
                      n_cases=len(self._cases), n_stages=self._seq,
                      models_returned=sorted(self._models), ended_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        self._emit("run_end", footer)
        self.f.close()
        self.path.chmod(0o400)


def _validate_stage(s):
    required = (*CALL_FIELDS, *META, "stage", "unit", "call_state", "attempt",
                "parsed_blob", "parsed_sha1", "draft_blob", "draft_sha1", "errors",
                "fixed_keys", "persist_keys", "new_keys", "decision", "decision_reason", "post_steps")
    if any(k not in s for k in required):
        raise RecordError("Stage required fields absent")
    if not re.fullmatch(r"(raw|post|fallback|final|retry_\d+|contract_repair_\d+|schema_repair_\d+|slot_repair_\d+)", s["stage"]):
        raise RecordError("Invalid stage")
    if s["decision"] not in DECISIONS:
        raise RecordError("Invalid decision")
    for e in s["errors"]:
        if any(k not in e for k in ("rule_id", "class", "severity", "unit", "code", "evidence")):
            raise RecordError("Error fields absent")
        if e["class"] not in ("F", "Fa", "Cv", "P", "V") or e["severity"] not in ("S0", "S1", "S2", "S3"):
            raise RecordError("Error enum invalid")
        if len(e["evidence"]) > 120:
            raise RecordError("Error evidence too long")


def _read_events(run_dir):
    try:
        data = (Path(run_dir) / "run.jsonl").read_bytes()
    except FileNotFoundError as exc:
        raise MissingBlob("run.jsonl") from exc
    if not data:
        raise RecordError("Empty JSONL")
    if not data.endswith(b"\n"):
        raise RecordError("Truncated JSONL")
    lines = data.splitlines(keepends=True)
    events = [_json(line) for line in lines]
    if any(not isinstance(e, dict) for e in events):
        raise RecordError("Event must be object")
    return lines, events


def read_record(run_dir):
    lines, events = _read_events(run_dir)
    if events[0].get("ev") != "run_header":
        raise RecordError("First event is not header")
    cases, current, end, seq = {}, None, None, 0
    for i, e in enumerate(events[1:], 1):
        kind, cid = e.get("ev"), e.get("case_id")
        if "type" in e and e["type"] != kind:
            raise RecordError("Event aliases disagree")
        if kind == "case_begin":
            if current is not None or cid in cases or not isinstance(cid, str):
                raise RecordError("Duplicate/interleaved case")
            current = cid
            cases[cid] = {"begin": e, "stages": [], "final": None}
        elif kind == "stage":
            if current is None or cid != current or e.get("seq") != seq + 1:
                raise RecordError("Orphan/out-of-order stage")
            seq += 1
            cases[cid]["stages"].append(e)
        elif kind == "case_end":
            if current is None or cid != current or cases[cid]["final"] is not None:
                raise RecordError("Duplicate/orphan case end")
            cases[cid]["final"] = e["final"]
            current = None
        elif kind == "run_end":
            if current is not None or end is not None or i != len(events) - 1:
                raise RecordError("Misplaced footer")
            end = e
        else:
            raise RecordError("Unknown event")
    return {"header": events[0], "cases": cases, "end": end, "n_events": len(events)}


def verify_record(run_dir, *, scope="release", trusted_identity=None):
    if scope not in ("schema", "release"):
        raise ValueError("Unknown verification scope")
    result = dict(status="CHƯA XÁC MINH", closed=False, n_cases=0, n_stages=0,
                  problems=[], missing_blobs=[], verification_scope=scope,
                  identity_verified=False, release_certified=False,
                  execution_kind=None, test_mode=None)
    problems, missing = result["problems"], result["missing_blobs"]
    try:
        rec = read_record(run_dir)
        lines, events = _read_events(run_dir)
    except MissingBlob as exc:
        missing.append(str(exc))
        return result
    except (RecordError, KeyError, TypeError, OSError) as exc:
        problems.append(str(exc))
        result["status"] = "LỖI"
        return result
    h, end = rec["header"], rec["end"]
    result.update(closed=end is not None, n_cases=len(rec["cases"]),
                  n_stages=sum(len(c["stages"]) for c in rec["cases"].values()),
                  execution_kind=h.get("execution_kind"), test_mode=h.get("test_mode"))
    if h.get("schema_version") != SCHEMA or h.get("hash_contract") != HASH:
        problems.append("unsupported_schema")
        return result
    bs = BlobStore(Path(run_dir) / "blobs")

    def checked(fn):
        try:
            return fn()
        except MissingBlob as exc:
            missing.append(str(exc))
        except (RecordError, ValueError, TypeError, KeyError, OSError, UnicodeError) as exc:
            problems.append(str(exc))
        return _UNSET

    def ref(obj, stem, required=True, json_object=False):
        sha, blob = obj.get(stem + "_sha1"), obj.get(stem + "_blob")
        if sha is None or blob is None:
            if required or sha != blob:
                raise RecordError("Required reference absent: " + stem)
            return None
        if sha != blob:
            raise RecordError("Hash/blob reference disagreement: " + stem)
        data = bs.get_bytes(blob)
        if json_object:
            value = _json(data)
            if canon_bytes(value) != data:
                raise RecordError("Object blob not canonical: " + stem)
            return value
        return data

    def header_check():
        for key in ("source_hashes", "effective_spec_sha1", "effective_spec_blob", "dependency_pins",
                    "execution_kind", "test_mode"):
            if key not in h:
                raise RecordError("Header required field absent: " + key)
        if h["execution_kind"] not in ("synthetic", "live") or type(h["test_mode"]) is not bool:
            raise RecordError("Header labels invalid")
        if h["test_mode"] and h["execution_kind"] != "synthetic":
            raise RecordError("Live run cannot be test_mode")
        _sha(h["effective_spec_sha1"])
        if h["effective_spec_blob"] != h["effective_spec_sha1"]:
            raise RecordError("Effective payload ref mismatch")
        payload = _json(bs.get_bytes(h["effective_spec_blob"]))
        if set(payload) != {"base", "addenda", "config_defaults", "decisions"}:
            raise RecordError("Effective spec payload shape invalid")
        if sha1_obj(payload) != h["effective_spec_sha1"]:
            raise RecordError("Effective spec payload hash mismatch")
        if len(payload["addenda"]) != 5:
            raise RecordError("Effective spec addenda incomplete")
        if not isinstance(h["source_hashes"], dict) or not h["source_hashes"]:
            raise RecordError("Source hashes empty")
        for sha in h["source_hashes"].values():
            _sha(sha)
        if not h["dependency_pins"] and not h["test_mode"]:
            raise RecordError("Empty dependency identity outside schema test_mode")
        pin = h["dependency_pins"]
        if pin:
            if set(pin) != {"manifest_path", "manifest_sha1", "manifest_blob"}:
                raise RecordError("Dependency refs invalid")
            _project_path(pin["manifest_path"])
            _sha(pin["manifest_sha1"])
            _json(bs.get_bytes(pin["manifest_blob"]))
        if h.get("identity_blob") is not None:
            _json(bs.get_bytes(h["identity_blob"]))
            _sha(h["identity_sha1"])
        return payload

    effective = checked(header_check)
    if end is None:
        missing.append("unclosed_run")
    else:
        def seal_check():
            if end.get("events_sha1") != sha1_bytes(b"".join(lines[:-1])):
                raise RecordError("JSONL seal mismatch")
            counts = dict(n_events_before_end=len(events) - 1,
                          n_cases=len(rec["cases"]), n_stages=result["n_stages"])
            for key, expected in counts.items():
                if type(end.get(key)) is not int or end[key] != expected:
                    raise RecordError("Footer count mismatch: " + key)
            models = sorted({s["model_returned"] for c in rec["cases"].values()
                             for s in c["stages"] if s.get("model_returned") is not None})
            if end.get("models_returned") != models:
                raise RecordError("Footer model inventory mismatch")
        checked(seal_check)
    for cid, case in rec["cases"].items():
        checked(lambda: ref(case["begin"], "board", json_object=True))
        checked(lambda: ref(case["begin"], "pack", json_object=True))
        if case["final"] is None:
            missing.append("unclosed_case:" + cid)
        attempt_index, domains = 0, {}
        for s in case["stages"]:
            def stage_check(s=s, index=attempt_index):
                _validate_stage(s)
                state, attempt = s["call_state"], s["attempt"]
                if state not in ("completed", "no_response", "blocked", "not_called"):
                    raise RecordError("Invalid call_state")
                if state == "not_called":
                    if attempt is not None:
                        raise RecordError("Non-call has attempt")
                else:
                    if not isinstance(attempt, dict) or type(attempt.get("index")) is not int or attempt["index"] != index:
                        raise RecordError("Attempt order/index mismatch")
                    for key in ("system", "user", "max_tokens", "cache_key", "adapter_cache_key", "blocked_reason"):
                        if key not in attempt:
                            raise RecordError("Attempt key absent: " + key)
                    expected = (attempt["system"] + "\n" + attempt["user"]).encode("utf-8")
                    if ref(attempt, "prompt") != expected:
                        raise RecordError("Attempt prompt bytes mismatch")
                if state in ("completed", "no_response"):
                    for key in ("prompt_blob", "prompt_sha1", "cache_key", "max_tokens"):
                        if s[key] != attempt[key]:
                            raise RecordError("Stage attempt disagreement: " + key)
                    ref(s, "prompt")
                    parsed = ref(s, "parsed", json_object=True)
                    if state == "completed":
                        raw = ref(s, "response")
                        if s["raw_origin"] not in ("sdk_text_utf8", "provided_bytes"):
                            raise RecordError("Completed call has non-original raw")
                        expected_parsed, parse_status, error = parse_raw(raw)
                        if parse_status != s["parse_status"] or parsed != expected_parsed:
                            raise RecordError("Raw/parsed outcome disagreement")
                        if (s["parse_error"] is None) != (parse_status == "ok"):
                            raise RecordError("Parse error presence disagreement")
                        mismatch = s["raw_text_mismatch"]
                        if mismatch is not None:
                            if set(mismatch) != {"type", "raw_sha1", "text_sha1"} or mismatch["type"] != "raw_text_mismatch":
                                raise RecordError("Raw mismatch diagnostic invalid")
                            if mismatch["raw_sha1"] != sha1_bytes(raw):
                                raise RecordError("Raw mismatch hash wrong")
                            _sha(mismatch["text_sha1"])
                    else:
                        if s["response_blob"] is not None or s["response_sha1"] is not None:
                            raise RecordError("no_response contains response ref")
                        if parsed is not None or s["raw_origin"] != "no_response" or s["parse_status"] != "no_response":
                            raise RecordError("no_response parse invalid")
                        if not isinstance(s["parse_error"], dict) or s["parse_error"].get("type") != "no_response":
                            raise RecordError("no_response diagnostic absent")
                else:
                    for key in (*CALL_FIELDS, "parse_status", "parse_error", "contract_status",
                                "parsed_blob", "parsed_sha1"):
                        if s[key] is not None:
                            raise RecordError("Non-call/blocked metadata not null: " + key)
                    if s["http_attempts"] != (0 if state == "blocked" else None):
                        raise RecordError("Non-call HTTP count invalid")
                    if s["raw_origin"] != ("no_response" if state == "blocked" else None):
                        raise RecordError("Non-call raw_origin invalid")
                    if state == "blocked" and s["decision"] != "loop_detected":
                        raise RecordError("Blocked decision invalid")
                    if s["model_returned"] is not None:
                        raise RecordError("Non-call model metadata leaked")
                ref(s, "draft", json_object=True)
            checked(stage_check)
            if s.get("attempt") is not None:
                attempt_index += 1
            def audit_check(s=s):
                _audit(bs, copy.deepcopy(s["post_steps"]), None)
                for step in s["post_steps"]:
                    if step["status"] != "executed":
                        continue
                    domain = step["state_path"]
                    if domain in domains and domains[domain] != step["before_sha1"]:
                        raise RecordError("Audit state-domain chain broken")
                    domains[domain] = step["after_sha1"]
            checked(audit_check)
        if case["final"] is not None:
            def final_check():
                f = case["final"]
                for key in ("delivery_status", "source", "code_errors", "per_claim_source",
                            "per_sentence_source", "draft_provenance", "candidate_report_blob"):
                    if key not in f:
                        raise RecordError("Final key missing: " + key)
                report = ref(f, "report", json_object=True)
                if f["delivery_status"] == "code_error":
                    if report is not None or f["source"] is not None or f["per_sentence_source"] or not f["code_errors"]:
                        raise RecordError("code_error masquerading as delivered")
                elif f["delivery_status"] == "ok":
                    if not isinstance(report, dict) or f["source"] not in ("llm", "llm+template_claims", "template_full"):
                        raise RecordError("Delivered report/source invalid")
                    if f["code_errors"]:
                        raise RecordError("ok has code_errors")
                    errors = validate_provenance(report, f["per_sentence_source"])
                    if errors:
                        raise RecordError("Delivered provenance invalid: " + str(errors))
                else:
                    raise RecordError("Delivery status invalid")
                if f.get("candidate_report_blob") is not None:
                    data = bs.get_bytes(f["candidate_report_blob"])
                    _json(data)
                for snapshot in f["draft_provenance"]:
                    draft = _json(bs.get_bytes(snapshot["draft_blob"]))
                    if validate_provenance(draft, snapshot["per_sentence_source"]):
                        raise RecordError("Draft provenance invalid")
            checked(final_check)
    if scope == "release":
        if trusted_identity is None:
            missing.append("identity_required")
        elif h.get("test_mode") is True:
            missing.append("test_mode_not_release")
        else:
            def release_check():
                identity, spec, pins = _identity(trusted_identity)
                if h.get("identity_sha1") != trusted_identity["sha1"]:
                    raise RecordError("Header trusted raw identity mismatch")
                if _json(bs.get_bytes(h["identity_blob"])) != identity:
                    raise RecordError("Identity blob differs from trusted artifact")
                if h["source_hashes"] != identity["source_hashes"]:
                    raise RecordError("Header source identity/closure differs")
                if effective is not _UNSET and (
                        effective != spec.effective or h["effective_spec_sha1"] != spec.effective_sha1):
                    raise RecordError("Effective spec not independently resolved")
                pin = h["dependency_pins"]
                if pin["manifest_path"] != identity["dependency_pins"]["path"] or pin["manifest_sha1"] != identity["dependency_pins"]["sha1"]:
                    raise RecordError("Header dependency identity differs")
                if _json(bs.get_bytes(pin["manifest_blob"])) != pins:
                    raise RecordError("Dependency blob differs from trust")
                defaults = spec.effective["config_defaults"]
                for key in ("max_tokens", "seen_scope", "force_repeat_retry"):
                    if h.get(key) != defaults[key]:
                        raise RecordError("Release config not effective spec: " + key)
                if h.get("test_override", False):
                    raise RecordError("Test override not release")
                result["identity_verified"] = True
            checked(release_check)
    result["status"] = "LỖI" if problems else "CHƯA XÁC MINH" if missing else "ĐẠT"
    return result


class ReplayLLM:
    available = True
    is_fake = True
    is_replay = True

    def __init__(self, run_dir):
        self.rec = read_record(run_dir)
        self.bs = BlobStore(Path(run_dir) / "blobs")
        self.case = None
        self.cursor = {}
        self._acknowledged = None

    def begin_case(self, cid):
        if cid not in self.rec["cases"]:
            raise RecordError("Unknown replay case")
        self.case, self._acknowledged = cid, None
        self.cursor[cid] = 0

    def reset_scope(self):
        # Adapter/CaseRunner resets guard scope, not the already-selected cursor.
        self._acknowledged = None

    def _calls(self):
        if self.case is None:
            raise RecordError("Replay case not selected")
        return [s for s in self.rec["cases"][self.case]["stages"] if s.get("attempt") is not None]

    def call(self, system, user, max_tokens, prompt_text=None):
        calls, i = self._calls(), self.cursor[self.case]
        if i >= len(calls):
            raise RecordError("Extra replay call")
        stage = calls[i]
        attempt = stage["attempt"]
        if (system, user, max_tokens) != (attempt["system"], attempt["user"], attempt["max_tokens"]):
            raise RecordError("Replay prompt/max_tokens mismatch")
        expected = (system + "\n" + user).encode("utf-8")
        if prompt_text is not None and prompt_text.encode("utf-8") != expected:
            raise RecordError("Replay prompt override mismatch")
        if self.bs.get_bytes(attempt["prompt_blob"]) != expected:
            raise RecordError("Recorded prompt changed")
        self.cursor[self.case] += 1
        self._acknowledged = None
        if stage["call_state"] == "blocked":
            self._acknowledged = copy.deepcopy(attempt)
            raise LoopDetected(attempt["cache_key"], adapter_cache_key=attempt["adapter_cache_key"],
                               blocked_reason=attempt["blocked_reason"], attempt=copy.deepcopy(attempt))
        raw = self.bs.get_bytes(stage["response_blob"]) if stage["response_blob"] is not None else None
        return {
            "raw_bytes": raw, "text": None, "raw_origin": stage["raw_origin"],
            "prompt_tokens": stage["tokens_prompt"], "completion_tokens": stage["tokens_completion"],
            **{k: copy.deepcopy(stage.get(k)) for k in (
                "latency_s", "finish_reason", "cached", "http_attempts", "model_returned",
                "transport_error", "raw_text_mismatch")},
            "cache_key": attempt["adapter_cache_key"],
        }

    def record_blocked(self, attempt):
        if self._acknowledged is not None and attempt == self._acknowledged:
            return
        calls, i = self._calls(), self.cursor[self.case]
        if i >= len(calls) or calls[i]["call_state"] != "blocked" or attempt != calls[i]["attempt"]:
            raise RecordError("Blocked replay attempt/index/content mismatch")
        self.cursor[self.case] += 1
        self._acknowledged = copy.deepcopy(attempt)

    def assert_consumed(self):
        if self.cursor.get(self.case, 0) != len(self._calls()):
            raise RecordError("Unused recorded attempts")


_TRACE_STAGE = ("stage", "unit", "call_state", "attempt", "raw_origin", "parse_status", "parse_error",
                "contract_status", "raw_text_mismatch", "prompt_sha1", "response_sha1", "parsed_sha1",
                "draft_sha1", "errors", "fixed_keys", "persist_keys", "new_keys", "decision",
                "decision_reason", "post_steps", "tokens_prompt", "tokens_completion", "cached",
                "latency_s", "finish_reason", "http_attempts", "model_returned", "transport_error")
_TRACE_FINAL = ("delivery_status", "report_sha1", "source", "per_claim_source",
                "per_sentence_source", "draft_provenance", "code_errors")


def semantic_trace(record):
    return {
        "stages": [{k: copy.deepcopy(s.get(k)) for k in _TRACE_STAGE} for s in record["stages"]],
        "final": {k: copy.deepcopy(record["final"].get(k)) for k in _TRACE_FINAL},
    }


def replay_case(run_dir, case_id, rebuild, *, scope="release", trusted_identity=None):
    if scope not in ("schema", "release"):
        raise ValueError("Unknown verification scope")
    verification = verify_record(run_dir, scope=scope, trusted_identity=trusted_identity)
    result = dict(case=case_id, status="CHƯA XÁC MINH", why=None, verification=verification,
                  report_sha1_recorded=None, report_sha1_replayed=None, calls_used=0,
                  calls_recorded=0, trace_equal=None,
                  **{k: verification[k] for k in ("verification_scope", "identity_verified",
                                                  "release_certified", "execution_kind", "test_mode")})
    if verification["status"] != "ĐẠT":
        result.update(status="LỆCH" if verification["status"] == "LỖI" else "CHƯA XÁC MINH",
                      why="preverify_failed:" + ";".join(map(str, verification["problems"] + verification["missing_blobs"])))
        return result
    seal = sha1_bytes((Path(run_dir) / "run.jsonl").read_bytes())
    try:
        rec = read_record(run_dir)
        case = rec["cases"][case_id]
        result["report_sha1_recorded"] = case["final"]["report_sha1"]
        llm = ReplayLLM(run_dir)
        llm.begin_case(case_id)
        result["calls_recorded"] = len(llm._calls())
        rebuilt = rebuild(case_id, llm)
        result["calls_used"] = llm.cursor[case_id]
        llm.assert_consumed()
        if not isinstance(rebuilt, dict) or any(k not in rebuilt for k in ("status", "report", "record", "code_errors")):
            raise RecordError("Rebuild must return complete CaseRunner envelope")
        result["report_sha1_replayed"] = sha1_obj(rebuilt["report"])
        if result["report_sha1_replayed"] != result["report_sha1_recorded"]:
            raise RecordError("Delivered report differs")
        if rebuilt["status"] != case["final"]["delivery_status"] or rebuilt["code_errors"] != case["final"]["code_errors"]:
            raise RecordError("Delivery status/code errors differ")
        expected = {"stages": case["stages"], "final": case["final"]}
        equal = canon_bytes(semantic_trace(rebuilt["record"])) == canon_bytes(semantic_trace(expected))
        result["trace_equal"] = equal
        if not equal:
            raise RecordError("Semantic trace differs")
        post = verify_record(run_dir, scope=scope, trusted_identity=trusted_identity)
        if post["status"] != "ĐẠT" or sha1_bytes((Path(run_dir) / "run.jsonl").read_bytes()) != seal:
            result["verification"] = post
            raise RecordError("Postverify failed or record changed during replay")
        result.update(status="TRÙNG", why=None)
    except Exception as exc:
        result.update(status="LỆCH", why="rebuild_error:" + type(exc).__name__ + ":" + str(exc))
    return result


def cache_key(model, system_prefix, system, user, extra_body, run_salt):
    # Historical adapter cache identity, deliberately not the Reporter's guard key.
    extra = canon_bytes(extra_body).decode("utf-8") if extra_body else ""
    return hashlib.sha256(
        f"{model}\n{system_prefix}\n{system}\n{user}\n{extra}\n{run_salt}".encode("utf-8")).hexdigest()[:24]


class ObservedLLM:
    def __init__(self, inner, cache_dir, model, system_prefix="", extra_body=None, run_salt="", resume=False):
        self.inner, self.cache_dir, self.model = inner, Path(cache_dir), model
        self.system_prefix, self.extra_body, self.run_salt = system_prefix, extra_body, run_salt
        self.resume, self.seen = resume, set()
        self.available = getattr(inner, "available", True)
        self.is_fake = getattr(inner, "is_fake", False) is True

    def reset_scope(self):
        self.seen.clear()

    def call(self, system, user, max_tokens):
        import base64
        key = cache_key(self.model, self.system_prefix, system, user, self.extra_body, self.run_salt)
        if key in self.seen:
            raise LoopDetected(key, adapter_cache_key=key)
        self.seen.add(key)
        path = self.cache_dir / (key + ".json")
        if self.resume and path.exists():
            stored = _json(path.read_bytes())
            if stored.get("max_tokens") != max_tokens:
                raise RecordError("Cached max_tokens differs")
            outcome = stored["outcome"]
            if stored.get("raw_b64") is not None:
                outcome["raw_bytes"] = base64.b64decode(stored["raw_b64"], validate=True)
            return dict(outcome, cache_key=key, cached=True)
        outcome = self.inner(system, user, max_tokens) if callable(self.inner) else self.inner.call(system, user, max_tokens)
        if not isinstance(outcome, dict):
            raise TypeError("Inner outcome must be dict")
        raw = outcome.get("raw_bytes")
        stored = copy.deepcopy(outcome)
        if raw is not None:
            if type(raw) is not bytes:
                raise TypeError("raw_bytes must be bytes")
            stored.pop("raw_bytes")
        payload = {"max_tokens": max_tokens, "outcome": stored,
                   "raw_b64": base64.b64encode(raw).decode("ascii") if raw is not None else None}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(canon_bytes(payload))
        return dict(outcome, cache_key=key, cached=False)
