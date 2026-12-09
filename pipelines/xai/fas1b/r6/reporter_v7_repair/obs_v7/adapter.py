"""Byte-preserving message adapter. No SDK, network or evaluator imports."""
import copy
import json
from pipelines.xai.fas1b.r6.g2fix_contract.canonical import sha1_bytes, sha1_text
from pipelines.xai.fas1b.r6.g2fix_contract.errors import LoopDetected, TransportFailure, LiveCallBlocked

META_KEYS = (
    "raw_bytes", "raw_origin", "parsed", "parse_status", "parse_error", "contract_status",
    "tokens_prompt", "tokens_completion", "latency_s", "finish_reason", "cached",
    "http_attempts", "model_returned", "transport_error", "adapter_cache_key",
    "raw_text_mismatch",
)


def parse_raw(raw):
    """Keep historical whole-JSON then first balanced parseable object algorithm."""
    if raw is None:
        return None, "no_response", {"type": "no_response", "message": "No response content"}
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None, "decode_error", {"type": "UnicodeDecodeError", "message": "Invalid UTF-8 message content"}
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        value = None
    else:
        if isinstance(value, dict):
            return value, "ok", None
        return None, "non_object", {"type": "non_object", "message": "JSON value is not an object"}
    start = text.find("{")
    while start >= 0:
        depth, quoted, escaped = 0, False, False
        for end in range(start, len(text)):
            ch = text[end]
            if quoted:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    quoted = False
                continue
            if ch == '"':
                quoted = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:end + 1])
                    except ValueError:
                        break
                    if isinstance(value, dict):
                        return value, "ok", None
                    break
        start = text.find("{", start + 1)
    return None, "invalid_json", {"type": "JSONDecodeError", "message": "No parseable JSON object"}


class Adapter:
    def __init__(self, observed_or_replay, model, is_fake=False):
        self.inner, self.model = observed_or_replay, model
        self.is_fake = is_fake is True
        self.last_meta = dict.fromkeys(META_KEYS)

    @property
    def available(self):
        return getattr(self.inner, "available", True)

    def reset_scope(self):
        self.last_meta = dict.fromkeys(META_KEYS)
        reset = getattr(self.inner, "reset_scope", None)
        if reset:
            reset()

    def record_blocked(self, attempt):
        self.last_meta = dict.fromkeys(META_KEYS)
        self.last_meta.update(raw_origin="no_response", http_attempts=0,
                              adapter_cache_key=attempt.get("adapter_cache_key"))
        hook = getattr(self.inner, "record_blocked", None)
        if hook:
            hook(copy.deepcopy(attempt))

    def complete_json(self, system, user, max_tokens):
        self.last_meta = dict.fromkeys(META_KEYS)
        try:
            outcome = self.inner.call(system, user, max_tokens)
        except TransportFailure as exc:
            outcome = dict(exc.meta or {})
            outcome.update(raw_bytes=None, text=None, raw_origin="no_response")
            outcome.setdefault("transport_error", {"type": type(exc).__name__, "message": str(exc)})
        # LoopDetected, LiveCallBlocked, unknown programming errors deliberately propagate.
        if not isinstance(outcome, dict):
            raise TypeError("Adapter outcome must be a dict")
        keys = {"text", "raw_bytes", "raw_origin", "transport_error", "prompt_tokens",
                "completion_tokens", "cached", "cache_key", "latency_s"}
        if not keys.intersection(outcome):
            if not self.is_fake:
                raise ValueError("Parsed-only outcomes are fake compatibility only")
            self.last_meta.update(raw_origin="synthetic_parsed", parsed=copy.deepcopy(outcome),
                                  parse_status="ok")
            return copy.deepcopy(outcome)
        for key in ("latency_s", "finish_reason", "cached", "http_attempts", "model_returned",
                    "transport_error"):
            self.last_meta[key] = copy.deepcopy(outcome.get(key))
        self.last_meta.update(
            tokens_prompt=outcome.get("prompt_tokens", outcome.get("tokens_prompt")),
            tokens_completion=outcome.get("completion_tokens", outcome.get("tokens_completion")),
            adapter_cache_key=outcome.get("cache_key", outcome.get("adapter_cache_key")))
        raw, text = outcome.get("raw_bytes"), outcome.get("text")
        if raw is not None and type(raw) is not bytes:
            raise TypeError("raw_bytes must be bytes or None")
        if text is not None and not isinstance(text, str):
            raise TypeError("text must be str or None")
        if raw is None and text is not None:
            raw, origin = text.encode("utf-8", errors="strict"), "sdk_text_utf8"
        else:
            origin = "provided_bytes" if raw is not None else "no_response"
            if raw is not None and outcome.get("raw_origin") == "sdk_text_utf8":
                origin = "sdk_text_utf8"
        mismatch = None
        if raw is not None and text is not None and raw != text.encode("utf-8", errors="strict"):
            mismatch = {"type": "raw_text_mismatch", "raw_sha1": sha1_bytes(raw),
                        "text_sha1": sha1_text(text)}
        # Replay has raw but need not recreate the conflicting text; the sealed
        # diagnostic is part of the recorded outcome, not newly inferred content.
        if getattr(self.inner, "is_replay", False):
            mismatch = copy.deepcopy(outcome.get("raw_text_mismatch"))
        parsed, status, error = parse_raw(raw)
        if status == "no_response" and self.last_meta["transport_error"]:
            error["message"] = self.last_meta["transport_error"].get("message", "No response content")
        self.last_meta.update(raw_bytes=raw, raw_origin=origin, parsed=parsed,
                              parse_status=status, parse_error=error, raw_text_mismatch=mismatch)
        return parsed
