"""Controlled live LLM path for the P4 pilot (A4). Opt-in only.

Gate, both required, otherwise LiveCallBlocked is raised before any client object
exists and before any socket is opened:
  (a) the caller passes explicit_live=True (p4_run --live), and
  (b) coord/R6_G2_PASSED exists.
The API key is read only from environment variables and is never written to code,
logs, or the run record.

Endpoint, timeout, request fields and retry policy follow the frozen P4 runner;
the source lines are listed in pipelines/xai/fas1b/r6/g2fix_tests_dev2/PILOT_LLM_SOURCE_A4.json.
Import and gate checks do not touch the network.
"""
import os
import time
from pathlib import Path

from pipelines.xai.fas1b.r6.g2fix_contract.errors import LiveCallBlocked, TransportFailure

ROOT = Path(__file__).resolve().parents[6]
G2_FLAG = ROOT / "coord" / "R6_G2_PASSED"
MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
SYSTEM_PREFIX = "/no_think "
EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
BASE_URL = "https://integrate.api.nvidia.com/v1"
TIMEOUT_S = 330.0
TEMPERATURE = 0.0
MAX_HTTP_ATTEMPTS = 4
TRANSIENT = frozenset({"RateLimitError", "APITimeoutError", "APIConnectionError", "InternalServerError"})
KEY_VARS = ("GROQ_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY")


def read_api_key():
    for var in KEY_VARS:
        value = os.environ.get(var)
        if value:
            return value
    return None


def _make_client(api_key):
    """Only place that constructs the SDK client (tests patch this)."""
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=BASE_URL, timeout=TIMEOUT_S, max_retries=0)


def gate(explicit_live, flag_path=None):
    """Return the API key if both gate conditions hold; raise LiveCallBlocked otherwise."""
    if explicit_live is not True:
        raise LiveCallBlocked("live path not requested (--live)")
    flag = flag_path if flag_path is not None else G2_FLAG
    if not flag.exists():
        raise LiveCallBlocked("missing G2 flag: " + str(flag))
    key = read_api_key()
    if not key:
        raise LiveCallBlocked("no API key in environment")
    return key


def make_live_inner(explicit_live, *, sleep=time.sleep):
    """Return inner(system, user, max_tokens) with the same return keys as the fake path."""
    key = gate(explicit_live)
    state = {"client": None}

    def inner(system, user, max_tokens):
        if state["client"] is None:
            state["client"] = _make_client(key)
        for attempt in range(1, MAX_HTTP_ATTEMPTS + 1):
            t0 = time.time()
            try:
                r = state["client"].chat.completions.create(
                    model=MODEL, temperature=TEMPERATURE, max_tokens=max_tokens,
                    response_format={"type": "json_object"}, extra_body=EXTRA_BODY,
                    messages=[{"role": "system", "content": SYSTEM_PREFIX + system},
                              {"role": "user", "content": user}])
            except Exception as exc:
                name = type(exc).__name__
                if name in TRANSIENT and attempt < MAX_HTTP_ATTEMPTS:
                    sleep(min(2.0 ** attempt * 5, 60))
                    continue
                if name in TRANSIENT:
                    raise TransportFailure("Terminal transport failure", meta={
                        "http_attempts": attempt, "latency_s": time.time() - t0,
                        "transport_error": {"type": name, "message": "Terminal transport failure"},
                    }) from exc
                raise
            choice = r.choices[0]
            usage = getattr(r, "usage", None)
            return {
                "text": choice.message.content or "", "raw_bytes": None, "raw_origin": "sdk_text_utf8",
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "latency_s": time.time() - t0, "finish_reason": choice.finish_reason,
                "http_attempts": attempt, "model_returned": getattr(r, "model", None),
                "cached": False, "transport_error": None,
            }

    inner.is_fake = False
    return inner
