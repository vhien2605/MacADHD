"""SDK boundary. Default denial is before client construction; injected clients are fake."""
import os
import time
from pipelines.xai.fas1b.r6.g2fix_contract.errors import LiveCallBlocked, TransportFailure


def run_config():
    # Explicit non-secret inventory, never blanket environment serialization.
    return {
        "model": os.environ.get("LLM_MODEL"),
        "max_tokens": os.environ.get("LLM_MAX_TOKENS"),
        "timeout_s": os.environ.get("LLM_TIMEOUT"),
        "max_retries": os.environ.get("LLM_MAX_RETRIES"),
    }


def make_inner(allow_live=False, client_factory=None):
    def inner(system, user, max_tokens):
        if client_factory is None:
            # This opt-in module does not acquire credentials or implicitly create
            # a live client. Live orchestration must provide an authorized factory.
            raise LiveCallBlocked("No authorized client factory; live execution is blocked")
        client = client_factory()
        started = time.monotonic()
        try:
            result = client.chat.completions.create(
                model=run_config()["model"] or "fake",
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                max_tokens=max_tokens)
        except (TimeoutError, ConnectionError) as exc:
            raise TransportFailure("Terminal transport failure", meta={
                "http_attempts": 1, "latency_s": time.monotonic() - started,
                "transport_error": {"type": type(exc).__name__, "message": "Terminal transport failure"},
            }) from exc
        choice = result.choices[0]
        usage = getattr(result, "usage", None)
        return {
            "text": choice.message.content, "raw_bytes": None, "raw_origin": "sdk_text_utf8",
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "latency_s": time.monotonic() - started, "finish_reason": choice.finish_reason,
            "http_attempts": 1, "model_returned": getattr(result, "model", None),
            "cached": False, "transport_error": None,
        }
    inner.is_fake = client_factory is not None and not allow_live
    return inner
