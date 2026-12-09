"""Single exception identities. No Reporter/obs/evaluator import is permitted."""
from copy import deepcopy


class LoopDetected(RuntimeError):
    def __init__(self, cache_key, *, adapter_cache_key=None,
                 blocked_reason="duplicate_key", attempt=None):
        super().__init__(cache_key)
        self.cache_key = cache_key
        self.adapter_cache_key = adapter_cache_key
        self.blocked_reason = blocked_reason
        self.attempt = deepcopy(attempt)


class TransportFailure(RuntimeError):
    def __init__(self, message, *, meta=None):
        super().__init__(message)
        self.meta = deepcopy(meta) if meta is not None else {}


class LiveCallBlocked(RuntimeError):
    pass
