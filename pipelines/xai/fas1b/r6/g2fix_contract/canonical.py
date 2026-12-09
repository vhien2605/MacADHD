"""r6-g2fix-json-v1: Python JSON serialization, not RFC8785."""
import hashlib
import json
import math

HASH_CONTRACT = "r6-g2fix-json-v1"


def _validate(value, active):
    kind = type(value)
    if value is None or kind in (str, bool, int):
        return
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        return
    if kind not in (dict, list):
        raise TypeError("only JSON-native values are supported")
    if id(value) in active:
        raise ValueError("cyclic JSON value")
    active.add(id(value))
    try:
        if kind is dict:
            for key, item in value.items():
                if type(key) is not str:
                    raise TypeError("JSON object keys must be strings")
                _validate(item, active)
        else:
            for item in value:
                _validate(item, active)
    finally:
        active.remove(id(value))


def canon_bytes(value):
    _validate(value, set())
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8", "strict")


def sha1_bytes(value):
    if type(value) is not bytes:
        raise TypeError("expected bytes")
    return hashlib.sha1(value).hexdigest()


def sha1_text(value):
    if type(value) is not str:
        raise TypeError("expected str")
    return sha1_bytes(value.encode("utf-8", "strict"))


def sha1_obj(value):
    return sha1_bytes(canon_bytes(value))
