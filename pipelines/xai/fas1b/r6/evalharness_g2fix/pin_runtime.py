"""Fail-closed import allowlist and isolated worker with parent attestation.

No data read on attest/load. Pins are immutable input artifacts, never learned at
scoring time. A clean process imports the historical mixed source graph by exact
module specs, not by hoping sys.path selects a compatible Reporter.
"""
import copy
import hashlib
import importlib
import importlib.abc
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[5]
DEFAULT_MANIFEST = Path(__file__).with_name("dependency_pins_v1.json")
_OWNED = {}
_FINGERPRINTS = {}


class PinError(RuntimeError):
    pass


def _rawsha(data):
    return hashlib.sha1(data).hexdigest()


def _path(relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise PinError("Pin origin must be project-relative")
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise PinError("Pin path escape")
    return path


def _read_manifest(path):
    path = Path(path or DEFAULT_MANIFEST)
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise PinError("Dependency manifest missing/invalid") from exc
    return path, raw, manifest


def verify_pins(pin_manifest=None, *, bindings=None):
    path, raw, m = _read_manifest(pin_manifest)
    for key in ("schema_version", "local_files", "external_distributions", "bindings", "python"):
        if key not in m:
            raise PinError("Manifest missing " + key)
    if m["schema_version"] != "r6-g2fix-dependency-v1":
        raise PinError("Unsupported dependency schema")
    if not m["local_files"] or not m["bindings"] or not m["external_distributions"]:
        raise PinError("Dependency closure/bindings/external inventory empty")
    required = {
        "agents.reporter": ("pipelines/pipeline1c/agents/reporter.py", "c67e7e1f67a04bfd704aa9e4bba372382f12d95f"),
        "agents.specialist": ("pipelines/pipeline1b_choi_only/agents/specialist.py", "be42c512231e87bf9937203d41d8c45949fa13eb"),
        "doc_1b": ("pipelines/xai/fas1b/doc_1b.py", "0326be895879f6a6925f3f044c97e49bcd40bdef"),
    }
    for name, (origin, sha) in required.items():
        if m["local_files"].get(name) != {"path": origin, "sha1": sha}:
            raise PinError("Required seed identity missing/drift: " + name)
    for name in ("agents", "agents.schemas", "agents.mechanism", "scripts", "scripts._bench",
                 "nguon_1b", "eraser_1b", "cham_1b", "ec_score", "iw_cov", "map_check"):
        if name not in m["local_files"]:
            raise PinError("Local dependency closure incomplete: " + name)
    for name, entry in m["local_files"].items():
        try:
            data = _path(entry["path"]).read_bytes()
        except OSError as exc:
            raise PinError("Local pin unavailable: " + name) from exc
        if _rawsha(data) != entry["sha1"]:
            raise PinError("Local source hash drift: " + name)
    py = m["python"]
    if py.get("version") != platform.python_version() or Path(py.get("executable", "")).absolute() != Path(sys.executable).absolute():
        raise PinError("Python executable/version differs from declared runtime")
    for name, entry in m["external_distributions"].items():
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise PinError("External dependency unavailable: " + name) from exc
        if dist.version != entry["version"]:
            raise PinError("External dependency version drift: " + name)
        if str(Path(dist.locate_file("")).resolve()) != entry["origin"]:
            raise PinError("External dependency origin drift: " + name)
        metadata = dist.read_text("METADATA")
        if metadata is None or _rawsha(metadata.encode("utf-8")) != entry.get("metadata_sha1"):
            raise PinError("External dependency metadata drift: " + name)
    if bindings is not None and bindings != m["bindings"]:
        raise PinError("Claimed binding graph differs from pin manifest")
    return {"status": "ok", "manifest_sha1": _rawsha(raw), "files": copy.deepcopy(m["local_files"]),
            "bindings": copy.deepcopy(m["bindings"]), "external": copy.deepcopy(m["external_distributions"])}


def _fingerprint(module):
    """Remember exports only after first controlled, pin-verified execution."""
    result = {}
    for key, value in module.__dict__.items():
        if key.startswith("__"):
            continue
        if isinstance(value, types.FunctionType) and value.__module__ == module.__name__:
            result[key] = ("function", value, value.__code__)
        elif isinstance(value, (str, int, float, bool, list, tuple, dict, set, frozenset)):
            result[key] = ("value", repr(value))
        elif isinstance(value, type) and value.__module__ == module.__name__:
            result[key] = ("class", value)
    return result


def _check_objects(m):
    for name, entry in m["local_files"].items():
        module = sys.modules.get(name)
        if module is None:
            continue
        if name not in _OWNED or module is not _OWNED[name]:
            raise PinError("Contaminated/preloaded namespace: " + name)
        if Path(getattr(module, "__file__", "")).resolve() != _path(entry["path"]):
            raise PinError("Wrong module origin: " + name)
        previous = _FINGERPRINTS.get(name)
        if previous is not None and _fingerprint(module) != previous:
            raise PinError("Provider exports monkeypatched: " + name)
    for consumer, symbols in m["bindings"].items():
        module = sys.modules.get(consumer)
        if module is None:
            raise PinError("Binding consumer missing: " + consumer)
        for symbol, provider in symbols.items():
            provider_name, provider_symbol = provider.split(":", 1)
            source = sys.modules.get(provider_name)
            if source is None:
                raise PinError("Binding provider missing: " + provider_name)
            expected = source if provider_symbol == "__module__" else getattr(source, provider_symbol, _ABSENT)
            if expected is _ABSENT or getattr(module, symbol, _ABSENT) is not expected:
                raise PinError("Binding identity mismatch: " + consumer + "." + symbol)


_ABSENT = object()


class _PinnedFinder(importlib.abc.MetaPathFinder):
    def __init__(self, entries):
        self.entries = entries

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.entries:
            src = _path(self.entries[fullname]["path"])
            if _rawsha(src.read_bytes()) != self.entries[fullname]["sha1"]:
                raise PinError("Import-time pin drift: " + fullname)
            package = src.name == "__init__.py"
            spec = importlib.util.spec_from_file_location(
                fullname, src, submodule_search_locations=[str(src.parent)] if package else None)
            loader = spec.loader
            original_exec = loader.exec_module

            def execute(module):
                # Mark the object that importlib inserted, before circular edges.
                _OWNED[fullname] = module
                original_exec(module)
            loader.exec_module = execute
            return spec
        # No undeclared local direct/transitive/dynamic import may pass through.
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        origin = getattr(spec, "origin", None)
        if origin and origin not in ("built-in", "frozen"):
            resolved = Path(origin).resolve()
            if resolved.is_relative_to(ROOT) and not resolved.is_relative_to(ROOT / "macadhd/.venv"):
                if not fullname.startswith("pipelines.xai.fas1b.r6."):
                    raise PinError("Undeclared project dependency: " + fullname)
        return None


def load_modules(reports, pack_sha="c67e7e1f", *, pin_manifest=None):
    if pack_sha != "c67e7e1f":
        raise PinError("Only frozen Reporter C is enabled")
    verify_pins(pin_manifest)
    _, _, m = _read_manifest(pin_manifest)
    # Refuse all affected caller namespaces before creating/replacing anything.
    for name in m["local_files"]:
        if name in sys.modules and sys.modules[name] is not _OWNED.get(name):
            raise PinError("Contaminated namespace: " + name)
    for key, expected in m.get("environment", {}).items():
        if key in os.environ and os.environ[key] != expected:
            raise PinError("Scientific environment differs: " + key)
        os.environ.setdefault(key, expected)
    finder = _PinnedFinder(m["local_files"])
    sys.meta_path.insert(0, finder)
    try:
        for name in m["local_files"]:
            importlib.import_module(name)
        for name in m["local_files"]:
            _FINGERPRINTS.setdefault(name, _fingerprint(_OWNED[name]))
        _check_objects(m)
        # Inventory every actual project module imported by the graph; pinned
        # evaluator source must not smuggle additional modules through sys.path.
        allowed = {_path(x["path"]) for x in m["local_files"].values()}
        # The runner's own entrypoint may appear as __main__/__mp_main__ alias.
        entrypoint = Path(__file__).resolve()
        for name, module in list(sys.modules.items()):
            origin = getattr(module, "__file__", None)
            if not origin:
                continue
            path = Path(origin).resolve()
            if (path.is_relative_to(ROOT / "pipelines/pipeline1b_choi_only")
                    or path.is_relative_to(ROOT / "pipelines/pipeline1c")
                    or path.is_relative_to(ROOT / "pipelines/xai/fas1b")):
                if (path not in allowed and path != entrypoint
                        and name not in ("__main__", "__mp_main__")
                        and not name.startswith("pipelines.")):
                    raise PinError("Imported local file outside declared closure: " + name)
        verify_pins(pin_manifest)
    finally:
        sys.meta_path.remove(finder)
    return sys.modules["doc_1b"], sys.modules["nguon_1b"]


def _worker(request, pin_manifest):
    # No reports/dataset need be present for attest.
    D, N = load_modules(None, pin_manifest=pin_manifest)
    att = verify_pins(pin_manifest)
    _, _, m = _read_manifest(pin_manifest)
    _check_objects(m)
    if request.get("operation") == "attest":
        result = None
    elif request.get("operation") == "extract":
        from .attribution import extract_facts_with_trace
        result = extract_facts_with_trace(request["report"], request["C"], request.get("seq", []), D=D)
    else:
        # Scoring is never implicitly initiated by an unknown operation.
        raise PinError("Unsupported explicit offline operation")
    _check_objects(m)
    verify_pins(pin_manifest)
    return {"status": "ok", "attestation": {k: att[k] for k in
            ("manifest_sha1", "files", "bindings", "external")}, "result": result}


def run_isolated(request, *, pin_manifest=None, transport=None):
    try:
        att = verify_pins(pin_manifest)
    except Exception as exc:
        return {"status": "pin_error", "reason": "pins_invalid", "problems": [str(exc)]}
    path = str(Path(pin_manifest or DEFAULT_MANIFEST).absolute())
    if transport is not None:
        try:
            response = transport(copy.deepcopy(request), pin_manifest=path)
        except Exception:
            return {"status": "pin_error", "reason": "transport_error", "problems": ["Worker transport failed"]}
    else:
        env = {key: value for key, value in os.environ.items() if key in
               ("PATH", "HOME", "LANG", "LC_ALL", "TZ", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "MASADHD_FULL_COVERAGE", "MASADHD_PUPIL_SEQ")}
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-m", __name__, "--worker", path],
                input=json.dumps(request), capture_output=True, text=True, cwd=ROOT, env=env, timeout=180)
            response = json.loads(proc.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return {"status": "pin_error", "reason": "transport_error", "problems": ["Worker did not return JSON envelope"]}
    if not isinstance(response, dict):
        return {"status": "pin_error", "reason": "malformed_response", "problems": ["Worker envelope must be object"]}
    if response.get("status") == "pin_error":
        return {"status": "pin_error", "reason": "worker_rejected", "problems": ["Worker rejected operation"]}
    expected = {k: att[k] for k in ("manifest_sha1", "files", "bindings", "external")}
    if response.get("status") != "ok" or response.get("attestation") != expected:
        return {"status": "pin_error", "reason": "attestation_mismatch",
                "problems": ["Worker identity maps differ from parent verified manifest"]}
    return {"status": "ok", "attestation": expected, "result": response.get("result")}


if __name__ == "__main__":
    try:
        if len(sys.argv) != 3 or sys.argv[1] != "--worker":
            raise PinError("Worker invocation invalid")
        print(json.dumps(_worker(json.load(sys.stdin), sys.argv[2]), ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"status": "pin_error", "reason": type(exc).__name__,
                          "problems": [str(exc)]}, ensure_ascii=False))
