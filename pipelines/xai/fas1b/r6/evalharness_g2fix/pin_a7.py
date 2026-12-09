"""R6-P6 B3b (dev1, A7): nạp closure ghim trên CÂY MACADHD.

Dùng lại cơ chế của pin_runtime (finder có ghim sha, fingerprint, kiểm binding, chống nhiễm namespace)
nhưng kiểm manifest A7 `dependency_pins_A7_macadhd.json` thay vì manifest v1. pin_runtime.py KHÔNG bị sửa
(identity A1–A6 giữ nguyên). Không dùng pipelines/pipeline1b_choi_only làm closure.
"""
import hashlib, importlib, json, os, platform, sys
from pathlib import Path
from pipelines.xai.fas1b.r6.evalharness_g2fix import pin_runtime as P

ROOT = P.ROOT
DEFAULT = Path(__file__).with_name("dependency_pins_A7_macadhd.json")
SCHEMA = "r6-g2fix-dependency-v1"
_ALLOWED_TREES = ("macadhd/agents", "macadhd/scripts", "pipelines/pipeline1c", "pipelines/pipeline1b_choi_only",
                  "pipelines/xai/fas1b")


def verify(manifest=None):
    path = Path(manifest or DEFAULT); raw = path.read_bytes(); m = json.loads(raw)
    for key in ("schema_version", "local_files", "external_distributions", "bindings", "python"):
        if key not in m:
            raise P.PinError("Manifest missing " + key)
    if m["schema_version"] != SCHEMA:
        raise P.PinError("Unsupported dependency schema")
    if not m["local_files"] or not m["external_distributions"]:
        raise P.PinError("Dependency closure/external inventory empty")
    for name, e in m["local_files"].items():
        if P._rawsha(P._path(e["path"]).read_bytes()) != e["sha1"]:
            raise P.PinError("Local source hash drift: " + name)
    py = m["python"]
    if py.get("version") != platform.python_version() or Path(py.get("executable", "")).absolute() != Path(sys.executable).absolute():
        raise P.PinError("Python executable/version differs from declared runtime")
    import importlib.metadata as IM
    for name, e in m["external_distributions"].items():
        try:
            dist = IM.distribution(name)
        except IM.PackageNotFoundError as exc:
            raise P.PinError("External dependency unavailable: " + name) from exc
        if dist.version != e["version"] or str(Path(dist.locate_file("")).resolve()) != e["origin"]:
            raise P.PinError("External dependency drift: " + name)
        md = dist.read_text("METADATA")
        if md is None or P._rawsha(md.encode("utf-8")) != e.get("metadata_sha1"):
            raise P.PinError("External dependency metadata drift: " + name)
    return m, P._rawsha(raw)


GATE1_IMPORTS = ("agents", "agents.schemas", "agents.mechanism", "agents.specialist", "agents.reporter",
                 "scripts", "scripts._bench", "doc_1b", "nguon_1b")


def load_modules(reports, *, manifest=None, names=GATE1_IMPORTS):
    """Nạp doc_1b, nguon_1b và phần closure cần cho Gate 1 theo manifest A7. Trả (doc_1b, nguon_1b).
    Không nạp eraser_1b: module đó đặt MASADHD_PUPIL_SEQ="" khi import, làm đổi gói đặc trưng (đã kiểm: 32/50 ca lệch)."""
    os.environ["FAS1B_REPORTS"] = str(reports)
    m, _ = verify(manifest)
    for key, e in m.get("data_pins", {}).items():
        if P._rawsha((ROOT / e["path"]).read_bytes()) != e["sha1"]:
            raise P.PinError("Data pin drift: " + key)
        if key in os.environ and os.environ[key] != str(ROOT / e["path"]):
            raise P.PinError("Scientific environment differs: " + key)
        os.environ.setdefault(key, str(ROOT / e["path"]))
    for name in m["local_files"]:
        if name in sys.modules and sys.modules[name] is not P._OWNED.get(name):
            raise P.PinError("Contaminated namespace: " + name)
    for key, expected in m.get("environment", {}).items():
        if key in os.environ and os.environ[key] != expected:
            raise P.PinError("Scientific environment differs: " + key)
        os.environ.setdefault(key, expected)
    finder = P._PinnedFinder(m["local_files"])
    sys.meta_path.insert(0, finder)
    try:
        for name in names:
            importlib.import_module(name)
        for name in names:
            P._FINGERPRINTS.setdefault(name, P._fingerprint(P._OWNED[name]))
        sub = {**m, "bindings": {c: v for c, v in m["bindings"].items() if c in names}}
        P._check_objects(sub)
        allowed = {P._path(x["path"]) for x in m["local_files"].values()}
        for name, module in list(sys.modules.items()):
            origin = getattr(module, "__file__", None)
            if not origin or name.startswith("pipelines.") or name in ("__main__", "__mp_main__"):
                continue
            path = Path(origin).resolve()
            if any(path.is_relative_to(ROOT / t) for t in _ALLOWED_TREES) and path not in allowed:
                raise P.PinError("Imported local file outside declared closure: " + name)
        verify(manifest)
    finally:
        sys.meta_path.remove(finder)
    return sys.modules["doc_1b"], sys.modules["nguon_1b"]
