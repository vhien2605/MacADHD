"""Hằng số kế thừa từ reporter v5.1 (4e1a97cf), đọc bằng ast từ tệp đóng băng (KHÔNG import, KHÔNG sửa).
Chỉ lấy những biểu thức thuần (literal/comprehension): TASK, TASK_NUMBERS, COHORT_NUMBERS, SCALE, UP, DOWN, RANK, JARGON,
NON_ENGLISH, AGREEMENT, STRENGTH_EN, DOMAIN. stdlib."""
import ast, hashlib, os, re
from pathlib import Path

V51 = Path(os.environ.get("R6_V51_REPORTER", Path(__file__).resolve().parents[6] / "pipelines/pipeline1b_choi_only/agents/reporter.py"))
V51_SHA8 = "4e1a97cf"
V51_SHA1 = "4e1a97cfcd9e127a7f89f9d9fd34aac6d883f71e"
SPECIALIST_SHA1 = "be42c512231e87bf9937203d41d8c45949fa13eb"
NAMES = ("TASK", "TASK_NUMBERS", "COHORT_NUMBERS", "SCALE", "UP", "DOWN", "RANK", "JARGON", "NON_ENGLISH", "AGREEMENT",
         "STRENGTH_EN", "DOMAIN")


def sha8(p) -> str:
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()[:8]


def load_v51_constants(path=None, check_sha: bool = True) -> dict:
    p = Path(path or V51)
    if not check_sha:
        raise ValueError("unpinned resources are not supported in the G2 release")
    if hashlib.sha1(p.read_bytes()).hexdigest() != V51_SHA1:
        raise RuntimeError(f"reporter v5.1 sha1 {sha8(p)} != {V51_SHA8}")
    tree = ast.parse(p.read_text(encoding="utf8"))
    out = {}
    for node in tree.body:
        tgt = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tgt, val = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            tgt, val = node.target.id, node.value
        if tgt in NAMES and tgt not in out:
            out[tgt] = eval(compile(ast.Expression(val), str(p), "eval"), {"re": re, "__builtins__": {}})   # RHS thuần, tệp ghim sha
    miss = [n for n in NAMES if n not in out]
    if miss:
        raise RuntimeError(f"thiếu hằng số v5.1: {miss}")
    return out


SPECIALIST = V51.parent / "specialist.py"


def _assign_literals(path, names):
    tree = ast.parse(Path(path).read_text(encoding="utf8")); out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            out[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(path), "eval"), {"__builtins__": {}})
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in names and node.value is not None:
            out[node.target.id] = eval(compile(ast.Expression(node.value), str(path), "eval"), {"__builtins__": {}})
    return out


def load_direction_table(path=None) -> dict:
    """DIRECTION của v5.1 như lúc chạy với MASADHD_FULL_COVERAGE=1: DIRECTION + LEVY_FIX_DIR + OBSERVE_DIR + pha mạng chuỗi (choiphase_*).
    Đọc bằng ast (không chạy Reporter). Tương đương `R.DIRECTION` của r6_f3.py (test so sánh ở tests)."""
    p = Path(path or V51)
    if hashlib.sha1(p.read_bytes()).hexdigest() != V51_SHA1:
        raise RuntimeError("Reporter input pin mismatch")
    sp_path = Path(SPECIALIST) if path is None else p.parent / "specialist.py"
    if hashlib.sha1(sp_path.read_bytes()).hexdigest() != SPECIALIST_SHA1:
        raise RuntimeError("Specialist input pin mismatch")
    a = _assign_literals(p, {"DIRECTION", "LEVY_FIX_DIR", "OBSERVE_DIR"})
    sp = _assign_literals(sp_path, {"SEQ_PHASE_TEXT", "SEQ_SIGNAL_FEATURE"})
    d = dict(a["DIRECTION"])
    d.update(a["LEVY_FIX_DIR"]); d.update(a["OBSERVE_DIR"])
    for ph, f in sp["SEQ_SIGNAL_FEATURE"].items():
        if f.startswith("choiphase_"):
            d[f] = (f"pupil widens less {sp['SEQ_PHASE_TEXT'][ph]}", f"pupil widens more {sp['SEQ_PHASE_TEXT'][ph]}")
    return d
