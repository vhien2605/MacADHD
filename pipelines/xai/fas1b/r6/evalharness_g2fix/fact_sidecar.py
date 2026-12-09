"""R6-P6 B5 — sidecar annotation fact (branch, e2_eligible, sentence_source), ghim events_sha1 của run record.

- Không sửa runrec.py: chỉ ĐỌC run.jsonl. Băm seal theo đúng quy tắc của runrec (sha1 byte các dòng trước run_end).
- build_sidecar(run_jsonl, facts, out): ghi JSON với events_sha1 lấy từ dòng run_end của run record HIỆN TẠI.
- verify_sidecar(sidecar, run_jsonl): trả danh sách fact CHỈ KHI sidecar khớp run record; mọi trường hợp khác
  (thiếu sidecar, thiếu run record, không có run_end, seal sai, events_sha1 không khớp, schema sai, giá trị sai)
  → SidecarError (fail-closed).
- is_valid(...): bool, không bao giờ ném lỗi nghiệp vụ.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA = "b5_fact_sidecar/v2"
FIELDS = ("fact_id", "branch", "e2_eligible", "sentence_source")
BRANCHES = ("word", "rank", "unknown", None)
SOURCES = ("llm", "code", "template", "mixed", None)


class SidecarError(RuntimeError):
    pass


def facts_digest(facts):
    """sha1 của nội dung facts (JSON chuẩn hoá). Mọi sửa/xoá/thêm một trường hoặc một fact đều đổi giá trị."""
    blob = json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    return hashlib.sha1(blob).hexdigest()


def _read_run_end(run_jsonl):
    """Trả events_sha1 của dòng run_end sau khi xác nhận seal. Mọi lỗi → SidecarError."""
    try:
        data = Path(run_jsonl).read_bytes()
    except OSError as exc:
        raise SidecarError(f"không đọc được run record: {exc}") from exc
    if not data or not data.endswith(b"\n"):
        raise SidecarError("run record rỗng hoặc cụt (thiếu LF cuối)")
    lines = data.splitlines(keepends=True)
    try:
        last = json.loads(lines[-1])
    except (ValueError, UnicodeDecodeError) as exc:
        raise SidecarError("dòng cuối run record không phải JSON") from exc
    if not isinstance(last, dict) or last.get("ev") != "run_end":
        raise SidecarError("run record không có dòng run_end ở cuối (chưa đóng)")
    pinned = last.get("events_sha1")
    if not isinstance(pinned, str):
        raise SidecarError("run_end thiếu events_sha1")
    if hashlib.sha1(b"".join(lines[:-1])).hexdigest() != pinned:
        raise SidecarError("seal run record sai: events_sha1 của run_end không khớp nội dung")
    return pinned


def _check_facts(facts):
    if not isinstance(facts, list):
        raise SidecarError("facts phải là danh sách")
    for f in facts:
        if not isinstance(f, dict) or any(k not in f for k in FIELDS):
            raise SidecarError(f"fact thiếu trường bắt buộc {FIELDS}")
        if f["branch"] not in BRANCHES:
            raise SidecarError(f"branch không hợp lệ: {f['branch']!r}")
        if not isinstance(f["e2_eligible"], bool):
            raise SidecarError("e2_eligible phải là bool")
        if f["sentence_source"] not in SOURCES:
            raise SidecarError(f"sentence_source không hợp lệ: {f['sentence_source']!r}")
    return facts


def build_sidecar(run_jsonl, facts, out_path):
    pinned = _read_run_end(run_jsonl)
    facts = _check_facts(list(facts))
    doc = {"schema": SCHEMA, "events_sha1": pinned, "n_facts": len(facts),
           "n_e2_eligible": sum(f["e2_eligible"] for f in facts), "facts_sha1": facts_digest(facts), "facts": facts}
    Path(out_path).write_text(json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf8")
    return doc


def verify_sidecar(sidecar_path, run_jsonl):
    """Fail-closed: chỉ trả fact khi sidecar tồn tại, đúng schema, và events_sha1 khớp run record hiện tại."""
    try:
        raw = Path(sidecar_path).read_bytes()
    except OSError as exc:
        raise SidecarError(f"thiếu sidecar: {exc}") from exc
    try:
        doc = json.loads(raw.decode("utf8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise SidecarError("sidecar không parse được") from exc
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise SidecarError("schema sidecar sai")
    current = _read_run_end(run_jsonl)
    if doc.get("events_sha1") != current:
        raise SidecarError("events_sha1 của sidecar không khớp run record hiện tại (run record đã đổi)")
    facts = _check_facts(doc.get("facts"))
    if doc.get("n_facts") != len(facts):
        raise SidecarError("n_facts không khớp số fact")
    if doc.get("n_e2_eligible") != sum(f["e2_eligible"] for f in facts):
        raise SidecarError("n_e2_eligible không khớp nội dung facts")
    if doc.get("facts_sha1") != facts_digest(facts):
        raise SidecarError("nội dung facts không khớp facts_sha1 (sidecar đã bị sửa hoặc xoá fact)")
    return facts


def is_valid(sidecar_path, run_jsonl):
    try:
        verify_sidecar(sidecar_path, run_jsonl)
        return True
    except SidecarError:
        return False
