"""Exact codepoint provenance; never infer an author by fuzzy text matching."""
import re
from .canonical import sha1_obj, sha1_text

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def escape(key):
    return key.replace("~", "~0").replace("/", "~1")


def text_leaves(report):
    out = []
    def walk(value, path):
        if isinstance(value, str):
            if value.strip():
                out.append((path, value))
        elif isinstance(value, dict):
            for key in sorted(value):
                if not isinstance(key, str):
                    raise TypeError("JSON pointer object key must be a string")
                walk(value[key], path + "/" + escape(key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, path + "/" + str(index))
    walk(report, "")
    return out


def sentence_spans(text):
    if not isinstance(text, str):
        raise TypeError("expected text")
    result, start = [], 0
    for match in [*SPLIT.finditer(text), None]:
        end = match.start() if match else len(text)
        a, b = start, end
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            result.append((a, b))
        start = match.end() if match else len(text)
    return result


def entry(case_id, path, ordinal, start, end, text, source, role, origin,
          section=None, index=None):
    h = sha1_text(text[start:end])
    return dict(case_id=case_id,
                sentence_id=sha1_obj([case_id, path, ordinal, start, end, h]),
                field_path=path, ordinal=ordinal, start=start, end=end,
                sentence_sha1=h, source=source, role=role, origin=dict(origin),
                section=section, index=index)


def validate_provenance(report, entries):
    problems = []
    def problem(reason, **details):
        problems.append({"reason": reason, **details})
    if not isinstance(entries, list):
        return [{"reason": "entries_not_list"}]
    leaves = dict(text_leaves(report))
    expected = {(p, ordinal, a, b) for p, text in leaves.items()
                for ordinal, (a, b) in enumerate(sentence_spans(text))}
    seen, ids, case_ids = set(), set(), set()
    for index, row in enumerate(entries):
        if not isinstance(row, dict):
            problem("entry_not_object", index=index)
            continue
        try:
            path, ordinal, a, b = (row[k] for k in ("field_path", "ordinal", "start", "end"))
            cid = row["case_id"]
            if not isinstance(cid, str) or not cid:
                raise ValueError("case_id")
            case_ids.add(cid)
            if any(type(x) is not int for x in (ordinal, a, b)):
                raise ValueError("offset_type")
            identity = (path, ordinal, a, b)
            if identity not in expected:
                problem("span_not_exact", index=index, field_path=path)
            if identity in seen:
                problem("duplicate_span", index=index)
            seen.add(identity)
            text = leaves.get(path)
            if text is None or a < 0 or b <= a or b > len(text):
                raise ValueError("bounds_or_path")
            h = sha1_text(text[a:b])
            if row["sentence_sha1"] != h:
                problem("sentence_hash", index=index)
            want = sha1_obj([cid, path, ordinal, a, b, h])
            if row["sentence_id"] != want:
                problem("sentence_id", index=index)
            if row["sentence_id"] in ids:
                problem("duplicate_sentence_id", index=index)
            ids.add(row["sentence_id"])
            if row["source"] not in ("llm", "code", "template"):
                problem("source_enum", index=index)
            if row["role"] not in ("prose", "metadata"):
                problem("role_enum", index=index)
            origin = row["origin"]
            if not isinstance(origin, dict) or not isinstance(origin.get("part"), str) or \
                    type(origin.get("stage_seq")) is not int or origin["stage_seq"] < 0:
                problem("origin", index=index)
        except (KeyError, ValueError, TypeError):
            problem("invalid_entry", index=index)
    if len(case_ids) > 1:
        problem("mixed_case_ids")
    if seen != expected:
        problem("incomplete_coverage", missing=len(expected - seen), extra=len(seen - expected))
    return problems


class ProvenanceError(RuntimeError):
    pass


def from_lineage(report, case_id, lineage, *, code_stage=0):
    """lineage[path] = [(start,end,source,part,stage_seq,role), ...].

    Every prose author is supplied by the transformation that wrote the words.
    Unlisted leaves are code-copied metadata; callers must explicitly enumerate
    all authored prose. Conflicting authors in a sentence fail closed.
    """
    rows = []
    for path, text in text_leaves(report):
        segments = lineage.get(path)
        for ordinal, (a, b) in enumerate(sentence_spans(text)):
            if segments is None:
                source, part, seq, role = "code", "metadata", code_stage, "metadata"
            else:
                covering = [segment for segment in segments
                            if segment[0] < b and segment[1] > a and
                            text[max(a, segment[0]):min(b, segment[1])].strip()]
                authors = {(s[2], s[3], s[4], s[5]) for s in covering}
                if len(authors) != 1:
                    raise ProvenanceError("unresolved sentence lineage: " + path)
                for pos in range(a, b):
                    if not text[pos].isspace() and not any(s[0] <= pos < s[1] for s in covering):
                        raise ProvenanceError("uncovered prose character: " + path)
                source, part, seq, role = next(iter(authors))
            section, index = None, None
            match = re.match(r"^/(observations|against|other_observations)/(\d+)(?:/text)?$", path)
            if match:
                section = {"observations": "converging_evidence",
                           "against": "conflicting_evidence",
                           "other_observations": "other_observations"}[match[1]]
                index = int(match[2])
            rows.append(entry(case_id, path, ordinal, a, b, text, source, role,
                              {"part": part, "stage_seq": seq}, section, index))
    errors = validate_provenance(report, rows)
    if errors:
        raise ProvenanceError(str(errors))
    return rows
