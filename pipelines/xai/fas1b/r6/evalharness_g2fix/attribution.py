"""Shadow trace adds positions only. Frozen extraction labels/ordering are unchanged."""
import ast
import copy
import inspect
import re
import textwrap
import types
from ..g2fix_contract.canonical import sha1_obj
from ..g2fix_contract.provenance import text_leaves, validate_provenance


class AttributionError(RuntimeError):
    def __init__(self, message, *, rows, problems):
        super().__init__(message)
        self.rows, self.problems = rows, problems
        self.diagnostics = {"rows": rows, "problems": problems}


def annotate_facts(report, frozen_facts, extraction_trace, provenance, *, case_id, arm):
    leaves = dict(text_leaves(report))
    invalid_provenance = validate_provenance(report, provenance)
    traces = {}
    for trace in extraction_trace:
        traces.setdefault(trace.get("fact_index"), []).append(trace)
    rows, problems = [], []
    for i, fact in enumerate(frozen_facts):
        row = copy.deepcopy(fact)
        variants = traces.get(i, [])
        trace = variants[0] if len(variants) == 1 else {}
        path, spans = trace.get("field_path"), trace.get("fact_spans", [])
        candidates, reason = [], None
        text = leaves.get(path)
        if len(variants) != 1:
            reason = "missing_or_duplicate_trace"
        elif text is None or not spans:
            reason = "missing_leaf_or_spans"
        else:
            for span in spans:
                if (not isinstance(span, (list, tuple)) or len(span) != 2
                        or any(type(x) is not int for x in span)
                        or not 0 <= span[0] < span[1] <= len(text)):
                    reason = "invalid_fact_span"
                    break
                hits = [p for p in provenance if p.get("field_path") == path
                        and p.get("start", -1) <= span[0] and p.get("end", -1) >= span[1]]
                if not hits:
                    reason = "missing_sentence"
                for hit in hits:
                    candidate = {k: hit[k] for k in
                                 ("field_path", "start", "end", "sentence_id", "source")}
                    if candidate not in candidates:
                        candidates.append(candidate)
        candidates.sort(key=lambda c: (c["field_path"], c["start"], c["end"], c["sentence_id"]))
        sources = {c["source"] for c in candidates}
        # A deduplicated cite legitimately refers to multiple sentences. Other
        # facts must be unambiguous in authorship and provenance occurrence.
        if len(sources) > 1 and fact.get("kind") != "cite":
            reason = "multiple_sentence_sources"
        if invalid_provenance:
            reason = "invalid_provenance"
        if trace.get("branch") not in (None, "word", "rank", "unknown"):
            reason = "invalid_direction_branch"
        status = "exact" if candidates and reason is None else "ambiguous" if candidates else "missing"
        sentence_source = next(iter(sources)) if len(sources) == 1 else "mixed" if sources else None
        fact_source = sentence_source if status == "exact" else None
        if status == "exact" and arm in ("S1a", "S1", "S2", "S3"):
            if fact.get("kind") == "rank" or (fact.get("kind") == "direction" and trace.get("branch") == "rank"):
                fact_source = "code"
        ids = [c["sentence_id"] for c in candidates]
        hashes = []
        for candidate in candidates:
            entry = next(p for p in provenance if p.get("sentence_id") == candidate["sentence_id"])
            hashes.append(entry["sentence_sha1"])
        eligible = (status == "exact" and sentence_source == "llm" and fact_source == "llm"
                    and (fact.get("kind") == "link" or
                         fact.get("kind") == "direction" and trace.get("branch") == "word"))
        row.update(
            fact_id=sha1_obj([case_id, i, path, spans]), fact_spans=copy.deepcopy(spans),
            sentence_ids=ids, sentence_sha1s=hashes, sentence_source=sentence_source,
            fact_source=fact_source, attribution_status=status, branch=trace.get("branch"),
            e2_eligible=eligible, candidates=candidates)
        rows.append(row)
        if status != "exact":
            problems.append({"fact_index": i, "reason": reason or "missing_sentence",
                             "candidates": copy.deepcopy(candidates)})
    if invalid_provenance and not frozen_facts:
        problems.append({"fact_index": None, "reason": "invalid_provenance", "candidates": []})
    if any(type(i) is not int or i < 0 or i >= len(frozen_facts) for i in traces):
        problems.append({"fact_index": None, "reason": "unexpected_trace", "candidates": []})
    if problems:
        raise AttributionError("Attribution blocks E2; complete diagnostics retained", rows=rows, problems=problems)
    return rows


def extract_facts_with_trace(report, C, seq, *, D):
    """Instrument a private clone of the pinned extractor, never mutate D.

    AST changes only the append call into a shadow observer that first appends
    the original row verbatim. Matching, contexts and decisions execute intact.
    """
    frozen = D.claims_of_report(report, C, seq)
    trace = []
    namespace = dict(D.__dict__)

    def append(out, fact, scope):
        out.append(fact)
        text, section, idx = scope["text"], scope["section"], scope["idx"]
        item = (report.get(section) or [])[idx]
        path = "/" + section + "/" + str(idx) + ("/text" if isinstance(item, dict) else "")
        kind, branch, spans, occurrences = fact["kind"], None, [], []
        if kind == "cite":
            occurrences = [[m.start(), m.end()] for m in D.CITE.finditer(text) if m.group(1) == fact["eid"]]
            spans = occurrences
        elif kind in ("pair", "direction"):
            st, en = scope["st"], scope["en"]
            spans = [[st, en]]
            if kind == "direction":
                item_C = scope.get("item")
                if D.expected_pole(item_C or {}) is None:
                    branch = "unknown"
                else:
                    s0, s1, src = scope["s0"], scope["s1"], scope["src"]
                    ranks = list(D.RANK.finditer(text, s0, st)) if src == "pair2" else list(
                        D.RANK.finditer(text, en, min(en + 40, s1)))
                    rank = (ranks[-1] if src == "pair2" else ranks[0]) if ranks else None
                    if rank is not None:
                        branch, spans = "rank", [[rank.start(), rank.end()]]
                    else:
                        wstart = max(s0, scope["prev_end"])
                        for sep in (":", ";", "—", "–"):
                            at = text.rfind(sep, wstart, st)
                            if at >= 0:
                                wstart = at + 1
                        window = text[wstart:st]
                        # Preserve the original matcher's domain exclusions when
                        # locating the contributing lexical cue.
                        blocked = [(m.start(), m.end()) for pattern in (D.RANK, D.RANGE)
                                   for m in pattern.finditer(window)]
                        lexical = [m for m in re.finditer(r"[a-z']+", window, re.I)
                                   if not any(a <= m.start() < b for a, b in blocked)
                                   and (D._word_is(m.group().lower(), D.CMP_UP)
                                        or D._word_is(m.group().lower(), D.CMP_DOWN))]
                        if lexical and D.cue_of(D.RANK.sub(" ", D.RANGE.sub(" ", window))) is not None:
                            branch = "word"
                            spans = [[wstart + m.start(), wstart + m.end()] for m in lexical]
                        else:
                            branch = "unknown"
        elif kind in ("range", "rank"):
            match = scope["m"]
            spans = [[match.start(), match.end()]]
        elif kind == "phase":
            # nums position is local to the original frozen sentence; prefer the
            # whole "about N%" token, else the numeric token for the "and M%"
            # alternate form that PHASE_NUM does not match on its own.
            base = scope["a"] + scope["pos"]
            spans = [[base, base + len(scope["val_text"])]]
            for match in D.PHASE_NUM.finditer(text, scope["a"], scope["b"]):
                if match.start() == base:
                    spans = [[match.start(), match.end()]]
                    break
        elif kind in ("link", "model_dir"):
            start = scope["c0"]
            spans = [[start, start + len(scope["cl"])]]
        trace.append(dict(fact_index=len(trace), field_path=path, fact_spans=spans,
                          occurrence_spans=occurrences, branch=branch))

    namespace["_shadow_append"] = append

    class Instrument(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "out" and node.func.attr == "append"
                    and len(node.args) == 1):
                return ast.copy_location(ast.Call(
                    func=ast.Name(id="_shadow_append", ctx=ast.Load()),
                    args=[ast.Name(id="out", ctx=ast.Load()), node.args[0],
                          ast.Call(func=ast.Name(id="locals", ctx=ast.Load()), args=[], keywords=[])],
                    keywords=[]), node)
            return node

    tree = ast.parse(textwrap.dedent(inspect.getsource(D._claims_of_text)))
    tree = ast.fix_missing_locations(Instrument().visit(tree))
    exec(compile(tree, D.__file__, "exec"), namespace)
    original = D.claims_of_report
    cloned = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__,
                                original.__closure__)
    shadow = cloned(report, C, seq)
    if shadow != frozen or len(trace) != len(frozen):
        raise AttributionError("Shadow changed frozen rows", rows=frozen,
                               problems=[{"fact_index": None, "reason": "frozen_columns_drift", "candidates": []}])
    return frozen, trace
