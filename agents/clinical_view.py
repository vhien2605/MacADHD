"""
Bản đọc cho bác sĩ theo khung 4 phần: CLINICAL SUMMARY · KEY FINDINGS · UNCERTAINTY & LIMITATIONS · RECOMMENDED NEXT STEPS.
Dựng từ ClinicalReport + trace + model_inputs.json, không gọi LLM. Lời cho bác sĩ: không nói về "mô hình", tỉ trọng
SHAP hay điểm từng mô hình (truy vết vẫn ở JSON báo cáo / model_inputs.json); tóm tắt chỉ lời, số nằm ở KEY FINDINGS.

KEY FINDINGS theo từng kênh (mô hình): mô hình đánh giá trẻ ra sao -> vì sao (SHAP của chính mô hình đã chấm trẻ) ->
ĐỦ mọi đầu vào mô hình thật sự dùng (scripts/model_inputs.py; nổi bật = |z| >= 1 có số, còn lại một dòng gọn) -> với
kênh đồng tử, đủ 6 pha của mạng Choi -> các quan sát trong báo cáo mà mô hình không dùng. Số lấy thẳng từ dữ liệu nên
không sai / sót. Mỗi kênh kèm câu ý nghĩa lời thường (data/literature/mechanisms.json, 'plain').
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from .mechanism import ADHD_LINK, _construct_of, _mech
from .reporter import (CLINICAL, DIRECTION, LEVY_FIX_CLINICAL, LEVY_FIX_DIR, NUMBER_UNITS, OBSERVE, OBSERVE_DIR,
                       SCALE, VISIBLE, fmt_value)
from .specialist import SEQ_PHASE_TEXT, SEQ_SIGNAL_FEATURE

CITE = re.compile(r"\[(E\d+)\]")
RISK = {"high_risk": "High risk of ADHD", "low_risk": "Low risk of ADHD", "uncertain": "Uncertain"}
NAMES = {**CLINICAL, **LEVY_FIX_CLINICAL, **OBSERVE}
DIRS = {**DIRECTION, **LEVY_FIX_DIR, **OBSERVE_DIR}
PHASE_OF = {v: k for k, v in SEQ_SIGNAL_FEATURE.items()}
COND = {"load_low": "easy turns", "load_high": "hard turns"}
PHASE = {"encoding": "while memorising the dots", "probe": "while answering", "distractor": "during the distracting picture",
         "delay": "in the pause after the dots"}

# tên gốc cho các chỉ số dao động chưa có trong bảng của reporter (sd / iqr / cv / skew của một đại lượng mỗi lượt)
BASE = {"pupil_tepr_delay": "pupil widening in the short pause after the dots",
        "pupil_tepr_probe": "pupil widening while recalling the answer",
        "pupil_tepr_distractor": "pupil widening during the distracting picture",
        "pupil_tepr_encoding": "pupil widening while memorising the dots",
        "pupil_slope_probe": "speed of pupil widening at answer time",
        "pupil_peak_probe": "highest pupil widening at answer time",
        "pupil_baseline": "resting pupil size before each turn",
        "behav_rt_delta": "jump in answer time between two consecutive turns"}
SUFFIX = {"sd": "how much the {} varies from turn to turn", "iqr": "how much the {} varies from turn to turn (middle range)",
          "cv": "how much the {} varies from turn to turn, relative to its size",
          "skew": "how lopsided the {} is across turns (a few turns far larger or smaller than the rest)"}
# chỉ số lệch (skew) chưa có câu chiều trong reporter: nói theo chiều so với trẻ đối chứng (nhiều / ít lượt vọt lên hơn)
# — tên cũ "unusually large" đi kèm "lower than 17 of 17" thì tự mâu thuẫn
SKEW_DIR = ("fewer turns that stand out with a far larger {} than the rest",
            "more turns that stand out with a far larger {} than the rest")

CHANNELS = [
    ("Behavioral", "Memory and responses",
     "What was measured: how accurately the child answered and how steady the answer times were."),
    ("Pupillometry", "Pupil (mental effort)",
     "What was measured: how the pupil widens with mental effort in each turn, as single measures and as the shape "
     "of the whole pupil curve."),
    ("Oculomotor", "Eye movements",
     "What was measured: how the eyes move while viewing the dots — many small steps or sudden long jumps, how "
     "regular the path is, and how fast the gaze drifts away."),
]
SIGN_OF_CHANNEL = {"Behavioral": ("attention", "memory"), "Pupillometry": ("arousal", "emotion"), "Oculomotor": ("oculomotor",)}


def name(f: str) -> str:
    if f in NAMES:
        return NAMES[f][0]
    base, _, suf = f.rpartition("_")
    if base in BASE and suf in SUFFIX:
        return SUFFIX[suf].format(BASE[base])
    return f.replace("_", " ")


def _unit(f: str) -> str:
    return NUMBER_UNITS.get(f, NAMES[f][1] if f in NAMES else "rank")


def _rank(r: Optional[str]) -> str:
    """'higher than 5/17 control children' -> 'lower than 12 of 17 control children' khi k < n/2."""
    m = re.match(r"higher than (\d+)/(\d+) control children", r or "")
    if not m:
        return (r or "").replace("/", " of ")
    k, n = int(m[1]), int(m[2])
    return f"higher than {k} of {n} control children" if 2 * k >= n else f"lower than {n - k} of {n} control children"


def _what(d: dict) -> str:
    f = d["feature"]
    if f in DIRS:
        return DIRS[f][1 if d["z"] > 0 else 0]
    base, _, suf = f.rpartition("_")
    if suf == "skew" and base in BASE:
        return SKEW_DIR[d["z"] > 0].format(BASE[base])
    return name(f)


def _input_line(d: dict, code: str) -> str:
    v, t = fmt_value(d["value"], _unit(d["feature"])), fmt_value(d["typical"], _unit(d["feature"]))
    sc = f" ({SCALE[d['feature']]})" if d["feature"] in SCALE else ""
    num = f"{v} vs typical {t}{sc}, " if v and t else ""
    push = "fits ADHD" if d["shap"] > 0 else "does not fit ADHD"
    w = _what(d)
    return f"{w[0].upper()}{w[1:]}: {num}{_rank(d['rank'])}{code} ({push})."


def _rating(spec: dict) -> str:
    pct, up = spec.get("cohort_percentile"), spec["risk_score"] >= 0.5
    if pct is None:
        return ""
    rank = ("higher than all" if pct >= 0.995 else "lower than all" if pct <= 0.005 else
            f"higher than {100 * pct:.0f}%" if pct >= 0.5 else f"lower than {100 * (1 - pct):.0f}%")
    return f"Overall: {'leans toward' if up else 'leans away from'} ADHD ({rank} of the reference children)."


def _choi_reason(mr: str) -> str:
    m = re.match(r"about \d+% of its contribution, pushing the score toward ADHD (?:more|less) than in control children; (.*)", mr or "")
    if not m:
        return ""
    w = m[1]
    if w.startswith("the average pupil level"):
        return "the average pupil level in this part fits"
    if w.startswith("the curve shape fits: "):
        return "fits how the curve looked — " + w[len("the curve shape fits: "):]
    return "why is unclear"


def _channel(agent: str, title: str, intro: str, spec: dict, mi: dict, P: Dict[str, dict],
             cited: set, meaning: Dict[str, List[str]]) -> tuple:
    """(dòng, mã đã hiện, mã Choi chưa rõ lý do) cho một kênh."""
    by_feat = {e["feature"]: e for e in P.values()}
    shown, unclear, numeric = set(), [], set()
    out = [title, intro]
    out.append(_rating(spec))
    up = spec["risk_score"] >= 0.5
    inputs = mi["inputs"]
    reasons = [d for d in inputs if (d["shap"] > 0) == up and d["shap"] != 0][:2]
    reasons = reasons[:1] + [d for d in reasons[1:] if d["share"] >= 0.10]
    if reasons:
        out.append(("Strongest signs" if len(reasons) > 1 else "Strongest sign") + ": "
                   + "; ".join(f"{_what(d) if abs(d['z']) >= 1 else name(d['feature'])}"
                               f"{'' if abs(d['z']) >= 1 else ' (still in the usual range)'}" for d in reasons) + ".")
    loc = next((l for l in spec.get("localized_findings", []) if l.get("n_trials")), None)
    if agent == "Oculomotor" and loc:
        out.append(f"Measured {PHASE.get(loc['phase'], 'during the task')} on {COND.get(loc['condition'], 'all turns')} "
                   f"({loc['n_trials']} turns), after adjusting for age.")
    # chỉ số trùng nghĩa (vd rt_cv / rt_prev_cv) gộp một dòng, cộng tỉ trọng
    merged: Dict[str, dict] = {}
    for d in inputs:
        k = _what(d) if abs(d["z"]) >= 1 else name(d["feature"])
        if k in merged:
            m = merged[k]
            m["share"] += d["share"]
            m["shap"] += d["shap"]
            m["n"] += 1
            m["feats"].append(d["feature"])
        else:
            merged[k] = {**d, "n": 1, "feats": [d["feature"]]}
    rows = sorted(merged.values(), key=lambda d: -d["share"])
    stand = [d for d in rows if abs(d["z"]) >= 1 and d["value"] is not None]
    usual = [d for d in rows if d not in stand]
    if stand:
        out.append("Findings outside the usual range:")
    for d in stand:
        es = [by_feat[x] for x in d["feats"] if x in by_feat]
        code = "".join(f" [{e['id']}]" for e in es)
        shown |= {e["id"] for e in es}
        numeric.update(e["id"] for e in es)
        out.append(f"- {_input_line(d, code)}")
    if usual:
        # mục có mã [E#] (báo cáo đã dẫn) luôn nêu tên, dù tỉ trọng nhỏ
        big = [d for d in usual if d["share"] >= 0.02 or any(x in by_feat for x in d["feats"])]
        small = [d for d in usual if d not in big]
        parts = []
        for d in big:
            es = [by_feat[x] for x in d["feats"] if x in by_feat]
            shown |= {e["id"] for e in es}
            miss = ", missing" if d["value"] is None else ""
            parts.append(f"{name(d['feature'])}{''.join(f' [{e[chr(105) + chr(100)]}]' for e in es)}"
                         + (" (missing)" if miss else ""))
        if small:
            for d in small:
                shown |= {by_feat[x]["id"] for x in d["feats"] if x in by_feat}
            parts.append(f"{sum(x['n'] for x in small)} other measures")
        out.append(("Within the usual range: " if stand else "All measures were within the usual range: ")
                   + "; ".join(parts) + ".")
    if agent == "Oculomotor":   # thấy trên màn hình product nhưng không vào điểm ánh nhìn
        feats = {d["feature"] for d in inputs}
        extra = [e for e in P.values() if e["feature"].startswith(VISIBLE) and e["feature"] not in feats]
        if extra:
            out.append("Also shown on the screen (not part of this score):")
            for e in extra:
                num = f"{e['child']} vs typical {e['typical'].split(' (')[0]}, " if e.get("child") and e["child"] != "None" else ""
                out.append(f"- {e['finding'][0].upper()}{e['finding'][1:]}: {num}{_rank(e['comparison'])} [{e['id']}].")
                shown.add(e["id"])
                numeric.add(e["id"])
    ch = mi.get("choi")
    if agent == "Pupillometry" and ch:
        if ch["gate"] is False:
            out.append("Shape of the pupil curve: not stable enough in this child to say which part of the turn mattered.")
        elif ch["phases"]:
            out.append("Shape of the pupil curve, compared with control children — where it differed most:")
            main = [d for d in ch["phases"] if d["share"] >= 0.10] or ch["phases"][:1]
            for d in main:
                e = by_feat.get(SEQ_SIGNAL_FEATURE[d["phase"]])
                why = _choi_reason(e["model_reliance"]) if e and e.get("model_reliance") else ""
                code = f" [{e['id']}]" if e and e.get("model_reliance") else ""
                shown |= {e["id"]} if code else set()
                if why == "why is unclear":   # nói một lần ở mục 3
                    unclear.append((d["phase"], e["id"]))
                out.append(f"- {SEQ_PHASE_TEXT[d['phase']]}: "
                           f"{'more ADHD-like' if d['toward_adhd'] else 'less ADHD-like'} than in control children"
                           + (f"; {why}" if why and why != "why is unclear" else "") + f"{code}.")
            rest = [d for d in ch["phases"] if d not in main]
            if rest:
                for d in rest:
                    e = by_feat.get(SEQ_SIGNAL_FEATURE[d["phase"]])
                    shown |= {e["id"]} if e and e.get("model_reliance") else set()
                out.append("- Smaller differences: " + "; ".join(SEQ_PHASE_TEXT[d["phase"]] for d in rest) + ".")
    ms = [m for s in SIGN_OF_CHANNEL[agent] for m in meaning.get(s, [])]
    if ms:
        out.append("Meaning: " + " ".join(dict.fromkeys(ms)))
    return out, shown, unclear, numeric


def _owner(e: dict) -> str:
    f = e["feature"]
    return "Pupillometry" if f.startswith(("pupil_", "choiphase_")) else "Oculomotor" if f.startswith("gaze_") else "Behavioral"


def used_ids(rep: dict, model_inputs: Optional[dict]) -> set:
    """Mã [E#] của bằng chứng mô hình THẬT SỰ dùng để chấm trẻ: đầu vào của mô hình trong fold đó (Behavioral chỉ 10 cột
    đã chọn) hoặc pha mạng Choi dựa vào (model_reliance). Không có model_inputs thì giữ mọi mục."""
    if not model_inputs:
        return {e["id"] for e in rep["evidence"]}
    feats = {d["feature"] for a in model_inputs.values() for d in a["inputs"]}
    # + mục ánh nhìn product vẽ ra (độ phủ khuôn 23/10): bác sĩ thấy trên màn hình thì báo cáo phải nêu
    return {e["id"] for e in rep["evidence"] if e["feature"] in feats or e.get("model_reliance")
            or e["feature"].startswith(VISIBLE)}


def _keep(text: str, ok: set) -> bool:
    """Câu không dẫn mã nào, hoặc dẫn ít nhất một mã mô hình dùng."""
    ids = set(CITE.findall(text))
    return not ids or bool(ids & ok)


def _describe(e: dict) -> str:
    num = f" ({e['child']} vs {re.sub(r' *[(]most between.*?[)]', '', e['typical'])})" \
        if e.get("child") and e["child"] != "None" else ""
    return f"{e['finding']}{num} [{e['id']}]"


def _strip_codes(text: str, ok: set, P: Dict[str, dict]) -> str:
    """Bỏ phần câu dẫn bằng chứng mô hình không dùng. Tách câu rồi tách vế tại chỗ kết thúc một cụm mã [E#]; vế chỉ dẫn
    mã không dùng thì bỏ. Vế còn lẫn mã không dùng (mã dồn cuối câu, không tách được) -> thay bằng mô tả tất định của
    các mục mô hình dùng trong vế đó, để không còn nhắc tới bằng chứng bị bỏ."""
    out = []
    for sent in [x for x in re.split(r"(?<=[.!?])\s+", text or "") if x]:
        if set(CITE.findall(sent)) <= ok:          # câu không dẫn mục bị bỏ: giữ nguyên lời
            out.append(sent)
            continue
        keep = []
        for p in re.split(r"(?<=\])(?:,?\s+and\s+|;\s*|,\s*)", sent):
            ids = CITE.findall(p)
            if not ids:
                keep.append(p)
            elif set(ids) <= ok:
                keep.append(p)
            elif set(ids) & ok:
                keep.append("; ".join(_describe(P[i]) for i in ids if i in ok and i in P))
        if keep:
            j = "; ".join(k.strip().rstrip(".") for k in keep if k.strip())
            out.append(j[0].upper() + j[1:] + ("" if j.endswith((".", "!", "?")) else "."))
    return " ".join(out).strip()


def render(rep: dict, specialists: List[dict] = (), model_inputs: Optional[dict] = None) -> str:
    ok = used_ids(rep, model_inputs)
    P0 = {e["id"]: e for e in rep["evidence"]}
    rep = {**rep, "summary": _strip_codes(rep["summary"], ok, P0),
           "observations": [o for o in rep["observations"] if _keep(o["text"], ok)],
           "other_observations": [o for o in rep["other_observations"] if _keep(o["text"], ok)],
           "against": [t for t in rep["against"] if not (set(CITE.findall(t)) - ok)],
           "interventions": [{**i, "reason": _strip_codes(i["reason"], ok, P0)} for i in rep["interventions"]
                             if _strip_codes(i["reason"], ok, P0)],
           "evidence": [e for e in rep["evidence"] if e["id"] in ok]}
    P = {e["id"]: e for e in rep["evidence"]}
    sec = rep["observations"] + rep["other_observations"]
    cited = {i for o in sec for i in CITE.findall(o["text"])} | {i for t in rep["against"] for i in CITE.findall(t)}
    cons = {c["id"]: c for c in _mech()["constructs"]}
    signs = {s["id"]: s for s in _mech()["signs"]}
    # câu ý nghĩa: các biểu hiện kiểu ADHD trẻ có (mục bằng chứng khớp mẫu ADHD)
    meaning: Dict[str, List[str]] = {}
    for e in P.values():
        cid = _construct_of(e)
        if cid and e["link"] == ADHD_LINK and e["id"] in cited and cons[cid].get("plain"):
            s = next((s["id"] for s in _mech()["signs"] if cid in s["constructs"]), None)
            if s:
                meaning.setdefault(s, [])
                if cons[cid]["plain"] not in meaning[s]:
                    meaning[s].append(cons[cid]["plain"])
    pointing = [signs[s]["plain_name"].lower() for s in [x["id"] for x in _mech()["signs"]] if s in meaning]

    # tóm tắt chỉ lời: số đã nằm ở KEY FINDINGS (báo cáo cũ còn cụm "(0.01 vs 2.05, …)" -> bỏ)
    summary = re.sub(r"\s*\([^()]*\d[^()]*\)", "", rep["summary"])
    out = ["1. CLINICAL SUMMARY", f"{RISK.get(rep['risk_level'], rep['risk_level'])} (confidence {rep['confidence']:.2f}). "
           f"{rep['agreement']}", summary]
    if pointing:
        out.append("Signs that fit ADHD: " + ", ".join(pointing) + ".")

    out += ["", "2. KEY FINDINGS"]
    spec = {r["agent_name"]: r for r in specialists}
    shown, unclear, numeric = set(), [], set()
    for agent, title, intro in CHANNELS:
        if agent not in spec or not model_inputs or agent not in model_inputs:
            continue
        lines, s_, u_, n_ = _channel(agent, title, intro, spec[agent], model_inputs[agent], P, cited, meaning)
        out += lines + [""]
        shown |= s_
        unclear += u_
        numeric |= n_

    out += ["3. UNCERTAINTY & LIMITATIONS"]
    # câu chỉ nói về các mục đã hiện đủ ở mục 2 thì không lặp lại
    out += [f"- {t}" for t in rep["against"] if not (set(CITE.findall(t)) and set(CITE.findall(t)) <= numeric)]
    for ph, i in unclear:
        out.append(f"- The pupil curve {SEQ_PHASE_TEXT[ph]} differed from control children for no clear reason [{i}].")
    seen = " ".join(rep["against"])
    rest = [x for x in re.split(r"(?<=\.)\s+", rep.get("uncertainty") or "") if x and x not in seen]
    if rest:
        out.append(f"- {' '.join(rest)}")
    missing = sorted(set(P) - shown - cited, key=lambda i: int(i[1:]))
    if missing:
        out.append("- Other measures in the evidence list: " + "; ".join(f"{P[i]['finding']} [{i}]" for i in missing) + ".")

    out += ["", "4. RECOMMENDED NEXT STEPS", f"1. {rep['recommendation']}"]
    for n, iv in enumerate(rep["interventions"], 2):
        act, why = iv["suggested_action"].strip(), iv["reason"].strip()
        out.append(f"{n}. {act}{'' if act.endswith(('.', '!', '?')) else '.'} Why: {why}{'' if why.endswith(('.', '!', '?')) else '.'}")

    # bản cho bác sĩ không có bảng mã bằng chứng -> bỏ mọi [E#] (truy vết vẫn ở JSON báo cáo / model_inputs.json)
    text = "\n".join(out)
    text = re.sub(r"\s*(\[E\d+\])+", "", text)
    return re.sub(r" +([.,;)])", r"\1", text)

