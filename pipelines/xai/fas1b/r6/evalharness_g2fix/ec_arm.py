"""R6-P6 B4 (dev1, A7): BẢN THAM SỐ HOÁ I/O của gate3_ec/ec_score.py (logic y hệt; chỉ đổi đường vào/ra và bỏ ghim sha báo cáo/eraser).
Đầu vào: --reports, --eraser (eraser_per_case.csv của arm); đầu ra: --out. Mặc định = bản đóng băng.
Chạy: macadhd/.venv/bin/python -B ec_arm.py --run [--reports P --eraser E --out D]"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
FAS = HERE.parents[1]   # A7: thư mục fas1b (ec_arm nằm trong evalharness_g2fix)
sys.path.insert(0, str(FAS))
import doc_1b as D  # noqa: E402  (chỉ import hàm/regex; không gọi claims_of_report/score)

REPO = FAS.parents[2]
TRACE = REPO / "macadhd" / "outputs" / "exp_mas_trace" / "nemotron35_choi_shape"
PINS = {
    str(TRACE / "cases.json"): "3aaef7fa",
    str(FAS / "doc_1b.py"): "0326be89",
}
# A7 (ec_arm): báo cáo và eraser_per_case là ĐẦU VÀO của arm, không ghim cứng; sha được ghi vào ec_summary.json
REPORTS_PATH: Path = TRACE / "clinical_reports_nemotron_cov_v4.json"
ERASER_PATH: Path = FAS / "out" / "eraser_per_case.csv"
OUT_DIR: Path = HERE / "out_EC"
ALL_FIELDS = ("summary", "profile", "observations", "other_observations", "against", "interventions", "uncertainty", "next_steps", "recommendation")
BODY3 = ("observations", "against", "other_observations")
VARIANTS = {
    "main": dict(fields=ALL_FIELDS, single=False, match="round", signed=False),
    "body3": dict(fields=BODY3, single=False, match="round", signed=False),
    "single": dict(fields=ALL_FIELDS, single=True, match="round", signed=False),
    "sens_dist": dict(fields=ALL_FIELDS, single=False, match="dist", signed=False),
    "sens_signed": dict(fields=ALL_FIELDS, single=False, match="round", signed=True),
}
SEED = 20261130
B = 10_000
CHANNEL = {"Pupil": "Pupil", "Eye": "Gaze", "Memory": "Behavior"}
AGENT_OF = {"Pupil": "Pupillometry", "Gaze": "Oculomotor", "Behavior": "Behavioral"}


def sha8(p: str) -> str:
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()[:8]


def check_pins() -> None:
    for p, want in PINS.items():
        got = sha8(p)
        if got != want:
            raise SystemExit(f"sha1 sai: {p} {got} != {want}")


# ------------------------------------------------------------------ nhóm / kênh
def group_of(e: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """(nhóm chính, nhóm con). A ưu tiên hơn M; N = không in_model và không added."""
    if e.get("added"):
        return "A", ("A-la" if e.get("in_model") else None)
    if e.get("in_model"):
        if str(e["feature"]).startswith("choiphase_"):
            return "M", "M-net"
        if e.get("n_trials") is not None:
            return "M", "M-loc"
        return "M", "M-core"
    return "N", None


def channel_of(e: Dict[str, Any]) -> str:
    return CHANNEL[str(e["domain"]).split()[0]]


# ------------------------------------------------------------------ chấm một báo cáo
def _strings(x: Any) -> List[str]:
    if isinstance(x, str):
        return [x]
    if isinstance(x, list):
        return [s for i in x for s in _strings(i)]
    if isinstance(x, dict):
        return [s for k, v in x.items() if k != "domain" for s in _strings(v)]
    return []


TOKEN = re.compile(r"(?P<sign>[-\u2212]|\bminus\s+)?(?P<num>\d+(?:[.,]\d+)?)", re.I)


def _tokens(s: str) -> List[Tuple[str, float, int]]:
    """[(chuỗi số chuẩn hoá (dấu phẩy->chấm), giá trị có dấu, số chữ thập phân in ra)]."""
    out = []
    for m in TOKEN.finditer(s):
        t = m.group("num").replace(",", ".")
        d = len(t.split(".")[1]) if "." in t else 0
        v = float(t) * (-1 if m.group("sign") else 1)
        out.append((t, v, d))
    return out


def expected_numbers(e: Dict[str, Any]) -> List[float]:
    """Số nhận diện mục (addendum 1): child, typical (trung vị + hai đầu), k của comparison, N của 'about N%' trong model_reliance."""
    out = [v for _, v, _ in _tokens(str(e.get("child") or ""))[:1]]
    out += [v for _, v, _ in _tokens(str(e.get("typical") or ""))]
    k = re.search(r"\d+", str(e.get("comparison") or ""))
    if k:
        out.append(float(k.group(0)))
    mr = re.search(r"about\s+(\d+(?:[.,]\d+)?)\s*%", str(e.get("model_reliance") or ""), re.I)
    if mr:
        out.append(float(mr.group(1).replace(",", ".")))
    return out


OF_N = re.compile(r"(\d+)\s*(?:of|/)\s*\d+", re.I)


def has_V(sent_nocode: str, exp: Sequence[float], match: str = "round", signed: bool = False) -> bool:
    sent_nocode = OF_N.sub(r"\1", sent_nocode)       # researcher: N của "K of N" bị loại khỏi token câu (N chung cả ca)
    for t, v, d in _tokens(sent_nocode):
        for f in exp:
            if match == "dist":
                dd = D.dist(t, abs(f))
                if dd is not None and dd <= 1:
                    return True
            elif signed:
                if abs(round(f, d) - v) < 1e-9:
                    return True
            elif abs(round(abs(f), d) - abs(v)) < 1e-9:
                return True
    return False


def has_D(sent_nocode: str) -> bool:
    if D.EQUIV.search(sent_nocode) or D.LINK_POS.search(sent_nocode) or D.LINK_DEV.search(sent_nocode) \
            or D.LINK_NONE.search(sent_nocode) or D.RANK.search(sent_nocode):
        return True
    words = re.findall(r"[a-z']+", sent_nocode.lower())
    return any(D._word_is(w, D.CMP_UP) or D._word_is(w, D.CMP_DOWN) for w in words)


def score_report(report: Dict[str, Any], variant: str = "main") -> Dict[str, Any]:
    cfg = VARIANTS[variant]
    items = [e for e in report.get("evidence", []) if isinstance(e, dict)]
    by_id = {e["id"]: e for e in items}
    exp = {i: expected_numbers(e) for i, e in by_id.items()}
    seen: set = set()
    two: set = set()
    invalid_set: set = set()
    invalid_raw = 0
    for f in cfg["fields"]:
        for unit in _strings(report.get(f)):
            for a, b in D.sentence_spans(unit):
                sent = unit[a:b]
                codes = D.CITE.findall(sent)
                if not codes:
                    continue
                distinct = list(dict.fromkeys(codes))
                invalid_set.update(c for c in codes if c not in by_id)
                invalid_raw += sum(1 for c in codes if c not in by_id)
                if cfg["single"] and len(distinct) != 1:
                    continue
                valid = [c for c in distinct if c in by_id]
                seen.update(valid)
                nc = re.sub(r"\s+", " ", D.CITE.sub(" ", sent)).strip()      # addendum 3: chuẩn hoá khoảng trắng trước khi khớp V/D
                if not valid or not has_D(nc):
                    continue
                for c in valid:
                    if c not in two and has_V(nc, exp[c], cfg["match"], cfg["signed"]):
                        two.add(c)
    s = {i: (2 if i in two else 1 if i in seen else 0) for i in by_id}
    return {"s": s, "invalid_cites": len(invalid_set), "invalid_cites_raw": invalid_raw}


# ------------------------------------------------------------------ tổng hợp
def load_reports() -> Dict[str, Dict[str, Any]]:
    return json.loads(REPORTS_PATH.read_text())


def item_rows(reports: Dict[str, Dict[str, Any]], variant: str) -> List[Dict[str, Any]]:
    rows = []
    for sid in sorted(reports, key=lambda x: int(x)):
        rep = reports[sid]
        res = score_report(rep, variant)
        for e in rep["evidence"]:
            g, sub = group_of(e)
            rows.append({"subject": sid, "source": rep["source"], "id": e["id"], "feature": e["feature"], "channel": channel_of(e),
                         "group": g, "subgroup": sub, "added": bool(e.get("added")), "in_model": bool(e.get("in_model")),
                         "measurable": bool(expected_numbers(e)), "s": res["s"][e["id"]], "invalid_cites_case": res["invalid_cites"], "invalid_cites_raw_case": res["invalid_cites_raw"]})
    return rows


def case_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    a = sum(r["s"] >= 1 for r in rows)
    x = sum(r["s"] == 2 for r in rows)
    return {"n": n, "A": a / n, "X": x / n, "XA": (x / a) if a else float("nan"), "n0": n - a, "n1": a - x, "n2": x, "all_cited": a == n}


def boot_mean(vals: Sequence[float], seed: int = SEED, reps: int = B) -> Dict[str, Any]:
    v = np.array([x for x in vals], dtype=float)
    ok = ~np.isnan(v)
    n = len(v)
    if n == 0 or not ok.any():
        return {"mean": None, "ci95": None, "n_cases": int(ok.sum())}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    vv = np.where(ok, v, 0.0)
    cnt = ok[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = vv[idx].sum(1) / cnt
    m = m[cnt > 0]
    return {"mean": float(v[ok].mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], "n_cases": int(ok.sum())}


def strata_for(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Phân tầng nhóm × kênh × loại báo cáo. Nhóm: M, M-core, M-loc, M-net, A, A-la, N."""
    def members(grp: str, r: Dict[str, Any]) -> bool:
        if grp in ("M", "A", "N"):
            return r["group"] == grp
        return r["subgroup"] == grp
    out = []
    for grp in ("M", "M-core", "M-loc", "M-net", "A", "A-la", "N"):
        for ch in ("Pupil", "Gaze", "Behavior"):
            for src in ("llm", "template", "all"):
                sel = [r for r in rows if members(grp, r) and r["channel"] == ch and (src == "all" or r["source"] == src)]
                per_case = defaultdict(list)
                for r in sel:
                    per_case[r["subject"]].append(r)
                cm = {sid: case_metrics(v) for sid, v in sorted(per_case.items())}
                entry: Dict[str, Any] = {"group": grp, "channel": ch, "source": src, "n_cases": len(cm), "n_items": len(sel),
                                         "n_s0": sum(c["n0"] for c in cm.values()), "n_s1": sum(c["n1"] for c in cm.values()),
                                         "n_s2": sum(c["n2"] for c in cm.values()),
                                         "n_cases_all_items_cited": sum(c["all_cited"] for c in cm.values())}
                if not cm:
                    entry["note"] = "rỗng"
                else:
                    for k in ("A", "X", "XA"):
                        entry[k] = boot_mean([c[k] for c in cm.values()])
                    if src == "template":
                        entry["note"] = "template n nhỏ: chỉ mô tả, KTC rộng"
                out.append(entry)
    return out


# ------------------------------------------------------------------ so Gate 2 (§5)
def _rank(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(x)


def _spear(x: np.ndarray, y: np.ndarray) -> float:
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    rx, ry = _rank(x), _rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def _kendall(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import kendalltau
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(kendalltau(x, y).statistic)


def _partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    if np.ptp(x) == 0 or np.ptp(y) == 0 or np.ptp(z) == 0:
        return float("nan")
    rx, ry, rz = _rank(x), _rank(y), _rank(z)
    def resid(a):
        A = np.vstack([np.ones_like(rz), rz]).T
        coef, *_ = np.linalg.lstsq(A, a, rcond=None)
        return a - A @ coef
    ex, ey = resid(rx), resid(ry)
    if np.ptp(ex) < 1e-12 or np.ptp(ey) < 1e-12:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def boot_stat(fn, arrays: Sequence[np.ndarray], seed: int = SEED, reps: int = B) -> Dict[str, Any]:
    n = len(arrays[0])
    est = fn(*arrays)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays])
        if not math.isnan(v):
            vals.append(v)
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None
    return {"est": None if math.isnan(est) else est, "ci95": ci, "n_boot_valid": len(vals), "n": n}


def gate2_compare(rows: Sequence[Dict[str, Any]], reports: Dict[str, Any]) -> Dict[str, Any]:
    g2 = {r["subject"]: r for r in csv.DictReader(ERASER_PATH.open())}
    out: Dict[str, Any] = {"eraser_per_case_sha1": sha8(str(ERASER_PATH)), "channels": {}}
    all_ratio = []
    for ch, agent in AGENT_OF.items():
        per_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            if r["group"] == "M" and r["subgroup"] in ("M-core", "M-loc") and r["channel"] == ch:
                per_case[r["subject"]].append(r)
        recs = []
        missing_g2 = ncited0 = 0
        for sid, rs in sorted(per_case.items()):
            cm = case_metrics(rs)
            row = g2.get(sid)
            def f(k):
                try:
                    return float(row[f"{agent}_{k}"])
                except (TypeError, ValueError, KeyError):
                    return float("nan")
            comp, suff, nc = (f("comp"), f("suff"), f("n_cited")) if row else (float("nan"),) * 3
            if math.isnan(comp) or math.isnan(suff):
                missing_g2 += 1
            if nc == 0:
                ncited0 += 1
            recs.append({"subject": sid, "A_M": cm["A"], "X_M": cm["X"], "nM": cm["n"], "comp": comp, "suff": suff, "n_cited": nc})
        ok = [r for r in recs if not (math.isnan(r["comp"]) or math.isnan(r["suff"]))]
        if recs and not ok:
            print(f"CẢNH BÁO: kênh {ch}: mọi (ca, kênh) có Gate 2 = NA (kiểm tên cột eraser_per_case.csv)", file=sys.stderr)
        arr = lambda k: np.array([r[k] for r in ok], dtype=float)
        res: Dict[str, Any] = {"n_case_channel": len(recs), "n_with_gate2": len(ok), "n_gate2_NA": missing_g2, "n_gate2_ncited_0_with_coverage": ncited0,
                               "frac_A_M_eq_1": {"n": sum(r["A_M"] == 1 for r in recs), "of": len(recs)}, "stats": {}}
        if len(ok) >= 5:
            for cov in ("A_M", "X_M"):
                for tgt in ("comp", "suff"):
                    for name, fn, extra in (("spearman", _spear, None), ("kendall_tau", _kendall, None), ("partial_spearman_ctrl_nM", _partial, "nM")):
                        arrays = [arr(cov), arr(tgt)] + ([arr(extra)] if extra else [])
                        res["stats"][f"{name}({cov},{tgt})"] = boot_stat(fn, arrays)
                res["stats"][f"spearman({cov},n_cited)"] = boot_stat(_spear, [arr(cov), arr("n_cited")])
            res["stats"]["spearman(nM,n_cited)"] = boot_stat(_spear, [arr("nM"), arr("n_cited")])
        # cặp ca có comp xấp xỉ bằng nhau nhưng X khác nhau
        eq = diffX = 0
        for i in range(len(ok)):
            for j in range(i + 1, len(ok)):
                if abs(ok[i]["comp"] - ok[j]["comp"]) < 1e-9:
                    eq += 1
                    diffX += ok[i]["X_M"] != ok[j]["X_M"]
        res["pairs_comp_equal"] = eq
        res["pairs_comp_equal_X_differs"] = diffX
        out["channels"][ch] = res
        all_ratio += [r["A_M"] == 1 for r in recs]
    out["frac_A_M_eq_1_all_case_channel"] = {"n": int(sum(all_ratio)), "of": len(all_ratio)}
    return out


# ------------------------------------------------------------------ chạy
def selftest() -> None:
    ev = [
        {"id": "E1", "domain": "Pupil response (mental effort)", "feature": "pupil_x", "child": "97%", "typical": "68% (most between 54% and 85%)",
         "comparison": "higher than 17 of 17 control children", "model_reliance": None, "n_trials": None, "added": False, "in_model": True},
        {"id": "E2", "domain": "Eye movements while viewing the dots", "feature": "gaze_x", "child": "151 units", "typical": "159 units (most between 42 units and 285 units)",
         "comparison": "lower than 10 of 17 control children", "model_reliance": None, "n_trials": None, "added": True, "in_model": False},
        {"id": "E3", "domain": "Memory and responses", "feature": "behav_x", "child": "0.45", "typical": "0.52 (most between 0.30 and 0.70)",
         "comparison": "lower than 4 of 17 control children", "model_reliance": None, "n_trials": 20, "added": False, "in_model": True},
    ]
    rep = {"evidence": ev, "summary": "The pupil widened more (97% against 68%) [E1]. Another sentence mentions only the item [E2]. Bogus code [E99].",
           "observations": [{"domain": "x", "text": "The child was lower than usual (151 units against 159 units) [E2]."}], "against": []}
    r = score_report(rep)
    assert r["s"] == {"E1": 2, "E2": 2, "E3": 0} and r["invalid_cites"] == 1 and r["invalid_cites_raw"] == 1, r
    rep2 = dict(rep, summary="The pupil [E1]. Item [E2].", observations=[])
    assert score_report(rep2)["s"] == {"E1": 1, "E2": 1, "E3": 0}
    assert score_report(dict(rep, summary="", observations=[]))["s"] == {"E1": 0, "E2": 0, "E3": 0}
    rep3 = dict(rep, summary=rep["summary"] * 3)
    assert score_report(rep3)["s"] == r["s"]
    rep4 = dict(rep, summary="Values were 151 units against 159 units and higher than before [E1][E3].", observations=[])
    assert score_report(rep4)["s"] == {"E1": 1, "E2": 0, "E3": 1}      # số của E2 không làm E1/E3 lên 2
    ev_k = [dict(ev[0], id="E1", child="55%", typical="60%", comparison="higher than 17 of 18 control children"),
            dict(ev[0], id="E2", child="12%", typical="13%", comparison="lower than 3 of 18 control children")]
    rep5 = {"evidence": ev_k, "summary": "The measure was higher than usual (12% against 13%) in 3 of 17 children [E2][E1]."}
    assert score_report(rep5)["s"] == {"E1": 1, "E2": 2}, score_report(rep5)
    rep6 = {"evidence": [dict(ev_k[0]), dict(ev_k[1], comparison="lower than 9 of 17 control children")],
            "summary": "It was higher than 5 of 17 control children [E1]. Another item, 9 of 17 and higher [E2]."}
    assert score_report(rep6)["s"] == {"E1": 1, "E2": 2}, score_report(rep6)       # "of 17": N không nhận diện mục
    rep7 = {"evidence": ev, "summary": "The  pupil   was  higher   than   usual (97%   against 68%)\t[E1]."}
    assert score_report(rep7)["s"]["E1"] == 2 and score_report(dict(rep7, summary=rep7["summary"].replace("  ", " ")))["s"]["E1"] == 2
    assert score_report({"evidence": ev, "summary": "Changed  little (97% against 68%) [E1]."})["s"]["E1"] == 2   # EQUIV với khoảng trắng đôi
    assert group_of(ev[1]) == ("A", None) and group_of(ev[2]) == ("M", "M-loc")
    print("selftest ok")


def check_case_set(ids):
    """R6-P5: N hợp lệ phải khớp một trong hai tập: 50 ca của Board đóng băng (cases.json 25b56f1a) hoặc 31 ca dev của split v3.
    Công thức metric không đổi; chỉ kiểm tập đầu vào. Trả (tên_tập, N)."""
    ids = set(ids)
    frozen = set(json.loads((TRACE / "cases.json").read_text()).keys())
    dev = set(json.loads((REPO / "reports" / "R6_split_dev_heldout_v3_20261201.json").read_text())["dev"])
    if ids == frozen and len(frozen) == 50:
        return "board50", 50
    if ids == dev and len(dev) == 31:
        return "dev31", 31
    raise SystemExit(f"tập ca không hợp lệ cho EC: N={len(ids)} (chỉ chấp nhận 50 Board đóng băng hoặc 31 dev)")


def main() -> None:
    global REPORTS_PATH, ERASER_PATH, OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=REPORTS_PATH)
    ap.add_argument("--eraser", type=Path, default=ERASER_PATH)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    REPORTS_PATH, ERASER_PATH = a.reports, a.eraser
    OUT_DIR = a.out if a.out else HERE / "out_EC"
    if a.selftest:
        selftest()
        return
    check_pins()
    reports = load_reports()
    case_set, n_cases = check_case_set(set(reports))   # R6-P5: N tham số hoá (50 Board đóng băng hoặc 31 dev arm)
    if a.dry:
        c = Counter()
        for rep in reports.values():
            for e in rep["evidence"]:
                g, sub = group_of(e)
                c[(g, sub, channel_of(e), rep["source"])] += 1
        print("pins ok; 50 ca;", sum(c.values()), "mục")
        for k in sorted(c, key=str):
            print(k, c[k])
        return
    if not a.run:
        raise SystemExit("cần --selftest | --dry | --run")
    outdir = OUT_DIR
    outdir.mkdir(exist_ok=True)
    summary: Dict[str, Any] = {"pins": {Path(p).name: h for p, h in PINS.items()}, "inputs_sha8": {"reports": sha8(str(REPORTS_PATH)), "eraser_per_case": sha8(str(ERASER_PATH)), "case_set": check_case_set(set(reports))[0]}, "seed": SEED, "bootstrap": B, "variants": {}}
    for v in VARIANTS:
        rows = item_rows(reports, v)
        with (outdir / f"ec_items_{v}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        summary["variants"][v] = {"strata": strata_for(rows),
                                  "s_counts": dict(Counter(r["s"] for r in rows)),
                                  "invalid_cites_distinct_per_case_total": sum({r["subject"]: r["invalid_cites_case"] for r in rows}.values()),
                                  "invalid_cites_raw_total": sum({r["subject"]: r["invalid_cites_raw_case"] for r in rows}.values())}
        if v == "main":
            summary["variants"]["measurable"] = {"note": "X, X|A trên mục có >= 1 số riêng (addendum 3), mô tả", "strata": strata_for([r for r in rows if r["measurable"]])}
            um = Counter((r["group"], r["subgroup"], r["channel"], r["source"]) for r in rows if not r["measurable"])
            summary["unmeasurable_items"] = {"total": sum(um.values()), "by_group_channel_source": [{"group": k[0], "subgroup": k[1], "channel": k[2], "source": k[3], "n": n} for k, n in sorted(um.items(), key=str)]}
            summary["gate2"] = gate2_compare(rows, reports)
            nocmp = [(sid, e["id"]) for sid, rep in reports.items() for e in rep["evidence"] if not re.search(r"\d", str(e.get("comparison") or ""))]
            sm = {(r["subject"], r["id"]): r["s"] for r in rows}
            summary["items_without_comparison_k"] = {"n": len(nocmp), "s_counts": dict(Counter(sm[k] for k in nocmp)), "items": [list(k) for k in nocmp]}
    (outdir / "ec_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print("ghi", outdir)


if __name__ == "__main__":
    main()
