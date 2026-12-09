"""R6-P6 B4 (dev1, A7): BẢN THAM SỐ HOÁ I/O của gate3_iw/iw_cov.py (logic y hệt; chỉ đổi đường vào/ra và bỏ ghim sha báo cáo, eraser_per_case, bảng ánh xạ).
Đầu vào: --reports, --eraser (eraser_per_case.csv của arm), --map (map_table.csv); đầu ra: --out (một lần, phải chưa tồn tại).
Chạy: macadhd/.venv/bin/python -B iw_arm.py --run [--reports P --eraser E --map M --out D]"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent   # A7: evalharness_g2fix
FAS = HERE.parents[1]                   # thư mục fas1b
sys.path.insert(0, str(FAS))
sys.path.insert(0, str(FAS / "gate3_ec"))
import eraser_1b as E  # noqa: E402  (import read-only; đặt MASADHD_PUPIL_SEQ="" như Gate 2)
import ec_score as EC  # noqa: E402  (read-only)
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold  # noqa: E402

SEED, B = 20261130, 10_000
PINS = {FAS / "eraser_1b.py": "30fff6a0", FAS / "doc_1b.py": "0326be89", FAS / "nguon_1b.py": "a902804c",
        FAS / "gate3_ec" / "ec_score.py": "8a06f550", E.TRACE / "cases.json": "3aaef7fa"}
# A7 (iw_arm): báo cáo, eraser_per_case và bảng ánh xạ là ĐẦU VÀO của arm; sha ghi vào summary
REPORTS_PATH: Path = E.TRACE / "clinical_reports_nemotron_cov_v4.json"
ERASER_PATH: Path = FAS / "out" / "eraser_per_case.csv"
MAP_PATH: Path = FAS / "gate3_iw" / "out_map" / "map_table.csv"
OUT_DIR: Path = HERE / "out_IW"
CHANNEL = {"Pupil": "Pupillometry", "Eye": "Oculomotor", "Memory": "Behavioral"}
SCOPE_AW = {"Behavioral": None, "Oculomotor": {"13", "49"}}      # None = mọi ca
KS = (3, 5, 7)


def sha8(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()[:8]


def check_pins() -> None:
    for p, want in PINS.items():
        got = sha8(p)
        if got != want:
            raise SystemExit(f"sha1 sai: {p} {got} != {want}")


# ------------------------------------------------------------------ thuần (kiểm được bằng selftest)
def metrics_w(w: Sequence[float], s: Sequence[int]) -> Dict[str, Any]:
    n = len(w)
    tot = float(sum(w))
    A = sum(1 for x in s if x >= 1) / n if n else float("nan")
    X = sum(1 for x in s if x == 2) / n if n else float("nan")
    if n == 0 or tot <= 1e-9:
        return {"n": n, "A_w": None, "X_w": None, "A": A, "X": X, "G": None, "sum_w": tot, "defined": False}
    aw = sum(wi for wi, si in zip(w, s) if si >= 1) / tot
    xw = sum(wi for wi, si in zip(w, s) if si == 2) / tot
    return {"n": n, "A_w": aw, "X_w": xw, "A": A, "X": X, "G": A - aw, "sum_w": tot, "defined": True}


def ref_values(df_tr, norms, cols, how: str) -> Dict[str, float]:
    if how == "median":
        return E._ref_values(df_tr, norms, cols)
    ref = {}
    for c in cols:
        v = norms[c].mean() if c in norms.columns else np.nan
        if not np.isfinite(v):
            v = df_tr[c].mean() if c in df_tr.columns else np.nan
        ref[c] = float(v) if np.isfinite(v) else 0.0
    return ref


def delta_items(agent, values: Dict[str, Any], feats: Sequence[str], ref: Dict[str, float]) -> Dict[str, float]:
    """Δ_i = m0 - m(x, i thay bằng ref)_j (j = lớp dự đoán trước can thiệp)."""
    p0 = E._predict(agent, values, [], ref)
    high = p0 >= 0.5
    m0 = E._m(p0, high)
    return {f: m0 - E._m(E._predict(agent, values, [f], ref), high) for f in feats}


def top_k_idx(w: Sequence[float], ids: Sequence[str], k: int) -> List[int]:
    order = sorted(range(len(w)), key=lambda i: (-w[i], int(ids[i][1:])))
    return order[:min(k, len(w))]


# ------------------------------------------------------------------ giao diện bộ test độc lập (dev1)
def score(items) -> Dict[str, Optional[float]]:
    """items = [(w_i, s_i)], w_i = |Δ_i| >= 0. -> {A_w, X_w, A, X, G}; không xác định = None.
    items rỗng: tất cả None; sum w <= 1e-9: A, X xác định, A_w, X_w, G = None (chốt của researcher)."""
    items = list(items)
    if not items:
        return {"A_w": None, "X_w": None, "A": None, "X": None, "G": None}
    r = metrics_w([float(w) for w, _ in items], [int(s) for _, s in items])
    return {"A_w": r["A_w"], "X_w": r["X_w"], "A": r["A"], "X": r["X"], "G": r["G"]}


def weights(model_fn, x: Dict[str, Any], medians: Dict[str, float], cols: Sequence[str]) -> Dict[str, float]:
    """w_c = |m(x)_j - m(x với cột c thay bằng median)_j|; model_fn(dict) -> danh sách xác suất lớp.
    j theo quy ước eraser_1b: nhị phân p1 >= 0,5 thì lớp 1 (m_j = p1, ngược lại 1 - p1); >2 lớp: argmax. Không sửa x."""
    def mj(probs, j):
        return float(probs[j])
    base = list(model_fn(dict(x)))
    j = (1 if float(base[1]) >= 0.5 else 0) if len(base) == 2 else int(np.argmax(base))
    m0 = mj(base, j)
    out = {}
    for c in cols:
        xc = dict(x)
        xc[c] = medians[c]
        out[c] = abs(m0 - mj(list(model_fn(xc)), j))
    return out


# ------------------------------------------------------------------ chạy
def load_map_rows() -> List[Dict[str, str]]:
    return list(csv.DictReader(MAP_PATH.open()))


def dry() -> None:
    check_pins()
    rows = load_map_rows()
    elig = [r for r in rows if r["eligible_in_model_not_added"] == "True"]
    mapped = [r for r in elig if r["mapped_to_model_column"] == "True"]
    print("pins ok;", len(rows), "mục;", len(elig), "đủ điều kiện;", len(mapped), "ánh xạ")
    for ch, cases in SCOPE_AW.items():
        sel = [r for r in mapped if r["channel"] == ch and (cases is None or r["subject"] in cases)]
        print(f"phạm vi A_w {ch}: {len({r['subject'] for r in sel})} ca, {len(sel)} mục")
    for ch in ("Pupillometry", "Oculomotor", "Behavioral"):
        print(f"khả thi {ch}: {len({r['subject'] for r in mapped if r['channel'] == ch})} ca, {sum(r['channel'] == ch for r in mapped)} mục")


def run() -> None:
    check_pins()
    if OUT_DIR.exists():
        raise SystemExit("từ chối: thư mục ra đã tồn tại (chỉ chạy MỘT lần): " + str(OUT_DIR))
    reports = json.loads(REPORTS_PATH.read_text())
    cases_json = json.loads((E.TRACE / "cases.json").read_text())
    src = E.N.build()
    cases = src["cases"]
    df, y, groups = E.load_features(str(E.PIPE / "data" / "processed" / "features_v2_nowisc.csv"))
    map_rows = {(r["subject"], r["id"]): r for r in load_map_rows()}
    g2 = {r["subject"]: r for r in csv.DictReader(ERASER_PATH.open())}
    s_all = {sid: EC.score_report(rep, "main")["s"] for sid, rep in reports.items()}

    cells: List[Dict[str, Any]] = []          # ca-kênh (mọi kênh) cho khả thi + phạm vi
    items_scope: List[Dict[str, Any]] = []
    feas = {ch: {"cpu_seconds": 0.0, "n_predict": 0, "cells_total": 0, "cells_na_integrity": 0, "cells_computed": 0,
                 "items_eligible": 0, "items_mapped": 0, "tau": [], "top_same": 0, "top_defined": 0, "top_total_nodef": 0}
            for ch in ("Pupillometry", "Oculomotor", "Behavioral")}
    mapping_mismatch = []
    for b, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=40).split(df.index.to_numpy(), y, groups), 1):
        df_tr, y_tr = df.iloc[tr], y[tr]
        inner = [i for i, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
        agents = {n: E.fit_agent(df_tr, y_tr, n, inner) for n in E.AGENT_ORDER}
        norms = df_tr[df_tr.group == "Ctrl"]
        refs = {h: {n: ref_values(df_tr, norms, [c for c in a.columns if c != "age"], h) for n, a in agents.items()} for h in ("median", "mean")}
        for pos in te:
            sid = f"{int(df.loc[pos].subject):02d}"
            if sid not in reports:
                continue
            rep, values = reports[sid], df.loc[pos].to_dict()
            cited = set(E._cited_features(cases[sid])) if sid in cases else None
            trace = cases_json.get(sid)
            for name in E.AGENT_ORDER:
                a = agents[name]
                maskable = [c for c in a.columns if c != "age"]
                items = [e for e in rep["evidence"] if CHANNEL[e["domain"].split()[0]] == name]
                elig = [e for e in items if e.get("in_model") and not e.get("added")]
                mapped = [e for e in elig if e["feature"] in maskable and not e["feature"].startswith("choiphase_")]
                for e in elig:                                                  # nhất quán với map_table.csv
                    if (map_rows[(sid, e["id"])]["mapped_to_model_column"] == "True") != (e in mapped):
                        mapping_mismatch.append((sid, e["id"]))
                f = feas[name]
                f["cells_total"] += 1 if elig else 0
                f["items_eligible"] += len(elig)
                f["items_mapped"] += len(mapped)
                if not mapped:
                    continue
                # kiểm lệch p0 so với trace
                p0 = E._predict(a, values, [], refs["median"][name])
                r_tr = next((r for r in (trace or {}).get("specialist_reports", []) if r["agent_name"] == name), None)
                want = None if r_tr is None else (r_tr.get("feature_model_score") if r_tr.get("feature_model_score") is not None else r_tr.get("risk_score"))
                if want is None or abs(p0 - float(want)) > 1e-3:
                    f["cells_na_integrity"] += 1
                    cells.append({"subject": sid, "channel": name, "source": rep["source"], "status": "NA_integrity", "n_E": len(mapped)})
                    continue
                f["cells_computed"] += 1
                feats = [e["feature"] for e in mapped]
                t0 = time.process_time()
                d_med = delta_items(a, values, feats, refs["median"][name])
                d_mean = delta_items(a, values, feats, refs["mean"][name])
                f["cpu_seconds"] += time.process_time() - t0
                f["n_predict"] += 2 * (len(feats) + 1)      # delta_items: 1 + len(feats) lần mỗi ref; hai ref (median, mean)
                w_med = [abs(d_med[x]) for x in feats]
                w_mean = [abs(d_mean[x]) for x in feats]
                if len(feats) >= 2 and np.ptp(w_med) > 0 and np.ptp(w_mean) > 0:
                    from scipy.stats import kendalltau
                    f["tau"].append(float(kendalltau(w_med, w_mean).statistic))
                if max(w_med) > 1e-9 and max(w_mean) > 1e-9:
                    f["top_defined"] += 1
                    mx_med = {i for i, v in enumerate(w_med) if abs(v - max(w_med)) < 1e-12}
                    mx_mean = {i for i, v in enumerate(w_mean) if abs(v - max(w_mean)) < 1e-12}
                    f["top_same"] += bool(mx_med & mx_mean)
                else:
                    f["top_total_nodef"] += 1
                scope = SCOPE_AW.get(name, "none")
                if scope == "none" or (scope is not None and sid not in scope):
                    continue
                # ---- phạm vi A_w/X_w: Behavior 50 ca + Gaze ca 13, 49
                ids = [e["id"] for e in mapped]
                s = [s_all[sid][i] for i in ids]
                w_c = [max(d_med[x], 0.0) for x in feats]
                cell: Dict[str, Any] = {"subject": sid, "channel": name, "source": rep["source"], "status": "ok", "n_E": len(ids)}
                for key, w in (("main", w_med), ("S_a_mean", w_mean), ("S_c_pos", w_c)):
                    cell[key] = metrics_w(w, s)
                for k in KS:
                    idx = top_k_idx(w_med, ids, k)
                    cell[f"S_b_top{k}"] = metrics_w([w_med[i] for i in idx], [s[i] for i in idx])
                # ---- quan hệ Gate 2 (§3)
                cited_ag = [c for c in (cited or []) if c in maskable] if cited is not None else None
                if cited_ag is not None:
                    m0 = E._m(p0, p0 >= 0.5)
                    p_wo = E._predict(a, values, cited_ag, refs["median"][name])
                    comp_here = m0 - E._m(p_wo, p0 >= 0.5)
                    inter = [x for x in cited_ag if x in feats]
                    cell["gate2"] = {"n_cited_ag": len(cited_ag), "n_cited_in_E": len(inter),
                                     "cited_not_in_E": sorted(set(cited_ag) - set(feats)), "E_not_cited": sorted(set(feats) - set(cited_ag)),
                                     "comp_recomputed": comp_here, "comp_csv": float(g2[sid][f"{name}_comp"]), "sum_delta_cited_in_E": sum(d_med[x] for x in inter),
                                     "additive_gap": comp_here - sum(d_med[x] for x in inter)}
                    cell["EC_appearance_vs_gate2"] = {"cited_s0": sum(1 for e in mapped if e["feature"] in cited and s_all[sid][e["id"]] == 0),
                                                       "notcited_s_ge1": sum(1 for e in mapped if e["feature"] not in cited and s_all[sid][e["id"]] >= 1)}
                cells.append(cell)
                tot = sum(w_med)
                for e, wm, wa, wc, si in zip(mapped, w_med, w_mean, w_c, s):
                    items_scope.append({"subject": sid, "channel": name, "source": rep["source"], "id": e["id"], "feature": e["feature"],
                                        "delta_median_signed": round(d_med[e["feature"]], 6), "w_main": round(wm, 6), "w_S_a_mean": round(wa, 6), "w_S_c_pos": round(wc, 6),
                                        "mass_pct_main": round(100 * wm / tot, 3) if tot > 1e-9 else None, "s": si,
                                        "cited_gate2": (e["feature"] in cited) if cited is not None else None})
    assert not mapping_mismatch, mapping_mismatch[:5]
    out = OUT_DIR
    out.mkdir(parents=True)          # chạy MỘT lần: lỗi nếu thư mục ra đã tồn tại
    with (out / "iw_items_scope.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(items_scope[0]))
        w.writeheader()
        w.writerows(sorted(items_scope, key=lambda r: (r["channel"], int(r["subject"]), int(r["id"][1:]))))
    # ---- tổng hợp
    summary: Dict[str, Any] = {"pins": {p.name: h for p, h in PINS.items()}, "inputs_sha8": {"reports": sha8(REPORTS_PATH), "eraser_per_case": sha8(ERASER_PATH), "map_table": sha8(MAP_PATH)}, "seed": SEED, "bootstrap": B, "scope": "Behavior 50 ca; Gaze ca 13, 49", "channels": {}}
    ok_cells = [c for c in cells if c["status"] == "ok"]
    for ch in ("Behavioral", "Oculomotor"):
        sel = [c for c in ok_cells if c["channel"] == ch]
        chs: Dict[str, Any] = {"n_cells_ok": len(sel), "n_cells_NA_integrity": sum(1 for c in cells if c["channel"] == ch and c["status"] != "ok")}
        for key in ("main", "S_a_mean", "S_c_pos", "S_b_top3", "S_b_top5", "S_b_top7"):
            per_src = {}
            for srcn in ("llm", "template", "all"):
                ss = [c for c in sel if srcn == "all" or c["source"] == srcn]
                per_src[srcn] = {"n_cells": len(ss), "n_undefined": sum(1 for c in ss if not c[key]["defined"])}
                for m in ("A_w", "X_w", "A", "X", "G"):
                    per_src[srcn][m] = EC.boot_mean([np.nan if c[key][m] is None else c[key][m] for c in ss]) if ss else None
            chs[key] = per_src
        summary["channels"][ch] = chs
    # bảng mục bị bỏ sót
    missed = [r for r in items_scope if r["s"] == 0]
    summary["missed_items_scope"] = {"n": len(missed), "items": missed}
    # Gate 2: so sánh
    g2rows = [c for c in ok_cells if "gate2" in c]
    summary["gate2_relation"] = {
        "additive_gap_max_abs": max(abs(c["gate2"]["additive_gap"]) for c in g2rows) if g2rows else None,
        "comp_recomputed_vs_csv_max_abs": max(abs(c["gate2"]["comp_recomputed"] - c["gate2"]["comp_csv"]) for c in g2rows) if g2rows else None,
        "cells_with_set_difference": sum(1 for c in g2rows if c["gate2"]["cited_not_in_E"] or c["gate2"]["E_not_cited"]),
        "n_items_cited_not_in_E": sum(len(c["gate2"]["cited_not_in_E"]) for c in g2rows),
        "n_items_E_not_cited": sum(len(c["gate2"]["E_not_cited"]) for c in g2rows),
        "EC_appearance_vs_gate2": {"cited_s0": sum(c["EC_appearance_vs_gate2"]["cited_s0"] for c in g2rows), "notcited_s_ge1": sum(c["EC_appearance_vs_gate2"]["notcited_s_ge1"] for c in g2rows)},
        "per_cell": [{"subject": c["subject"], "channel": c["channel"], **c["gate2"]} for c in g2rows]}
    # bảng bất đồng + Spearman mô tả (Behavior)
    dis = {}
    for ch in ("Behavioral", "Oculomotor"):
        sel = [c for c in ok_cells if c["channel"] == ch and c["main"]["defined"] and "gate2" in c]
        if len(sel) >= 3:
            comp = np.array([c["gate2"]["comp_csv"] for c in sel])
            aw = np.array([c["main"]["A_w"] for c in sel])
            rc, ra = EC._rank(comp), EC._rank(aw)
            order = sorted(range(len(sel)), key=lambda i: -abs(rc[i] - ra[i]))
            dis[ch] = {"n": len(sel), "spearman_comp_vs_A_w": EC.boot_stat(EC._spear, [comp, aw]) if len(sel) >= 5 else None,
                       "top_disagreements": [{"subject": sel[i]["subject"], "comp_csv": float(comp[i]), "A_w": float(aw[i]), "rank_comp": float(rc[i]), "rank_A_w": float(ra[i]),
                                              "missed": [(r["id"], r["feature"], r["w_main"], r["mass_pct_main"]) for r in missed if r["subject"] == sel[i]["subject"] and r["channel"] == ch]}
                                             for i in order[:10]]}
    summary["disagreement_vs_gate2"] = dis
    # khả thi
    ft = {}
    for ch, f in feas.items():
        ft[ch] = {"cells_with_eligible": f["cells_total"], "cells_computed": f["cells_computed"], "cells_NA_integrity": f["cells_na_integrity"],
                  "items_eligible": f["items_eligible"], "items_mapped": f["items_mapped"],
                  "mapped_ratio": f["items_mapped"] / f["items_eligible"] if f["items_eligible"] else None,
                  "cpu_seconds": f["cpu_seconds"], "n_predict_calls_approx": f["n_predict"],
                  "kendall_tau_median_vs_mean": {"n_cells": len(f["tau"]), "mean": float(np.mean(f["tau"])) if f["tau"] else None},
                  "heaviest_item_same": {"same": f["top_same"], "defined": f["top_defined"], "undefined_all_zero": f["top_total_nodef"]}}
    summary["feasibility"] = ft
    summary["pupil_network_items_not_mapped"] = sum(1 for r in load_map_rows() if r["channel"] == "Pupillometry" and r["eligible_in_model_not_added"] == "True" and r["mapped_to_model_column"] != "True")
    allr = load_map_rows()
    summary["gate2_vs_eligible_all_items"] = {"cited_not_eligible_mapped": sum(1 for r in allr if r["cited_by_gate2"] == "True" and not (r["eligible_in_model_not_added"] == "True" and r["mapped_to_model_column"] == "True")),
                                              "eligible_mapped_not_cited": sum(1 for r in allr if r["eligible_in_model_not_added"] == "True" and r["mapped_to_model_column"] == "True" and r["cited_by_gate2"] != "True")}
    (out / "iw_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float) + "\n")
    for fp in out.iterdir():
        fp.chmod(0o444)
    out.chmod(0o555)
    print("ghi", out, "(a-w)")


# ------------------------------------------------------------------ selftest (tổng hợp)
def selftest() -> None:
    # metrics_w
    r = metrics_w([1, 1, 1, 1], [2, 1, 0, 0])
    assert abs(r["A_w"] - r["A"]) < 1e-12 and abs(r["X_w"] - r["X"]) < 1e-12
    r1, r2 = metrics_w([3, 1, 2], [2, 0, 1]), metrics_w([30, 10, 20], [2, 0, 1])
    assert abs(r1["A_w"] - r2["A_w"]) < 1e-12 and abs(r1["A_w"] - 5 / 6) < 1e-12 and r1["X_w"] <= r1["A_w"] <= 1
    assert metrics_w([0, 0], [2, 0])["A_w"] is None and not metrics_w([0, 0], [2, 0])["defined"]
    assert metrics_w([5, 0], [0, 1])["A_w"] == 0.0 and metrics_w([0, 5], [1, 0])["A_w"] == 0.0 and metrics_w([0, 5], [0, 1])["A_w"] == 1.0
    assert metrics_w([1, 4], [2, 0])["A_w"] == 0.2 and metrics_w([1, 0.0], [0, 2])["A_w"] == 0.0
    assert metrics_w([2, 1], [2, 1])["X_w"] == 2 / 3 and metrics_w([2, 1], [1, 1])["A_w"] == 1.0
    assert top_k_idx([1.0, 3.0, 3.0, 2.0], ["E1", "E2", "E3", "E4"], 2) == [1, 2] and len(top_k_idx([1, 2], ["E1", "E2"], 7)) == 2
    # Δ: logistic toàn tay
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression()
    lr.classes_ = np.array([0, 1]); lr.coef_ = np.array([[1.5, 0.0, -0.8]]); lr.intercept_ = np.array([0.2])
    ag = SimpleNamespace(columns=["a", "b", "c"], model=lr)
    vals, ref = {"a": 2.0, "b": 5.0, "c": 1.0}, {"a": 0.5, "b": 0.0, "c": 0.0}
    sig = lambda z: 1 / (1 + math.exp(-z))
    p0 = sig(0.2 + 3.0 - 0.8)
    d = delta_items(ag, vals, ["a", "b", "c"], ref)
    assert abs(d["a"] - (p0 - sig(0.2 + 0.75 - 0.8))) < 1e-12 and abs(d["b"]) < 1e-12
    assert abs(d["c"] - (p0 - sig(0.2 + 3.0 - 0.0))) < 1e-12                      # p0 >= 0,5 => j = ADHD; Δ_c âm
    ag2 = SimpleNamespace(columns=["c", "b", "a"], model=type("M", (), {"predict_proba": lambda s, X: lr.predict_proba(X[:, [2, 1, 0]])})())
    d2 = delta_items(ag2, vals, ["a", "b", "c"], ref)
    assert all(abs(d[k] - d2[k]) < 1e-12 for k in d)                              # ổn định theo thứ tự cột
    # cây độ sâu 1
    from sklearn.tree import DecisionTreeClassifier
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]]); yy = np.array([0, 0, 1, 1])
    tr = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, yy)
    ag3 = SimpleNamespace(columns=["u", "v"], model=tr)
    d3 = delta_items(ag3, {"u": 3.0, "v": 1.0}, ["u", "v"], {"u": 0.0, "v": 0.0})
    assert abs(d3["u"] - 1.0) < 1e-12 and abs(d3["v"]) < 1e-12                    # tay: p0=1, thay u->0 => p=0 => Δ=1; v không phân tách
    mf = lambda dd: list(lr.predict_proba(np.array([[dd["a"], dd["b"], dd["c"]]]))[0])
    wd = weights(mf, vals, ref, ["a", "b", "c"])
    assert all(abs(wd[k] - abs(d[k])) < 1e-12 for k in d) and vals == {"a": 2.0, "b": 5.0, "c": 1.0}
    assert score([]) == {k: None for k in ("A_w", "X_w", "A", "X", "G")}
    sc = score([(0.0, 2), (0.0, 0)])
    assert sc["A_w"] is None and sc["G"] is None and sc["A"] == 0.5 and sc["X"] == 0.5
    assert score([(1e-9, 2)])["A_w"] is None
    print("selftest ok")


def main() -> None:
    global REPORTS_PATH, ERASER_PATH, MAP_PATH, OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=REPORTS_PATH)
    ap.add_argument("--eraser", type=Path, default=ERASER_PATH)
    ap.add_argument("--map", type=Path, default=MAP_PATH)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    REPORTS_PATH, ERASER_PATH, MAP_PATH = a.reports, a.eraser, a.map
    OUT_DIR = a.out if a.out else HERE / "out_IW"
    if a.selftest:
        selftest()
    elif a.dry:
        dry()
    elif a.run:
        run()
    else:
        raise SystemExit("cần --selftest | --dry | --run")


if __name__ == "__main__":
    main()
