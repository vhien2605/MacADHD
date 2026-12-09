"""ERASER (DeYoung et al., ACL 2020, §4.2 Eq. 1–3) trên NHÁNH FEATURE của Board 1b.

    macadhd/.venv/bin/python -B pipelines/xai/fas1b/eraser_1b.py

Câu hỏi của cửa này: các đặc trưng mà báo cáo dẫn (mã E) có thật sự là lý do
mô hình đặc trưng cho điểm nguy cơ không? KHÔNG trả lời câu "toàn bộ Board có
trung thành không", vì nhánh seq-net (pha) không bị can thiệp — xem mục NA.

Vì sao chạy được đúng model
---------------------------
`agents/specialist.py` fit tất định: StratifiedGroupKFold(5, shuffle, seed 40)
trên `features_v2_nowisc.csv`, rồi mỗi bucket fit 3 pipeline sklearn
(Pupillometry/Behavioral: RandomForest random_state=42; Oculomotor:
LogisticRegression). Module này dựng lại đúng các fold đó, fit lại đúng
`fit_agent`, và kiểm chứng từng ca bằng `feature_model_score` (Pupillometry)
hoặc `risk_score` (hai kênh còn lại) của trace. Nếu sai lệch > 1e-3 thì cửa
tự báo NA, không xuất số.

Can thiệp
---------
r = tập feature được báo cáo dẫn mã E trong observations/against/other_observations.
Thay feature bằng median của trẻ đối chứng trong fold train (cùng thang dữ liệu;
không đụng cột tuổi — tuổi chỉ là biến hiệu chỉnh). Đây là replacement hợp miền
theo giá trị tham chiếu, không phải "xóa vật lý" hay can thiệp nhân quả.

  Comp = m(x)_j − m(x \\ r)_j          (lớn hơn = bỏ rationale làm rớt điểm)
  Suff = m(x)_j − m(r)_j               (nhỏ hơn = giữ riêng rationale vẫn đủ điểm)

j là lớp mô hình dự đoán TRƯỚC can thiệp; m_j là xác suất lớp đó (với ca
low-risk, m_j = 1 − p). Baseline: random cùng cỡ |r|, 100 lần, lấy trung bình;
so bằng Wilcoxon signed-rank theo trẻ, kèm bootstrap theo trẻ.

Phạm vi / NA
------------
- Nhánh feature: cửa này. Mỗi kênh báo riêng + gộp trung bình 3 xác suất.
- Nhánh seq-net (các claim "pha"): KHÔNG can thiệp, vì chưa có chính sách thay
  chuỗi thời gian hợp miền; các claim pha được đếm và báo NA riêng.
- Board dùng phân vị `cohort_percentile`, không phải xác suất hiệu chuẩn. Vì
  vậy cửa này báo trên thang xác suất của model đặc trưng và gọi đúng tên
  "ERASER-style score sensitivity", không gọi là xác suất ADHD đã hiệu chuẩn.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["MASADHD_PUPIL_SEQ"] = ""          # chỉ nhánh feature; seq báo NA riêng
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PIPE = ROOT / "pipelines" / "pipeline1b_choi_only"
for p in (str(HERE), str(PIPE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import doc_1b as D  # noqa: E402
import nguon_1b as N  # noqa: E402
from agents.specialist import AGENTS, fit_agent  # noqa: E402
from scripts._bench import load_features  # noqa: E402

AGENT_ORDER = ("Pupillometry", "Oculomotor", "Behavioral")
TRACE = PIPE / "outputs" / "exp_mas_trace" / "nemotron35_choi_shape"


def _cited_features(case: Dict[str, Any]) -> List[str]:
    """Feature thật sự được văn báo cáo dẫn mã E (không lấy cả gói bằng chứng)."""
    out: List[str] = []
    for sec in ("observations", "against", "other_observations"):
        for item in case["report"].get(sec) or []:
            text = item["text"] if isinstance(item, dict) else item
            for eid in D.CITE.findall(text):
                ev = case["C"].get(eid)
                if ev and ev.get("feature") and ev["feature"] not in out:
                    out.append(ev["feature"])
    return out


def _ref_values(df_tr: pd.DataFrame, norms: pd.DataFrame, cols: Sequence[str]) -> Dict[str, float]:
    ref: Dict[str, float] = {}
    for c in cols:
        v = norms[c].median() if c in norms.columns else np.nan
        if not np.isfinite(v):
            v = df_tr[c].median() if c in df_tr.columns else np.nan
        ref[c] = float(v) if np.isfinite(v) else 0.0
    return ref


def _predict(agent, values: Dict[str, Any], mask: Sequence[str], ref: Dict[str, float]) -> float:
    x = {c: values.get(c, np.nan) for c in agent.columns}
    for c in mask:
        x[c] = ref.get(c, 0.0)
    X = np.array([x[c] for c in agent.columns], dtype=float).reshape(1, -1)
    return float(agent.model.predict_proba(X)[0, 1])


def _m(p: float, high: bool) -> float:
    """Xác suất của lớp mô hình đã dự đoán TRƯỚC can thiệp (ERASER dùng cùng j)."""
    return p if high else 1.0 - p


def _boot(vals: Sequence[float], reps: int = 2000, seed: int = 0) -> Dict[str, Optional[float]]:
    vals = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if vals.size == 0:
        return {"lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(vals, size=vals.size, replace=True))) for _ in range(reps)]
    return {"lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)),
            "mean": float(np.mean(vals)), "n": int(vals.size)}


def _wilcox(a: Sequence[float], b: Sequence[float], alternative: str) -> Dict[str, Any]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if d.size == 0 or np.allclose(d, 0):
        return {"p": None, "note": "mọi khác biệt bằng 0"}
    try:
        r = wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
        return {"p": float(r.pvalue), "stat": float(r.statistic), "n": int(d.size)}
    except Exception as exc:                    # mẫu quá nhỏ / toàn 0
        return {"p": None, "note": str(exc)}


def run(reps: int = 100, seed: int = 40, out_dir: Optional[Path] = None) -> Dict[str, Any]:
    out_dir = Path(out_dir) if out_dir else __import__("pathlib").Path(__import__("os").environ.get("FAS1B_OUT", str(HERE / "out")))
    out_dir.mkdir(parents=True, exist_ok=True)

    df, y, groups = load_features(str(PIPE / "data" / "processed" / "features_v2_nowisc.csv"))
    cases_json = json.loads((TRACE / "cases.json").read_text())
    src = N.build()
    cases = src["cases"]

    # dựng lại đúng fold của trace
    rng = np.random.default_rng(seed)
    per_case: List[Dict[str, Any]] = []
    integrity: List[float] = []
    fused_rule: List[float] = []
    phase_claims = 0

    for b, (tr, te) in enumerate(
            StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(
                df.index.to_numpy(), y, groups), 1):
        df_tr, y_tr = df.iloc[tr], y[tr]
        inner = [i for i, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
        agents = {n: fit_agent(df_tr, y_tr, n, inner) for n in AGENT_ORDER}
        norms = df_tr[df_tr.group == "Ctrl"]
        ref_all = {n: _ref_values(df_tr, norms, [c for c in a.columns if c != "age"])
                   for n, a in agents.items()}

        for pos in te:
            sid = f"{int(df.loc[pos].subject):02d}"
            case = cases.get(sid)
            if case is None:
                continue
            trace = cases_json.get(sid)
            if trace is None:
                continue
            values = df.loc[pos].to_dict()
            cited = _cited_features(case)
            phase_claims += sum(1 for c in D.claims_of_report(case["report"], case["C"], case["seq"])
                                if c["kind"] == "phase")

            row: Dict[str, Any] = {"subject": sid, "bucket": b, "n_cited": len(cited)}
            orig_probs: Dict[str, float] = {}
            comp_c, comp_r, suff_c, suff_r = [], [], [], []
            p_wo_all, p_only_all = [], []
            random_wo_by_agent: List[List[float]] = []
            random_only_by_agent: List[List[float]] = []

            for name in AGENT_ORDER:
                agent = agents[name]
                maskable = [c for c in agent.columns if c != "age"]
                cited_ag = [c for c in cited if c in maskable]
                ref = ref_all[name]

                p0 = _predict(agent, values, [], ref)
                # kiểm chứng model dựng lại khớp trace
                rep = next((r for r in trace["specialist_reports"] if r["agent_name"] == name), None)
                if rep is not None:
                    want = rep.get("feature_model_score")
                    if want is None:
                        want = rep.get("risk_score")
                    if want is not None:
                        integrity.append(abs(p0 - float(want)))
                    if name == "Pupillometry" and rep.get("feature_model_score") is not None \
                            and rep.get("seq_net_score") is not None:
                        fused_rule.append(abs(float(rep["risk_score"])
                                              - (float(rep["feature_model_score"]) + float(rep["seq_net_score"])) / 2))

                high = p0 >= 0.5
                m0 = _m(p0, high)
                p_wo = _predict(agent, values, cited_ag, ref)
                rest = [c for c in maskable if c not in set(cited_ag)]
                p_only = _predict(agent, values, rest, ref)
                p_wo_all.append(p_wo)
                p_only_all.append(p_only)
                comp_c.append(m0 - _m(p_wo, high))
                suff_c.append(m0 - _m(p_only, high))

                k = len(cited_ag)
                comp_draws, suff_draws = [], []
                for _ in range(reps):
                    pick = list(rng.choice(maskable, size=min(k, len(maskable)), replace=False)) if k else []
                    wo = _predict(agent, values, pick, ref)
                    only_mask = [c for c in maskable if c not in set(pick)] if k else list(maskable)
                    on = _predict(agent, values, only_mask, ref)
                    comp_draws.append(m0 - _m(wo, high))
                    suff_draws.append(m0 - _m(on, high))
                comp_r.append(float(np.mean(comp_draws)))
                suff_r.append(float(np.mean(suff_draws)))
                # Giữ xác suất từng lần rút để mô hình gộp dùng cùng một lớp j.
                random_wo_by_agent.append([
                    p0 - x if high else p0 + x for x in comp_draws
                ])
                random_only_by_agent.append([
                    p0 - x if high else p0 + x for x in suff_draws
                ])

                orig_probs[name] = p0
                row[f"{name}_p0"] = round(p0, 4)
                row[f"{name}_n_cited"] = k
                row[f"{name}_comp"] = round(comp_c[-1], 4)
                row[f"{name}_comp_random"] = round(comp_r[-1], 4)
                row[f"{name}_suff"] = round(suff_c[-1], 4)
                row[f"{name}_suff_random"] = round(suff_r[-1], 4)

            # Mô hình gộp feature: trung bình 3 xác suất. ERASER yêu cầu giữ
            # CÙNG lớp j do mô hình gộp dự đoán trên x; không được trung bình
            # ba Comp/Suff đã dùng ba lớp j riêng của từng Specialist.
            p_pool = float(np.mean(list(orig_probs.values())))
            high_pool = p_pool >= 0.5
            m_pool = _m(p_pool, high_pool)
            p_wo_pool = float(np.mean(p_wo_all))
            p_only_pool = float(np.mean(p_only_all))
            comp_pool = m_pool - _m(p_wo_pool, high_pool)
            suff_pool = m_pool - _m(p_only_pool, high_pool)
            p_wo_random = np.mean(np.asarray(random_wo_by_agent), axis=0)
            p_only_random = np.mean(np.asarray(random_only_by_agent), axis=0)
            comp_pool_r = float(np.mean([m_pool - _m(float(p), high_pool)
                                         for p in p_wo_random]))
            suff_pool_r = float(np.mean([m_pool - _m(float(p), high_pool)
                                         for p in p_only_random]))
            row.update({"p_pool": round(p_pool, 4), "comp": round(comp_pool, 4),
                        "comp_random": round(comp_pool_r, 4),
                        "suff": round(suff_pool, 4), "suff_random": round(suff_pool_r, 4)})
            per_case.append(row)

    per_case.sort(key=lambda r: int(r["subject"]))
    with (out_dir / "eraser_per_case.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_case[0]))
        w.writeheader()
        w.writerows(per_case)

    def agg(rows: List[Dict[str, Any]], ck: str, rk: str) -> Dict[str, Any]:
        c = [r[ck] for r in rows]
        rr = [r[rk] for r in rows]
        adv = [x - y for x, y in zip(c, rr)]
        return {
            "n": len(rows),
            "comp_cited": _boot(c),
            "comp_random": _boot(rr),
            "comp_advantage": _boot(adv),
            "comp_cited_positive_share": float(np.mean([x > 0 for x in c])),
            "comp_cited_beats_random_share": float(np.mean([x > y for x, y in zip(c, rr)])),
            "wilcoxon_comp": _wilcox(c, rr, "greater"),
        }

    def agg_suff(rows: List[Dict[str, Any]], ck: str, rk: str) -> Dict[str, Any]:
        c = [r[ck] for r in rows]
        rr = [r[rk] for r in rows]
        # Suff nhỏ hơn = giữ riêng rationale sát điểm gốc hơn
        adv = [y - x for x, y in zip(c, rr)]
        return {
            "n": len(rows),
            "suff_cited": _boot(c),
            "suff_random": _boot(rr),
            "suff_advantage": _boot(adv),
            "suff_cited_within_0.05_share": float(np.mean([abs(x) <= 0.05 for x in c])),
            "suff_cited_closer_than_random_share": float(np.mean([abs(x) < abs(y) for x, y in zip(c, rr)])),
            "wilcoxon_suff": _wilcox(c, rr, "less"),
        }

    pooled = {**agg(per_case, "comp", "comp_random"), **agg_suff(per_case, "suff", "suff_random")}
    by_agent = {}
    for name in AGENT_ORDER:
        rows = [r for r in per_case if r.get(f"{name}_n_cited", 0) > 0]
        by_agent[name] = {
            "n_cases": len(rows),
            "mean_n_cited": float(np.mean([r[f"{name}_n_cited"] for r in rows])) if rows else 0.0,
            **agg(rows, f"{name}_comp", f"{name}_comp_random"),
            **agg_suff(rows, f"{name}_suff", f"{name}_suff_random"),
        }

    max_int = max(integrity) if integrity else None
    max_fuse = max(fused_rule) if fused_rule else None
    status = "ok" if (max_int is not None and max_int <= 1e-3) else "NA"
    summary = {
        "gate": "ERASER (nhánh feature)",
        "status": status,
        "scope": ("Các đặc trưng báo cáo dẫn mã E → đầu vào 3 model Specialist, "
                  "can thiệp bằng median trẻ đối chứng của fold train; "
                  "KHÔNG can thiệp nhánh seq-net (pha) và không dùng phân vị Board."),
        "method": {
            "paper": "DeYoung et al., ACL 2020, §4.2 Eq. 1–3",
            "comp": "m(x)_j − m(x\\r)_j",
            "suff": "m(x)_j − m(r)_j",
            "j": "lớp model dự đoán trước can thiệp; m_j là xác suất lớp đó",
            "replacement": "median của trẻ đối chứng trong fold train; không đụng cột tuổi",
            "random_baseline": f"random cùng cỡ |r|, {reps} lần, trung bình",
            "test": "Wilcoxon signed-rank theo trẻ + bootstrap 2.000 lần theo trẻ",
            "label": "ERASER-style score sensitivity trên thang xác suất model đặc trưng",
        },
        "integrity": {
            "max_abs_diff_vs_trace": max_int,
            "n_checked": len(integrity),
            "pass_1e-3": bool(max_int is not None and max_int <= 1e-3),
            "pupil_fusion_rule_max_abs_diff": max_fuse,
            "pupil_fusion_rule": "risk = mean(RF, seq) — kiểm trên 50 ca của artifact này",
        },
        "coverage": {
            "n_cases": len(per_case),
            "n_cited_feature_tokens": int(sum(r["n_cited"] for r in per_case)),
            "n_cases_with_cited_features": int(sum(r["n_cited"] > 0 for r in per_case)),
            "n_phase_claims_not_intervened": phase_claims,
            "note": "claim pha thuộc nhánh seq-net → NA, không tính vào cửa này",
        },
        "pooled": pooled,
        "by_agent": by_agent,
        "na_branches": {
            "seq_net_phase": ("Không can thiệp chuỗi đông tử/gaze thô: chưa có chính sách "
                              "thay thế hợp miền theo pha/tải; mọi claim 'pha' được báo NA."),
        },
    }
    (out_dir / "eraser.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    s = run()
    print(json.dumps(s, ensure_ascii=False, indent=2))
