"""R6-P6 (dev2): phần THUẦN của Gate 3 Importance-weighted Evidence Coverage — stdlib. Giao diện: INTERFACE_gate23_baseline.md §2.
w_i = |Δ_i| (Δ_i = m_j(x) − m_j(x với cột i→ref), một mục); s_i ∈ {0,1,2} (0 không nêu, 1 nêu, 2 nêu và giải thích). A_w = Σ_{s≥1} w / Σ w; X_w = Σ_{s=2} w / Σ w; Σ w ≤ 1e-12 → không xác định."""
from __future__ import annotations
from typing import Any, Dict, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from . import gate2_core as G2
EPS = 1e-12


def importance(model_fn, x: Dict[str, float], ref: Dict[str, float], cols) -> Dict[str, float]:
    j = G2.j_of(model_fn, x); m0 = G2._mj(model_fn, x, j)
    return {c: abs(m0 - G2._mj(model_fn, {**x, c: ref[c]}, j)) for c in sorted(set(cols) & set(ref))}


def iw_coverage(w: Dict[str, float], s: Dict[str, int]) -> Dict[str, Any]:
    tot = sum(max(0.0, float(v)) for v in w.values())
    if tot <= EPS:
        return {"A_w": None, "X_w": None, "defined": False}
    a = sum(max(0.0, float(v)) for k, v in w.items() if int(s.get(k, 0)) >= 1) / tot
    xw = sum(max(0.0, float(v)) for k, v in w.items() if int(s.get(k, 0)) == 2) / tot
    return {"A_w": a, "X_w": xw, "defined": True}


def selftest() -> None:
    w = {"E1": 2.0, "E2": 5.0, "E3": 1.0}
    r = iw_coverage(w, {"E1": 2, "E2": 1, "E3": 0}); assert abs(r["A_w"] - 7 / 8) < 1e-12 and abs(r["X_w"] - 2 / 8) < 1e-12 and r["defined"]
    assert iw_coverage(w, {"E1": 2, "E2": 2, "E3": 2}) == {"A_w": 1.0, "X_w": 1.0, "defined": True} and iw_coverage(w, {})["A_w"] == 0.0
    assert iw_coverage({"E1": 0.0, "E2": 1e-13}, {"E1": 2}) == {"A_w": None, "X_w": None, "defined": False} and iw_coverage({}, {})["defined"] is False
    assert iw_coverage(w, {"E1": 2, "E2": 1, "E3": 0})["X_w"] <= iw_coverage(w, {"E1": 2, "E2": 1, "E3": 0})["A_w"]
    # đơn điệu: nêu thêm một mục không làm A_w giảm; xoá trọng số một mục chưa nêu làm A_w tăng
    assert iw_coverage(w, {"E1": 1, "E2": 1, "E3": 1})["A_w"] >= iw_coverage(w, {"E1": 1, "E2": 1})["A_w"]
    # importance trên mô hình tuyến tính f = 0.4 + 0.3a + 0.2b − 0.1c: w = |trọng số × (x − ref)|
    f = lambda z: 0.4 + 0.3 * z["a"] + 0.2 * z["b"] - 0.1 * z["c"]
    iw = importance(f, {"a": 1.0, "b": 1.0, "c": 0.5}, {"a": 0.2, "b": 0.0, "c": 0.0}, ["a", "b", "c", "khong-co"])
    assert set(iw) == {"a", "b", "c"} and abs(iw["a"] - 0.24) < 1e-9 and abs(iw["b"] - 0.2) < 1e-9 and abs(iw["c"] - 0.05) < 1e-9
    # đáp án tay f(x)=x_a: chỉ a có trọng số
    g = lambda z: z["a"]; iw2 = importance(g, {"a": 0.8, "b": 0.5}, {"a": 0.0, "b": 0.0}, ["a", "b"]); assert abs(iw2["a"] - 0.8) < 1e-12 and iw2["b"] == 0.0
    assert iw_coverage(iw2, {"a": 2, "b": 0}) == {"A_w": 1.0, "X_w": 1.0, "defined": True} and iw_coverage(iw2, {"a": 0, "b": 2})["A_w"] == 0.0
    print("iw_core selftest OK")


if __name__ == "__main__":
    selftest()
