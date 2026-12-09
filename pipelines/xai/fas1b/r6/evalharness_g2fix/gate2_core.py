"""R6-P6 (dev2): phần THUẦN của Gate 2 (ERASER Comp/Suff, DeYoung+ 2020 §4.2; thích ứng: thay bằng giá trị tham chiếu theo cột) — stdlib, không sklearn,
không import eraser_1b/doc_1b/nguon_1b/reporter. Dùng được với mô hình giả có đáp án biết trước. Giao diện: INTERFACE_gate23_baseline.md §1.
model_fn(x: dict[str,float]) -> P(ADHD) ∈ [0,1], nhận ĐỦ mọi cột. j = ADHD nếu p0 ≥ 0,5. ref: dict giá trị thay (chỉ cột có trong ref là cột mô hình)."""
from __future__ import annotations
import math, random, statistics
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

ModelFn = Callable[[Dict[str, float]], float]
POLICIES = ("median_ctrl", "mean_ctrl", "median_adhd", "zero", "resample")


def j_of(model_fn: ModelFn, x: Dict[str, float]) -> int:
    return 1 if float(model_fn(x)) >= 0.5 else 0


def _mj(model_fn: ModelFn, x: Dict[str, float], j: int) -> float:
    p = float(model_fn(x))
    return p if j == 1 else 1.0 - p


def _model_cols(S: Iterable[str], ref: Dict[str, float]) -> List[str]:
    """Tập hợp: bỏ trùng và thứ tự; chỉ cột có trong ref (cột mô hình)."""
    return sorted(set(S) & set(ref))


def comp(model_fn: ModelFn, x: Dict[str, float], S: Iterable[str], ref: Dict[str, float]) -> Optional[float]:
    """Comprehensiveness = m_j(x) − m_j(x với S→ref). k = |S ∩ cột mô hình| = 0 → None (NA)."""
    cols = _model_cols(S, ref)
    if not cols:
        return None
    j = j_of(model_fn, x)
    x2 = {**x, **{c: ref[c] for c in cols}}
    return _mj(model_fn, x, j) - _mj(model_fn, x2, j)


def suff(model_fn: ModelFn, x: Dict[str, float], S: Iterable[str], ref: Dict[str, float]) -> Optional[float]:
    """Sufficiency = m_j(x) − m_j(x giữ S, MỌI cột mô hình khác →ref). k = 0 → None."""
    cols = _model_cols(S, ref)
    if not cols:
        return None
    j = j_of(model_fn, x)
    x2 = {**x, **{c: ref[c] for c in ref if c not in cols}}
    return _mj(model_fn, x, j) - _mj(model_fn, x2, j)


def random_comp(model_fn: ModelFn, x: Dict[str, float], ref: Dict[str, float], cols: Sequence[str], k: int, reps: int, seed: int) -> List[float]:
    pool = sorted(set(cols) & set(ref))
    if k <= 0 or k > len(pool):
        return []
    rng = random.Random(seed)
    return [comp(model_fn, x, rng.sample(pool, k), ref) for _ in range(reps)]


def _col(rows: Sequence[Dict[str, float]], c: str, labels: Optional[Sequence[int]] = None, want: Optional[int] = None) -> List[float]:
    return [float(r[c]) for i, r in enumerate(rows) if (want is None or labels[i] == want) and r.get(c) is not None and not math.isnan(float(r[c]))]


def replacement_values(train_rows: Sequence[Dict[str, float]], labels: Sequence[int], cols: Sequence[str], policy: str, seed: int = 0) -> Dict[str, float]:
    if policy not in POLICIES:
        raise ValueError(f"policy không hợp lệ: {policy}")
    rng = random.Random(seed); out: Dict[str, float] = {}
    for c in cols:
        if policy == "zero":
            out[c] = 0.0
        elif policy == "median_ctrl":
            out[c] = float(statistics.median(_col(train_rows, c, labels, 0)))
        elif policy == "mean_ctrl":
            out[c] = float(statistics.fmean(_col(train_rows, c, labels, 0)))
        elif policy == "median_adhd":
            out[c] = float(statistics.median(_col(train_rows, c, labels, 1)))
        else:   # resample: một giá trị ngẫu nhiên từ train (mọi nhãn) cho mỗi cột
            out[c] = float(rng.choice(_col(train_rows, c)))
    return out


def _knn_mean(d: List[float], k: int) -> float:
    d = sorted(d)[:k]
    return sum(d) / len(d)


def ood_ratio(x_replaced: Dict[str, float], train_rows: Sequence[Dict[str, float]], cols: Sequence[str], k: int = 5) -> float:
    """Khoảng cách kNN trung bình (chuẩn hoá theo độ lệch chuẩn cột train) của điểm tới train / trung vị kNN giữa các điểm train. >1 = ngoài phân phối hơn điểm train điển hình."""
    cols = list(cols)
    sd = {}
    for c in cols:
        v = _col(train_rows, c); s = statistics.pstdev(v) if len(v) > 1 else 0.0; sd[c] = s if s > 1e-12 else 1.0
    def dist(a: Dict[str, float], b: Dict[str, float]) -> float:
        return math.sqrt(sum(((float(a[c]) - float(b[c])) / sd[c]) ** 2 for c in cols))
    n = len(train_rows)
    kk = min(k, n - 1) if n > 1 else 1
    base = [_knn_mean([dist(train_rows[i], train_rows[j]) for j in range(n) if j != i], kk) for i in range(n)]
    med = statistics.median(base)
    return _knn_mean([dist(x_replaced, r) for r in train_rows], kk) / med if med > 1e-12 else float("inf")


def selftest() -> None:
    f = lambda x: x["a"]
    x = {"a": 0.8, "b": 0.5}; ref = {"a": 0.0, "b": 0.0}
    assert abs(comp(f, x, ["a"], ref) - 0.8) < 1e-12 and abs(comp(f, x, ["b"], ref)) < 1e-12 and abs(comp(f, x, ["a", "b"], ref) - 0.8) < 1e-12
    assert abs(suff(f, x, ["a"], ref)) < 1e-12 and abs(suff(f, x, ["b"], ref) - 0.8) < 1e-12 and abs(suff(f, x, ["a", "b"], ref)) < 1e-12
    assert comp(f, x, ["a", "a", "khong-co-cot"], ref) == comp(f, x, ["a"], ref) and comp(f, x, ["b", "a"], ref) == comp(f, x, ["a", "b"], ref)
    assert comp(f, x, [], ref) is None and suff(f, x, [], ref) is None and comp(f, x, ["khong-co-cot"], ref) is None
    # lớp control: p0 < 0,5 → j = control; Comp dương khi thay S làm tăng P(control)
    xc = {"a": 0.2, "b": 0.5}; assert j_of(f, xc) == 0 and abs(comp(f, xc, ["a"], {"a": 1.0, "b": 0.0}) - (0.8 - 0.0)) < 1e-12
    # tuyến tính: Comp(S) = Σ w_i (x_i − ref_i) khi j=ADHD và chưa bão hoà
    w = {"a": 0.3, "b": 0.2, "c": -0.1}; g = lambda z: 0.4 + sum(w[k] * z[k] for k in w)
    x = {"a": 1.0, "b": 1.0, "c": 0.5}; ref = {"a": 0.2, "b": 0.0, "c": 0.0}
    assert j_of(g, x) == 1
    for S in (["a"], ["b", "c"], ["a", "b", "c"]):
        assert abs(comp(g, x, S, ref) - sum(w[c] * (x[c] - ref[c]) for c in S)) < 1e-9
    # Suff + Comp(bù) = m(x) − m(ref) khi tuyến tính: Suff(S) = Σ_{i∉S} w_i (x_i − ref_i)
    assert abs(suff(g, x, ["a"], ref) - sum(w[c] * (x[c] - ref[c]) for c in ("b", "c"))) < 1e-9
    # random_comp tái lập theo seed, cỡ k, k=0 → rỗng
    r1 = random_comp(g, x, ref, ["a", "b", "c"], 2, 20, 7); assert r1 == random_comp(g, x, ref, ["a", "b", "c"], 2, 20, 7) and len(r1) == 20 and random_comp(g, x, ref, ["a"], 0, 5, 1) == [] and random_comp(g, x, ref, ["a"], 3, 5, 1) == []
    # replacement_values
    rows = [{"a": 1.0}, {"a": 3.0}, {"a": 10.0}, {"a": 20.0}]; lab = [0, 0, 1, 1]
    assert replacement_values(rows, lab, ["a"], "median_ctrl")["a"] == 2.0 and replacement_values(rows, lab, ["a"], "mean_ctrl")["a"] == 2.0
    assert replacement_values(rows, lab, ["a"], "median_adhd")["a"] == 15.0 and replacement_values(rows, lab, ["a"], "zero")["a"] == 0.0
    rv = replacement_values(rows, lab, ["a"], "resample", 3); assert rv == replacement_values(rows, lab, ["a"], "resample", 3) and rv["a"] in (1.0, 3.0, 10.0, 20.0)
    try: replacement_values(rows, lab, ["a"], "xyz"); raise SystemExit("phải lỗi")
    except ValueError: pass
    # ood_ratio: điểm giữa đám mây ≈ ≤ 1; điểm rất xa >> 1
    rng = random.Random(1); cloud = [{"a": rng.gauss(0, 1), "b": rng.gauss(0, 1)} for _ in range(60)]
    assert ood_ratio({"a": 0.0, "b": 0.0}, cloud, ["a", "b"]) < 1.0 and ood_ratio({"a": 15.0, "b": -15.0}, cloud, ["a", "b"]) > 5.0
    print("gate2_core selftest OK")


if __name__ == "__main__":
    selftest()
