"""
Hình dạng đường cong có giải thích được VÌ SAO mạng Choi dựa vào một pha không (bổ sung cho Shapley theo pha, v6)?

Shapley theo pha (core/pupil_explain.py) cho biết mạng nhìn vào ĐÂU; mức đồng tử trung bình của pha chỉ khớp chiều với
đóng góp ở ~60 % mục. Ở đây thử các đặc trưng HÌNH DẠNG, tính trên CHÍNH đầu vào của mạng (choi_trials.npz: đã z-score
theo từng trial, nên mạng không thấy cỡ đồng tử tuyệt đối; "mức" ở đây = cao / thấp hơn phần còn lại của chính trial):

  level     trung bình z của pha (mốc so sánh = "mức trung bình đơn thuần")
  slope     độ dốc hồi quy tuyến tính theo thời gian (z / giây)
  peak_lat  thời điểm đạt đỉnh (sau làm trơn 100 ms), giây tính từ đầu pha
  rise      diện tích thay đổi so với 100 ms đầu pha = trung bình (x − x_đầu)
  wiggle    độ lệch chuẩn phần dư sau khi bỏ xu hướng tuyến tính (dao động trong pha)

Ba tầng kiểm tra (đều không train lại mạng):
  A  giữa trẻ: Spearman(đặc trưng trung vị của trẻ, Φ_pha của trẻ), bootstrap theo trẻ, FDR (Benjamini–Hochberg)
  B  trong trẻ: φ_trial ↔ đặc trưng, cả hai trừ trung bình của trẻ (loại khác biệt nhóm / giữa trẻ), CI bootstrap cụm
  C  dự đoán: ridge, CV nhóm theo trẻ, φ_trial ~ level  vs  ~ level + hình dạng; R² ngoài fold, Spearman cấp trẻ
Độ ổn định: lặp B với mốc độc lập (ctrl_trials_b), hai nửa trial, từng tải (3 / 6 chấm), dấu qua bootstrap trẻ.
Cuối cùng: các mục "pupil-pattern model" trong báo cáo mà mức trung bình KHÔNG khớp — model LOCO (bỏ chính trẻ đó)
dự đoán dấu Φ có đúng hơn khi thêm hình dạng không; so với mục đã khớp và với hoán vị.

Tương quan với Φ là bằng chứng mô tả HÀNH VI của mạng, không phải nhân quả (xem phép can thiệp riêng).

    .venv/bin/python scripts/choi_shape_explain.py   # -> outputs/choi_explain_v6/shape/
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PHASES = [("encoding", 0, 33), ("delay", 33, 39), ("distractor", 39, 44), ("wait", 44, 49),
          ("probe", 49, 65), ("feedback", 65, 80)]          # bước 100 ms, như core/pupil_explain.PHASES
SHAPE = ["slope", "peak_lat", "rise", "wiggle"]
FEATS = ["level", *SHAPE]
MIN_VALID = 0.5
OUT = Path("outputs/choi_explain_v6/shape")
RNG = np.random.default_rng(0)


def phase_features(X: np.ndarray) -> pd.DataFrame:
    """(n, 8000) z theo trial -> mỗi trial × pha 5 đặc trưng (NaN nếu < 50 % mẫu hợp lệ)."""
    out = {}
    for name, a, b in PHASES:
        seg = X[:, a * 100:b * 100].astype(float)
        n = seg.shape[1]
        t = np.arange(n) / 1000.0
        ok = np.isfinite(seg)
        valid = ok.mean(1) >= MIN_VALID
        with np.errstate(all="ignore"):
            lev = np.nanmean(seg, 1)
            tc = np.where(ok, t - np.nanmean(np.where(ok, t, np.nan), 1, keepdims=True), np.nan)
            slope = np.nansum(tc * (seg - lev[:, None]), 1) / np.nansum(tc ** 2, 1)
            # làm trơn 100 ms (bỏ NaN) rồi lấy đỉnh
            k = 100
            c = np.cumsum(np.nan_to_num(seg), 1)
            w = np.cumsum(ok, 1)
            sm = (c[:, k:] - c[:, :-k]) / np.maximum(w[:, k:] - w[:, :-k], 1)
            sm[(w[:, k:] - w[:, :-k]) < k / 2] = -np.inf
            peak = (np.argmax(sm, 1) + k / 2) / 1000.0
            start = np.nanmean(seg[:, :100], 1)
            rise = lev - start
            resid = seg - (lev[:, None] + slope[:, None] * tc)
            wig = np.nanstd(resid, 1)
        for f, v in zip(FEATS, [lev, slope, peak, rise, wig]):
            v = np.where(valid, v, np.nan)
            if f == "rise":
                v = np.where(np.isfinite(start), v, np.nan)
            out[f"{name}__{f}"] = v
    return pd.DataFrame(out)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    T = np.load("data/processed/choi_trials.npz")
    meta = pd.read_csv("data/processed/choi_trials_meta.csv")
    rows = []
    for f in sorted(Path("outputs/choi_explain_v6/phi").glob("*.npz")):
        z = np.load(f)
        d = pd.DataFrame({"row": z["row"], "subject": z["subject"], "job": f.stem})
        for b in ("ctrl_trials", "ctrl_trials_b"):
            for k, (p, *_) in enumerate(PHASES):
                d[f"{b}__{p}"] = z[f"{b}__phi"][:, k]
        rows.append(d)
    phi = pd.concat(rows, ignore_index=True)
    feats = phase_features(T["X"][phi.row.to_numpy()])
    tr = pd.concat([phi, feats, meta.loc[phi.row, ["load", "group"]].reset_index(drop=True)], axis=1)
    return tr, meta


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def within(tr: pd.DataFrame, col: str) -> pd.Series:
    return tr[col] - tr.groupby("subject")[col].transform("mean")


def rho_within(tr, phase, f, base="ctrl_trials") -> float:
    d = tr[["subject", f"{phase}__{f}", f"{base}__{phase}"]].dropna()
    return spearmanr(within(d, f"{phase}__{f}"), within(d, f"{base}__{phase}")).statistic


def boot_within(tr, phase, f, n=500) -> tuple[float, float, float]:
    """CI bootstrap CỤM (rút lại trẻ): trừ trung bình trong trẻ không đổi khi rút lại nên tính sẵn theo trẻ."""
    d = tr[["subject", f"{phase}__{f}", f"ctrl_trials__{phase}"]].dropna()
    x, y = within(d, f"{phase}__{f}").to_numpy(), within(d, f"ctrl_trials__{phase}").to_numpy()
    idx = [np.flatnonzero(d.subject.to_numpy() == s) for s in d.subject.unique()]
    vals = []
    for _ in range(n):
        i = np.concatenate([idx[k] for k in RNG.integers(0, len(idx), len(idx))])
        vals.append(spearmanr(x[i], y[i]).statistic)
    return (float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5)),
            float(np.mean(np.sign(vals) == np.sign(np.nanmedian(vals)))))


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))


def cv_predict(tr, phase, cols, folds=10) -> pd.Series:
    """φ_trial dự đoán ngoài fold (CV nhóm theo trẻ); NaN đặc trưng -> trung vị train."""
    d = tr[["subject", f"ctrl_trials__{phase}", *cols]].copy()
    subs = d.subject.unique()
    RNG2 = np.random.default_rng(1)
    fold = dict(zip(RNG2.permutation(subs), np.arange(len(subs)) % folds))
    pred = pd.Series(np.nan, index=d.index)
    for k in range(folds):
        te = d.subject.map(fold) == k
        Xtr = d.loc[~te, cols]
        med = Xtr.median()
        m = ridge().fit(Xtr.fillna(med), d.loc[~te, f"ctrl_trials__{phase}"])
        pred[te] = m.predict(d.loc[te, cols].fillna(med))
    return pred


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr, meta = load()
    ev = pd.read_csv("outputs/choi_explain_v6/eval_per_child.csv").set_index("subject")
    print(f"{len(tr)} trial · {tr.subject.nunique()} trẻ")
    L = ["# Hình dạng đường cong và đóng góp Shapley theo pha (mạng Choi, seed 40, 50 trẻ ngoài fold)", "",
         f"{len(tr)} trial, {tr.subject.nunique()} trẻ. Đặc trưng tính trên đầu vào của mạng (z theo trial). "
         "Φ = đóng góp Shapley vào xác suất ADHD, mốc trial Ctrl thật (v6).", ""]

    # ---------------- A: giữa trẻ
    child = tr.groupby("subject")[[c for c in tr if "__" in c]].median()
    child_phi = ev[[f"phi_{p}" for p, *_ in PHASES]]
    A = []
    for p, *_ in PHASES:
        for f in FEATS:
            x, y = child[f"{p}__{f}"], child_phi.loc[child.index, f"phi_{p}"]
            ok = x.notna()
            r, pv = spearmanr(x[ok], y[ok])
            bs = []
            for _ in range(1000):
                i = RNG.choice(np.flatnonzero(ok), ok.sum())
                bs.append(spearmanr(x[ok].iloc[i], y[ok].iloc[i]).statistic)
            A.append({"phase": p, "feature": f, "rho": r, "p": pv, "lo": np.nanpercentile(bs, 2.5),
                      "hi": np.nanpercentile(bs, 97.5)})
    A = pd.DataFrame(A)
    A["q"] = bh(A.p.to_numpy())

    # ---------------- B: trong trẻ + ổn định
    B = []
    half = tr.groupby("subject").cumcount() % 2
    for p, *_ in PHASES:
        for f in FEATS:
            r = rho_within(tr, p, f)
            lo, hi, sgn = boot_within(tr, p, f)
            B.append({"phase": p, "feature": f, "rho_within": r, "lo": lo, "hi": hi, "sign_boot": sgn,
                      "rho_baseline_b": rho_within(tr, p, f, "ctrl_trials_b"),
                      "rho_half1": rho_within(tr[half == 0], p, f), "rho_half2": rho_within(tr[half == 1], p, f),
                      "rho_load3": rho_within(tr[tr.load == tr.load.min()], p, f),
                      "rho_load6": rho_within(tr[tr.load == tr.load.max()], p, f)})
    B = pd.DataFrame(B)
    B["stable"] = ((np.sign(B.lo) == np.sign(B.hi)) & (B.lo * B.hi > 0)
                   & (np.sign(B[["rho_baseline_b", "rho_half1", "rho_half2", "rho_load3", "rho_load6"]])
                      .eq(np.sign(B.rho_within), axis=0).all(1)))

    # ---------------- C: dự đoán
    C, preds = [], {}
    for p, *_ in PHASES:
        base_cols = [f"{p}__level"]
        all_cols = [f"{p}__{f}" for f in FEATS]
        y = tr[f"ctrl_trials__{p}"]
        row = {"phase": p}
        for name, cols in [("level", base_cols), ("level+shape", all_cols)]:
            pr = cv_predict(tr, p, cols)
            preds[(p, name)] = pr
            r2 = 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            cy = y.groupby(tr.subject).mean()
            cp = pr.groupby(tr.subject).mean()
            row[f"R2_trial_{name}"] = r2
            row[f"rho_child_{name}"] = spearmanr(cy, cp).statistic
            row[f"sign_child_{name}"] = float(np.mean(np.sign(cy) == np.sign(cp)))
        C.append(row)
    C = pd.DataFrame(C)

    # ---------------- mục báo cáo: so với trẻ Ctrl mạng chưa thấy (LOCO)
    # Mốc Shapley = trial Ctrl của TẬP TRAIN mà mạng đã học -> f(mốc) ≈ 0,33 trong khi trẻ Ctrl chưa thấy ≈ 0,45: Φ > 0 ở
    # 64–77 % trẻ Ctrl. Dấu Φ tuyệt đối vì vậy không có nghĩa "giống ADHD hơn trẻ bình thường". Chiều đúng để giải thích:
    # Φ̃ = Φ − trung vị Φ của các trẻ Ctrl KHÁC (cùng pha) — pha này đẩy về ADHD nhiều hơn hay ít hơn ở trẻ bình thường.
    subs = sorted(tr.subject.unique())
    grp = ev.loc[subs, "group"]
    ctrl = [s for s in subs if grp[s] == "Ctrl"]

    def centred(v: pd.Series) -> pd.Series:
        return pd.Series({s: v[s] - np.median([v[c] for c in ctrl if c != s]) for s in v.index})

    def loco_preds(data, p, cols) -> pd.Series:
        d = data[["subject", f"ctrl_trials__{p}", *cols]]
        out = {}
        for s in subs:
            te = d.subject == s
            med = d.loc[~te, cols].median()
            m = ridge().fit(d.loc[~te, cols].fillna(med), d.loc[~te, f"ctrl_trials__{p}"])
            out[s] = float(m.predict(d.loc[te, cols].fillna(med)).mean())
        return pd.Series(out)

    MODELS = {"level": lambda p: [f"{p}__level"], "level+shape": lambda p: [f"{p}__{f}" for f in FEATS]}
    phi_c = {p: centred(ev.loc[subs, f"phi_{p}"]) for p, *_ in PHASES}
    pred_c = {(p, n): centred(loco_preds(tr, p, c(p))) for p, *_ in PHASES for n, c in MODELS.items()}

    # đặc trưng hình dạng chọn trước cho mỗi pha: |ρ trong trẻ| lớn nhất trong các đặc trưng ỔN ĐỊNH và cùng dấu giữa trẻ
    pick = {}
    for p, *_ in PHASES:
        s_ = B[(B.phase == p) & B.feature.isin(SHAPE) & B.stable].merge(A[A.phase == p], on=["phase", "feature"])
        s_ = s_[np.sign(s_.rho_within) == np.sign(s_.rho)]
        if len(s_):
            r = s_.loc[s_.rho_within.abs().idxmax()]
            pick[p] = (r.feature, float(np.sign(r.rho_within)))
    half = tr.groupby("subject").cumcount() % 2

    def dev(p, f, s, sel=None):
        d = tr if sel is None else tr[sel]
        m = d.groupby("subject")[f"{p}__{f}"].median()
        return m[s] - np.median([m[c] for c in ctrl if c != s])

    # tín hiệu thô mà báo cáo dùng (cờ "points the same way"), tính lại theo chiều Φ̃
    sig = pd.read_csv("data/processed/pupil_phase_signal.csv").set_index("subject")
    fe = pd.read_csv("data/processed/features_v2_nowisc.csv")
    sig = sig.join(fe[fe.label.notna()].set_index("subject")[["pupil_tepr_encoding", "pupil_tepr_delay",
                                                               "pupil_tepr_distractor", "pupil_tepr_probe"]])
    raw = {"encoding": "pupil_tepr_encoding", "delay": "pupil_tepr_delay", "distractor": "pupil_tepr_distractor",
           "probe": "pupil_tepr_probe", "wait": "pupil_phase_wait_all", "feedback": "pupil_phase_feedback_all"}
    adhd = [s for s in subs if grp[s] != "Ctrl"]

    rep = json.load(open("outputs/exp_mas_trace/nemotron35_choi_phase/clinical_reports_nemotron_cov.json"))
    inv = {"pupil_tepr_encoding": "encoding", "pupil_tepr_delay": "delay", "pupil_tepr_distractor": "distractor",
           "choiphase_wait": "wait", "pupil_tepr_probe": "probe", "choiphase_feedback": "feedback"}
    items = pd.DataFrame([{"subject": int(s), "phase": inv[e["feature"]],
                           "matched_report": "points the same way" in e["model_reliance"]}
                          for s, r in rep.items() for e in r["evidence"] if e["model_reliance"]])
    rows = []
    for _, it in items.iterrows():
        s, p = it.subject, it.phase
        c_med = np.median([sig.loc[c, raw[p]] for c in ctrl if c != s])
        a_med = np.median([sig.loc[c, raw[p]] for c in adhd if c != s])
        toward = np.sign(sig.loc[s, raw[p]] - c_med) == np.sign(a_med - c_med)
        up = phi_c[p][s] > 0
        row = {**it, "phi": ev.loc[s, f"phi_{p}"], "phi_c": phi_c[p][s], "group": grp[s],
               "level_match_c": bool(toward if up else not toward)}
        for n in MODELS:
            row[f"ok_{n}"] = bool(np.sign(pred_c[(p, n)][s]) == np.sign(phi_c[p][s]))
        if p in pick:
            f, sg = pick[p]
            d0, d1, d2 = dev(p, f, s), dev(p, f, s, half == 0), dev(p, f, s, half == 1)
            row.update({"shape_feature": f, "shape_dev": d0, "shape_stable": bool(np.sign(d1) == np.sign(d2) == np.sign(d0)),
                        "shape_explains": bool(np.sign(d0 * sg) == np.sign(phi_c[p][s]))})
        rows.append(row)
    items = pd.DataFrame(rows)

    def null_rate(sub: pd.DataFrame, n=2000) -> tuple[float, float]:
        """Xáo Φ̃ giữa các trẻ trong cùng pha: tỉ lệ 'hình dạng giải thích' do ngẫu nhiên (trung bình, p95)."""
        g = np.random.default_rng(7)
        vals = []
        sub = sub[sub.shape_feature.notna()]
        for _ in range(n):
            ok = [np.sign(r.shape_dev * pick[r.phase][1]) == np.sign(g.choice(phi_c[r.phase].to_numpy()))
                  for r in sub.itertuples()]
            vals.append(np.mean(ok))
        return float(np.mean(vals)), float(np.percentile(vals, 95))

    # hoán vị đặc trưng hình dạng giữa trẻ (giữ level): Spearman cấp trẻ của model level+hình dạng do ngẫu nhiên
    perm = {p: [] for p, *_ in PHASES}
    cm = tr.groupby("subject")[[f"{p}__{f}" for p, *_ in PHASES for f in SHAPE]].median()
    for k in range(10):
        mp = dict(zip(subs, np.random.default_rng(100 + k).permutation(subs)))
        sh = tr.copy()
        for c in cm:
            sh[c] = sh[c] - sh.subject.map(cm[c]) + sh.subject.map(mp).map(cm[c])
        for p, *_ in PHASES:
            perm[p].append(spearmanr(loco_preds(sh, p, MODELS["level+shape"](p)), phi_c[p]).statistic)

    A.to_csv(OUT / "between_child.csv", index=False)
    B.to_csv(OUT / "within_child.csv", index=False)
    C.to_csv(OUT / "predict.csv", index=False)
    items.to_csv(OUT / "report_items.csv", index=False)
    tr.drop(columns=[c for c in tr if c.startswith("ctrl_trials_b")]).to_csv(OUT / "trial_features.csv.gz", index=False)

    f2 = lambda v: f"{v:+.2f}"  # noqa: E731
    L += ["## A. Giữa trẻ: Spearman(đặc trưng trung vị, Φ pha) — 50 trẻ, q = FDR trên 30 phép thử", "",
          "| pha | " + " | ".join(FEATS) + " |", "|---" * (len(FEATS) + 1) + "|"]
    for p, *_ in PHASES:
        s = A[A.phase == p].set_index("feature")
        L.append(f"| {p} | " + " | ".join(f"{f2(s.rho[f])}{'*' if s.q[f] < .05 else ''}" for f in FEATS) + " |")
    L += ["", "\\* q < 0,05", "", "## B. Trong trẻ: φ trial ↔ đặc trưng (đã trừ trung bình của trẻ)", "",
          "ổn định = CI bootstrap cụm không chứa 0 VÀ cùng dấu ở mốc độc lập, hai nửa trial, tải 3 và tải 6", "",
          "| pha | " + " | ".join(FEATS) + " |", "|---" * (len(FEATS) + 1) + "|"]
    for p, *_ in PHASES:
        s = B[B.phase == p].set_index("feature")
        L.append(f"| {p} | " + " | ".join(f"{f2(s.rho_within[f])}{'✓' if s.stable[f] else ''}" for f in FEATS) + " |")
    L += ["", "## C. Dự đoán φ (ridge, CV nhóm theo trẻ)", "",
          "| pha | R² trial: level → +hình dạng | Spearman cấp trẻ: level → +hình dạng | dấu cấp trẻ đúng |", "|---|---|---|---|"]
    for _, r in C.iterrows():
        L.append(f"| {r.phase} | {r['R2_trial_level']:.2f} → {r['R2_trial_level+shape']:.2f} | "
                 f"{r['rho_child_level']:.2f} → {r['rho_child_level+shape']:.2f} | "
                 f"{r['sign_child_level']:.0%} → {r['sign_child_level+shape']:.0%} |")
    L += ["", "## D. So với trẻ Ctrl mạng chưa thấy (Φ̃ = Φ − trung vị Φ của các trẻ Ctrl khác)", "",
          "Mốc Shapley là trial Ctrl của tập train mà mạng đã học (mạng chấm 0,33; trẻ Ctrl chưa thấy 0,45), nên Φ > 0 ở "
          "64–77 % trẻ Ctrl — dấu Φ tuyệt đối không có nghĩa 'giống ADHD hơn trẻ bình thường'. Từ đây dùng dấu Φ̃.", "",
          "| pha | Φ̃ > 0 | Spearman LOCO cấp trẻ: level → +hình dạng (hoán vị hình dạng, p95) | dấu Φ̃ đúng: level → +hình dạng |",
          "|---|---|---|---|"]
    for p, *_ in PHASES:
        a1 = spearmanr(pred_c[(p, "level")], phi_c[p]).statistic
        a2 = spearmanr(pred_c[(p, "level+shape")], phi_c[p]).statistic
        s1 = np.mean(np.sign(pred_c[(p, "level")]) == np.sign(phi_c[p]))
        s2 = np.mean(np.sign(pred_c[(p, "level+shape")]) == np.sign(phi_c[p]))
        L.append(f"| {p} | {np.mean(phi_c[p] > 0):.0%} | {a1:.2f} → {a2:.2f} ({np.percentile(perm[p], 95):.2f}) | "
                 f"{s1:.0%} → {s2:.0%} |")
    L += ["", "Đặc trưng hình dạng chọn cho mỗi pha (ổn định ở B, cùng dấu ở A): "
          + ", ".join(f"{p} → {f} ({'+' if sg > 0 else '−'})" for p, (f, sg) in pick.items())
          + "; pha không có: " + ", ".join(p for p, *_ in PHASES if p not in pick), ""]
    um = items[~items.matched_report]
    L += [f"## E. {len(items)} mục 'pupil-pattern model' trong báo cáo", "",
          f"- Theo chiều Φ̃, mức trung bình khớp ở {items.level_match_c.sum()}/{len(items)} mục "
          f"(báo cáo hiện tại, theo dấu Φ tuyệt đối: {items.matched_report.sum()}/{len(items)}).",
          f"- {len(um)} mục báo cáo ghi 'không cho thấy lý do': theo chiều Φ̃ có {um.level_match_c.sum()} mục mức trung bình "
          f"thật ra khớp; còn {(~um.level_match_c).sum()} mục mức trung bình vẫn không giải thích.", ""]
    for name, sub in [("mức trung bình không khớp (theo Φ̃)", items[~items.level_match_c]),
                      ("mức trung bình khớp (theo Φ̃)", items[items.level_match_c])]:
        h = sub[sub.shape_feature.notna()]
        m0, p95 = null_rate(sub)
        L += [f"**{name}: {len(sub)} mục** ({len(h)} mục ở pha có đặc trưng hình dạng ổn định)", "",
              f"- dấu Φ̃ đúng, model LOCO: chỉ level {sub.ok_level.mean():.0%} · level + hình dạng "
              f"{sub['ok_level+shape'].mean():.0%}",
              f"- đặc trưng hình dạng chọn trước lệch so với trẻ Ctrl theo đúng chiều Φ̃: {h.shape_explains.sum()}/{len(h)} "
              f"({h.shape_explains.mean():.0%}; xáo Φ̃ giữa trẻ: {m0:.0%}, p95 {p95:.0%}); trong đó lệch cùng chiều ở cả hai "
              f"nửa trial: {(h.shape_explains & h.shape_stable).sum()}", ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
