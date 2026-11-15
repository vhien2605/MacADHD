"""
Dữ liệu cho slide "phát lại bài test của một trẻ" (góc nhìn bác sĩ).

Với một phiên (mặc định trẻ 2, off-ADHD), mỗi trial lưu:
  - gaze thật (lấy mẫu 20 ms), toạ độ so với tâm lưới ước lượng của phiên
  - đồng tử: % thay đổi so với baseline 500 ms trước mảng chấm đầu (lấy mẫu 40 ms)
  - mốc sự kiện thật từ cột Events (mảng chấm, distractor, probe, bấm nút, feedback)
  - thiết kế + hành vi: tải, loại distractor, probe có/không, trẻ trả lời, đúng/sai, RT
  - bước nhảy mắt giữa các fixation trong lúc mảng chấm hiển thị (minh hoạ đặc trưng Lévy)

Kèm tham chiếu 22 trẻ Ctrl tính bằng ĐÚNG cùng quy trình: đường đồng tử trung bình ± SD
(giữa các trẻ) theo tải, phân vị đỉnh đồng tử ở probe, phân vị RT, ngưỡng "bước nhảy dài".

Vị trí chấm KHÔNG có trong dataset (Rojas-Líbano et al. 2019 chỉ lưu Load / Distractor /
CorrResponse / Perform / RTime). Nhưng 63/67 phiên (cả 22 Ctrl) dùng CÙNG một chuỗi trial, nên ở
trial k mọi trẻ xem cùng mảng chấm: vị trí chấm được SUY RA từ chỗ 22 Ctrl cùng nhìn (dwell trừ
thiên lệch nhìn giữa lưới). Kiểm chứng: ô probe suy ra nằm trong các ô encoding suy ra ở 67%
trial có probe, 13% trial không có (ngẫu nhiên ~28%). Slide ghi rõ chấm là "suy ra".
Phần tham chiếu theo trial (`trial`) cũng cho: đồng tử Ctrl đúng trial đó, số Ctrl trả lời đúng, RT.

    .venv/bin/python scripts/build_case_replay.py --index 1
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import gaze as G  # noqa: E402
from core import pupil as P  # noqa: E402
from core.epochs import find_trial_onsets, window_slice  # noqa: E402
from core.lit_features import LEVY_DOT_WINDOWS  # noqa: E402
from core.loader import load_sessions  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

T0, T1 = -500, 7000          # cửa sổ phát lại, ms so với mảng chấm đầu
GAZE_STEP, PUPIL_STEP = 20, 40
CTRL_IDX = list(range(45, 67))
OUT = Path("outputs/case_replay")
# cửa sổ dò vị trí chấm: bỏ 150 ms đầu (thời gian khởi saccade); 3 mảng chấm + probe
HEAT_WIN = ((150, 750), (1450, 2050), (2750, 3350), (5100, 5700))


def prep(s):
    clean, vp = P.preprocess(s.diameter)
    valid = G.valid_mask(s.gaze, vp)
    onsets = find_trial_onsets(s.events)
    n = clean.size
    enc = [sl for sl in (window_slice(o, "encoding", n) for o in onsets) if sl is not None]
    center = G.estimate_task_center(s.gaze, valid, enc)
    return clean, vp, valid, onsets, center


def pupil_pct(clean, o):
    """% thay đổi so với baseline; None nếu trial tràn bản ghi hoặc baseline hỏng."""
    if o + T0 < 0 or o + T1 > clean.size:
        return None
    base = clean[o - 500:o]
    if np.isfinite(base).sum() < 250:
        return None
    b = np.nanmean(base)
    return (clean[o + T0:o + T1] - b) / b * 100


def peak_probe(pct):
    seg = pct[4950 - T0:6450 - T0]
    return float(np.nanmax(seg)) if np.isfinite(seg).sum() > 300 else np.nan


def jumps(s, valid, o, center):
    """Bước nhảy giữa các fixation liên tiếp trong 3 cửa sổ mảng chấm: (t, x0, y0, x1, y1, biên độ)."""
    out = []
    for a, b in LEVY_DOT_WINDOWS:
        st, en = o + a, o + b
        if en > valid.size:
            continue
        fx = G.detect_fixations(s.gaze, valid, st, en)
        cs = [(f0, f1, float(np.mean(s.gaze[0, f0:f1])), float(np.mean(s.gaze[1, f0:f1]))) for f0, f1 in fx]
        for (_, e0, x0, y0), (b1, _, x1, y1) in zip(cs, cs[1:]):
            out.append((b1 - o, x0 - center[0], y0 - center[1], x1 - center[0], y1 - center[1],
                        float(np.hypot(x1 - x0, y1 - y0))))
    return out


def events_of(s, o):
    ev = s.events[o + T0:min(o + T1, s.events.size)]
    idx = np.nonzero(ev)[0]
    return [[int(i + T0), int(ev[i])] for i in idx]


def task_window_gaze(s, valid, o, center):
    """(số mẫu gaze hợp lệ, số mẫu trong lưới) lúc lưới hiển thị: 3 mảng chấm + probe."""
    nv = ng = 0
    for a, b in ((0, 750), (1300, 2050), (2600, 3350), (4950, 6450)):
        sl = slice(o + a, o + b)
        m = valid[sl]
        nv += int(m.sum())
        ng += int((~G.off_grid(s.gaze[:, sl], center))[m].sum())
    return nv, ng


def response(s, k, ev):
    """[thời điểm, mã] của lần bấm (9 = CÓ, 10 = KHÔNG) hoặc None nếu trẻ không trả lời.
    Lấy theo cột Perform / Rtime chính thức của dataset: 17/26 trial "không có mã bấm" trong Events của trẻ 3 vẫn có
    Perform và Rtime — Events không ghi mã nút ở các trial đó. Bản trước chỉ đọc Events nên đếm thừa bỏ sót
    (16,4% thay vì 5,6%) và tính d′ / báo động giả trên thiếu trial. Mốc thời gian: mã nút nếu có, không thì
    probe + Rtime (lệch ≤ 15 ms so với mã nút ở các trial có cả hai)."""
    perf, rt = s.trials["Perform"][k], s.trials["Rtime"][k]
    if not np.isfinite(perf):
        return None
    hit = next(([t, c] for t, c in ev if c in (9, 10) and t >= 4950), None)
    if hit:
        return hit
    probe = next((t for t, c in ev if c == 7), 4950)
    yes = (int(s.trials["CorrResponse"][k]) == 1) == (int(perf) == 1)
    return [int(probe + rt) if np.isfinite(rt) else probe, 9 if yes else 10]


def light_trials(s, clean, valid, onsets, center):
    """Các đại lượng cấp trial dùng cho chỉ số lâm sàng — tính y hệt cho trẻ và cho Ctrl."""
    out = []
    for k, o in enumerate(onsets):
        if o + T1 > clean.size or k >= s.trials["Load"].size:
            break
        pct = pupil_pct(clean, o)
        ev = events_of(s, o)
        press = (response(s, k, ev) or [None, None])[1]
        nv, ng = task_window_gaze(s, valid, o, center)
        rt = s.trials["Rtime"][k]
        out.append(dict(load=int(s.trials["Load"][k]), corr=int(s.trials["CorrResponse"][k]), press=press,
                        rt=float(rt) if np.isfinite(rt) else None,
                        peak=peak_probe(pct) if pct is not None else np.nan, nv=nv, ng=ng,
                        amps=[j[5] for j in jumps(s, valid, o, center)] if int(s.trials["Load"][k]) == 1 else []))
    return out


def clinical_metrics(rows, jump_thr):
    """Chỉ số kiểu phần mềm lâm sàng, tính thẳng từ dữ liệu gốc (không qua đặc trưng của agent)."""
    from scipy.stats import norm
    ans = [r for r in rows if r["press"] is not None]
    yes = lambda r: r["press"] == 9  # noqa: E731
    right = [(r["corr"] == 1) == yes(r) for r in ans]
    pres = [r for r in ans if r["corr"] == 1]
    absn = [r for r in ans if r["corr"] == 2]
    h = (sum(yes(r) for r in pres) + .5) / (len(pres) + 1)
    fa = (sum(yes(r) for r in absn) + .5) / (len(absn) + 1)
    hi = [((r["corr"] == 1) == yes(r)) for r in ans if r["load"] == 2]
    rts = np.array([r["rt"] for r in ans if r["rt"] is not None])
    amps = [a for r in rows for a in r["amps"]]
    nv = sum(r["nv"] for r in rows)
    return {
        "acc": float(np.mean(right)), "acc_high": float(np.mean(hi)),
        "dprime": float(norm.ppf(h) - norm.ppf(fa)), "fa": float(fa),
        "omission": 1 - len(ans) / len(rows),
        "rt_median": float(np.median(rts)), "rt_cv": float(rts.std() / rts.mean()),
        "pupil_peak": float(np.nanmedian([r["peak"] for r in rows])),
        "pupil_peak_iqr": float(np.subtract(*np.nanpercentile([r["peak"] for r in rows], [75, 25]))),
        "on_grid": sum(r["ng"] for r in rows) / nv if nv > 1000 else float("nan"),
        "gaze_valid": nv / (len(rows) * 4500),
        "long_jump": float(np.mean(np.array(amps) > jump_thr)) if len(amps) > 50 else float("nan"),
    }


def seq_of(s):
    t = s.trials
    return [(int(a), int(b), int(c)) for a, b, c in zip(t["Load"], t["Distractor"], t["CorrResponse"])]


def ctrl_reference():
    curves = {1: [], 2: []}
    peaks, rts, per_child = [], [], []
    # cùng trial k ở mọi trẻ (63/67 phiên dùng chung một chuỗi kích thích)
    heat = np.zeros((160, 4, 16))
    nheat = np.zeros((160, 4))
    tp = [[] for _ in range(160)]
    resp = [[] for _ in range(160)]
    seqs = []
    for s in load_sessions("../dataset/Pupil_dataset.mat", CTRL_IDX):
        clean, vp, valid, onsets, center = prep(s)
        seqs.append(seq_of(s))
        cells = G.grid_cell(s.gaze, center)
        per = {1: [], 2: []}
        for k, o in enumerate(onsets):
            pct = pupil_pct(clean, o)
            load = int(s.trials["Load"][k]) if k < s.trials["Load"].size else 0
            if k < 160 and o + T1 <= clean.size:
                for w, (a, b) in enumerate(HEAT_WIN):
                    cc = cells[o + a:o + b][valid[o + a:o + b]]
                    cc = cc[cc >= 0]
                    if cc.size >= 100:
                        heat[k, w] += np.bincount(cc, minlength=16) / cc.size
                        nheat[k, w] += 1
                if pct is not None:
                    tp[k].append(pct[::PUPIL_STEP])
                ev = events_of(s, o)
                press = (response(s, k, ev) or [None, None])[1]
                rt = s.trials["Rtime"][k]
                resp[k].append((press, float(rt) if np.isfinite(rt) else None))
            if pct is not None and load in per:
                per[load].append(pct[::PUPIL_STEP])
                peaks.append(peak_probe(pct))
        for L in per:
            if per[L]:
                curves[L].append(np.nanmean(np.vstack(per[L]), axis=0))
        r = s.trials["Rtime"]
        rts += list(r[np.isfinite(r)])
        per_child.append(light_trials(s, clean, valid, onsets, center))
        print(f"  Ctrl subject {s.subject}", flush=True)
    amps = [a for rows in per_child for r in rows for a in r["amps"]]
    thr = float(np.percentile(amps, 90))
    seq = max(seqs, key=seqs.count)
    assert all(q == seq for q in seqs), "Ctrl không cùng chuỗi kích thích"
    mean_heat = heat / np.maximum(nheat, 1)[..., None]
    resid = mean_heat - mean_heat.mean(0, keepdims=True)   # bỏ thiên lệch nhìn vào giữa lưới
    trial_ref = []
    for k in range(160):
        load, dist, corr = seq[k]
        dots = [[int(c) for c in np.argsort(-resid[k, w])[:load]] for w in range(3)]
        conf = [[round(float(mean_heat[k, w, c]), 3) for c in d] for w, d in enumerate(dots)]
        probe = int(np.argmax(resid[k, 3]))
        P_ = np.vstack(tp[k]) if tp[k] else None
        ans = [(p, r) for p, r in resp[k] if p is not None]
        right = [(p == 9) == (corr == 1) for p, _ in ans]
        rts_k = [r for _, r in ans if r is not None]
        trial_ref.append({
            "heat": mean_heat[k].round(3).tolist(), "n": nheat[k].astype(int).tolist(),
            "dots": dots, "conf": conf, "probe": probe,
            "probe_ok": (probe in {c for d in dots for c in d}) == (corr == 1),
            "pm": None if P_ is None else np.round(np.nanmean(P_, 0), 1).tolist(),
            "ps": None if P_ is None else np.round(np.nanstd(P_, 0), 1).tolist(),
            "n_resp": len(resp[k]), "n_ans": len(ans), "n_right": int(sum(right)),
            "rt_q": [float(x) for x in np.percentile(rts_k, [25, 50, 75])] if rts_k else None,
        })
    q = lambda a, ps: [float(np.nanpercentile(a, p)) for p in ps]  # noqa: E731
    return {
        "pupil": {str(L): {"mean": np.nanmean(np.vstack(c), 0).round(2).tolist(),
                           "sd": np.nanstd(np.vstack(c), 0).round(2).tolist(), "n": len(c)}
                  for L, c in curves.items()},
        "peak_q": q(peaks, (5, 25, 50, 75, 95)),
        "rt_q": q(rts, (5, 25, 50, 75, 95)),
        "jump_p90": thr,
        "n_jumps": len(amps),
        "clinical": [clinical_metrics(rows, thr) for rows in per_child],
        "seq": seq,
        "trial": trial_ref,
    }


def r1(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 1)


def build_child(index, ctrl):
    s = next(load_sessions("../dataset/Pupil_dataset.mat", [index]))
    clean, vp, valid, onsets, center = prep(s)
    tr = s.trials
    trials = []
    n_long = n_all = 0
    for k, o in enumerate(onsets):
        if o + T1 > clean.size:
            break
        g = s.gaze[:, o + T0:o + T1:GAZE_STEP]
        v = valid[o + T0:o + T1:GAZE_STEP]
        gx = [int(round(x - center[0])) if ok else None for x, ok in zip(g[0], v)]
        gy = [int(round(y - center[1])) if ok else None for y, ok in zip(g[1], v)]
        pct = pupil_pct(clean, o)
        pup = None if pct is None else [r1(x) for x in pct[::PUPIL_STEP]]
        ev = events_of(s, o)
        press = response(s, k, ev)
        js = jumps(s, valid, o, center)
        load = int(tr["Load"][k])
        if load == 1:
            n_all += len(js)
            n_long += sum(j[5] > ctrl["jump_p90"] for j in js)
        rt = tr["Rtime"][k]
        trials.append({
            "k": k, "load": load, "dist": int(tr["Distractor"][k]), "corr": int(tr["CorrResponse"][k]),
            "perf": None if not np.isfinite(tr["Perform"][k]) else int(tr["Perform"][k]),
            "rt": None if not np.isfinite(rt) else int(rt),
            "press": press, "ev": ev, "gx": gx, "gy": gy, "pup": pup,
            "peak": r1(peak_probe(pct)) if pct is not None else None,
            "gaze_ok": round(float(v.mean()), 2),
            "jumps": [[int(j[0])] + [int(round(x)) for x in j[1:5]] + [round(j[5], 1)] for j in js],
        })
    print(f"trẻ {s.subject} ({s.group}, {s.age:.0f} tuổi): {len(trials)} trial, bước nhảy dài "
          f"{n_long}/{n_all} (Ctrl kỳ vọng 10%)")
    clinical = clinical_metrics(light_trials(s, clean, valid, onsets, center), ctrl["jump_p90"])
    same_seq = seq_of(s)[:len(ctrl["seq"])] == [tuple(x) for x in ctrl["seq"]][:len(seq_of(s))]
    assert same_seq, "phiên này không cùng chuỗi kích thích với Ctrl — không so theo trial được"
    return {"subject": s.subject, "group": s.group, "age": s.age, "center": list(center),
            "long_share": n_long / max(n_all, 1), "clinical": clinical, "trials": trials}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=1, help="chỉ số phiên trong Pupil_dataset.mat")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ref_path = OUT / "ctrl_ref.json"
    if ref_path.exists() and "trial" in json.loads(ref_path.read_text()):
        ctrl = json.loads(ref_path.read_text())
    else:
        ctrl = ctrl_reference()
        ref_path.write_text(json.dumps(ctrl))
    child = build_child(args.index, ctrl)
    (OUT / f"session_{args.index:02d}.json").write_text(json.dumps(child, separators=(",", ":")))
    print("ok", ref_path, OUT / f"session_{args.index:02d}.json")


if __name__ == "__main__":
    main()
