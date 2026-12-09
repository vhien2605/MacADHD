"""
Dữ liệu cho slide "bảng ô chấm + đường đi của mắt" (slide_case_gaze.py): đường đi gaze của MỘT trẻ trên đúng các
mảng chấm của một trial tải thấp, đặt cạnh một trẻ Ctrl cùng trial, và các số đo không gian dịch từ ĐÚNG đặc trưng
Oculomotor agent dùng (core/lit_features.py — chỉ trial tải thấp, đoạn gaze liên tục ≥ 100 ms lúc chấm hiển thị):

  bước dịch mắt mỗi 1 ms; M = độ dài bước thường gặp (mode, như _alpha_pdf)
  ngang dài   |Δx| > 3·Mx   — cùng phân bố với α theo phương ngang (gaze_levy_alpha_pdf_x)
  dọc dài     |Δy| > 3·My   — α theo phương dọc (gaze_levy_alpha_pdf_y)
  dài         |Δr| > 3·M    — α mọi hướng (gaze_levy_alpha_pdf)
  tản 100 ms  √MSD(100 ms): mắt rời chỗ cũ bao xa sau 100 ms — MSD(τ) là nguồn của γ (gaze_levy_gamma_msd)

    .venv/bin/python scripts/build_case_gaze.py --index 2 --trial 89
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import gaze as G  # noqa: E402
from core import lit_features as L  # noqa: E402
from core import pupil as P  # noqa: E402
from core.epochs import find_trial_onsets, window_slice  # noqa: E402
from core.loader import load_sessions  # noqa: E402

MAT = "../dataset/Pupil_dataset.mat"
OUT = Path("outputs/case_replay")
CTRL_IDX = list(range(45, 67))
STEP = 20         # ms mỗi điểm vẽ (trung bình các mẫu 1 ms trong 20 ms — đường đi mượt, dễ đọc)
TAU = 100


def mode_of(steps):
    """Đúng cách _alpha_pdf tìm M (bin tuyến tính 0,2 px)."""
    steps = steps[steps > 0]
    lin = np.arange(0.0, np.quantile(steps, 0.99) + 0.2, 0.2)
    counts, lin = np.histogram(steps, bins=lin)
    return max(0.5 * (lin[np.argmax(counts)] + lin[np.argmax(counts) + 1]), 0.2)


def prep(s):
    _, vp = P.preprocess(s.diameter)
    valid = G.valid_mask(s.gaze, vp)
    onsets = find_trial_onsets(s.events)
    enc = [sl for sl in (window_slice(o, "encoding", s.gaze.shape[1]) for o in onsets) if sl is not None]
    return vp, valid, onsets, G.estimate_task_center(s.gaze, valid, enc)


def session_stats(s, vp):
    segs = L.levy_segments(s, vp)
    if not segs:
        return None
    d = np.concatenate([np.diff(x, axis=1) for x in segs], axis=1)
    r = np.hypot(d[0], d[1])
    m, mx, my = mode_of(r), mode_of(np.abs(d[0])), mode_of(np.abs(d[1]))
    acc = [np.sum((x[:, TAU:] - x[:, :-TAU]) ** 2, axis=0) for x in segs if x.shape[1] > TAU]
    f = L.levy_features(s, vp)
    return {"M": m, "Mx": mx, "My": my, "long": float(np.mean(r > 3 * m)), "horiz": float(np.mean(np.abs(d[0]) > 3 * mx)),
            "vert": float(np.mean(np.abs(d[1]) > 3 * my)), "spread": float(np.sqrt(np.mean(np.concatenate(acc)))),
            **{k: float(v) for k, v in f.items()}}


def trial_paths(s, valid, onset, center, st):
    """3 cửa sổ mảng chấm của trial: điểm gaze mỗi 20 ms (so với tâm lưới) + tỉ lệ bước 1 ms dài ngang / dọc trong 20 ms đó."""
    out = []
    for a, b in L.LEVY_DOT_WINDOWS:
        g = s.gaze[:, onset + a:onset + b] - np.asarray(center)[:, None]
        v = valid[onset + a:onset + b]
        d = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
        ok = v & np.r_[False, v[:-1]]
        hx = ok & (d[0] > 3 * st["Mx"])
        vy = ok & (d[1] > 3 * st["My"])
        pts = []
        for i in range(0, b - a, STEP):
            m = v[i:i + STEP]
            if m.sum() < STEP // 2:
                pts.append(None)
                continue
            pts.append([round(float(g[0, i:i + STEP][m].mean()), 1), round(float(g[1, i:i + STEP][m].mean()), 1),
                        round(float(hx[i:i + STEP].mean()), 2), round(float(vy[i:i + STEP].mean()), 2)])
        seg = g[:, v]
        sp = float(np.sqrt(np.mean(np.sum((g[:, TAU:] - g[:, :-TAU]) ** 2, axis=0)[v[TAU:] & v[:-TAU]]))) \
            if (v[TAU:] & v[:-TAU]).sum() > 50 else None
        out.append({"pts": pts, "valid": float(v.mean()), "horiz": float(hx[ok].mean()) if ok.any() else None,
                    "vert": float(vy[ok].mean()) if ok.any() else None, "spread": sp,
                    "off": float(np.mean((np.abs(seg[0]) > 100) | (np.abs(seg[1]) > 100))) if seg.size else None})
    return out


PHASES = ((-500, 0, "fix"), (0, 750, "a1"), (750, 1300, "gap"), (1300, 2050, "a2"), (2050, 2600, "gap"),
          (2600, 3350, "a3"))     # paper: + 500 ms → 3 mảng × 750 ms, cách nhau 500 ms dấu +


def full_path(s, valid, onset, center, st):
    """Cả đoạn từ dấu + tới hết mảng 3, mỗi 20 ms: [x, y, tỉ lệ bước ngang dài, dọc dài, pha]."""
    out = []
    for a, b, ph in PHASES:
        g = s.gaze[:, onset + a:onset + b] - np.asarray(center)[:, None]
        v = valid[onset + a:onset + b]
        d = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
        ok = v & np.r_[False, v[:-1]]
        hx, vy = ok & (d[0] > 3 * st["Mx"]), ok & (d[1] > 3 * st["My"])
        for i in range(0, b - a, STEP):
            m = v[i:i + STEP]
            out.append(None if m.sum() < STEP // 2 else
                       [round(float(g[0, i:i + STEP][m].mean()), 1), round(float(g[1, i:i + STEP][m].mean()), 1),
                        round(float(hx[i:i + STEP].mean()), 2), round(float(vy[i:i + STEP].mean()), 2), ph])
    return out


def candidate_trials(s, valid, onsets, center, st, probe_ok, n=6):
    """Trial tải thấp, suy được chấm (probe_ok), mắt trẻ hợp lệ ≥ 70% ở cả 3 mảng; xếp theo độ gần với mức cả phiên
    của chính trẻ (tỉ lệ bước dài ngang / dọc) — trial ĐIỂN HÌNH của trẻ, không chọn trial đẹp."""
    out = []
    for k, o in enumerate(onsets[:160]):
        if s.trials["Load"][k] != 1 or not probe_ok[k]:
            continue
        tp = trial_paths(s, valid, o, center, st)
        if min(w["valid"] for w in tp) < .7:
            continue
        h = np.mean([w["horiz"] for w in tp]) + 1e-3
        v = np.mean([w["vert"] for w in tp]) + 1e-3
        out.append((abs(np.log(h / (st["horiz"] + 1e-3))) + abs(np.log(v / (st["vert"] + 1e-3))), k))
    return [k for _, k in sorted(out)[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=2)
    ap.add_argument("--trial", type=int, default=0, help="trial tải thấp (1-based); 0 = tự chọn trial điển hình của trẻ")
    args = ap.parse_args()
    s = next(load_sessions(MAT, [args.index]))
    vp, valid, onsets, center = prep(s)
    st = session_stats(s, vp)
    probe_ok = [t["probe_ok"] for t in json.loads((OUT / "ctrl_ref.json").read_text())["trial"]]
    ks = [args.trial - 1] if args.trial else candidate_trials(s, valid, onsets, center, st, probe_ok)
    assert ks and all(s.trials["Load"][k] == 1 for k in ks), "Lévy chỉ tính ở tải thấp — chọn trial tải thấp"
    ctrl = []
    for c in load_sessions(MAT, CTRL_IDX):
        if c.subject == s.subject:                 # trẻ đang xét là Ctrl: không so với chính nó
            continue
        cvp, cvalid, con, cc = prep(c)
        cst = session_stats(c, cvp)
        if cst is None:
            continue
        ctrl.append({"subject": c.subject, "stats": cst,
                     "by_k": {k: (trial_paths(c, cvalid, con[k], cc, cst), full_path(c, cvalid, con[k], cc, cst))
                              for k in ks if k < len(con)}})
        print(f"  Ctrl {c.subject}", flush=True)
    # Ctrl để vẽ cạnh trẻ: tín hiệu tốt ở trial đó, số đo cả phiên gần trung vị Ctrl nhất (điển hình, không chọn đẹp)
    med = {q: np.median([c["stats"][q] for c in ctrl]) for q in ("horiz", "vert", "spread")}
    for k in ks:
        good = [c for c in ctrl if k in c["by_k"] and min(w["valid"] for w in c["by_k"][k][0]) >= .85]
        if good:
            break
    pick = min(good, key=lambda c: sum(abs(np.log(c["stats"][q] / med[q])) for q in med))
    child = {"subject": s.subject, "group": s.group, "age": s.age, "stats": st,
             "trial": trial_paths(s, valid, onsets[k], center, st), "full": full_path(s, valid, onsets[k], center, st)}
    pick = {"subject": pick["subject"], "stats": pick["stats"], "trial": pick["by_k"][k][0], "full": pick["by_k"][k][1]}
    out = {"trial": k + 1, "child": child, "ctrl_pick": pick, "ctrl_stats": [c["stats"] for c in ctrl]}
    (OUT / f"gaze_{args.index:02d}.json").write_text(json.dumps(out, separators=(",", ":")))
    print("trẻ", s.subject, {q: round(st[q], 3) for q in ("horiz", "vert", "long", "spread")}, "| Ctrl trung vị",
          {q: round(float(v), 3) for q, v in med.items()}, "| Ctrl vẽ cạnh:", pick["subject"], "| trial", k + 1)


if __name__ == "__main__":
    main()
