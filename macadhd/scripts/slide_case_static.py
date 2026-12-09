"""Sinh slide "product tĩnh + bằng chứng của agent nối vào" cho một trẻ.

Khác slide phát lại (slide_case_replay.py): không có hoạt ảnh. Một trial được trải theo thời gian thành
dải khung hình (3 mảng chấm → nhiễu → probe), dưới là trục thời gian đồng tử / bấm nút, dải toàn phiên
và các chỉ số lâm sàng — tất cả so với chuẩn 22 trẻ Ctrl cùng chuỗi trial. Bên phải là từng bằng chứng
Board nêu (nguyên văn), mỗi bằng chứng có đường nối tới đúng chỗ trên product, màu theo mức dữ liệu gốc
ủng hộ: xanh = thấy rõ, cam = thấy một phần, đỏ = không thấy / agent gạt đi / agent bỏ sót.

Bằng chứng ánh nhìn và đồng tử được kiểm trên ĐÚNG đại lượng agent dùng (scripts/build_case_levy.py), không qua
chỉ số "gần giống": panel Lévy vẽ phân bố bước dịch mắt mỗi ms (α) và MSD(τ) (γ) của trẻ trên dải 21 Ctrl, khung
mảng chấm (trial tải thấp — Lévy chỉ tính ở tải thấp) tô đỏ chỗ có bước dịch dài, hàng đồng tử toàn phiên vẽ đỉnh
probe theo đơn vị thô (nguồn của pupil_peak_probe_cv / _skew). Bản trước so α với "% saccade > p90 Ctrl" và
đồng tử theo % baseline — hai đại lượng khác — nên thẻ báo "không thấy" dù dữ liệu gốc ủng hộ agent.

Đường nối dùng lại cơ chế `.vx` + `data-to` của khối LINKS trong deck. Ghi giữa marker
STATIC:BEGIN / STATIC:END, ngay sau REPLAY:END.

    .venv/bin/python scripts/build_case_replay.py --index 2
    .venv/bin/python scripts/build_case_levy.py --index 2
    .venv/bin/python scripts/slide_case_static.py --index 2 --trial 89
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.make_slides_audit import renumber  # noqa: E402
from scripts.slide_case_replay import METRICS, TAG, ZONE_C, fmtv, gauge, vn, zone  # noqa: E402

DECK = Path("outputs/bao_cao_slide.html")
DATA = Path("outputs/case_replay")
T0, T1, GS, PS = -500, 7000, 20, 40
DIST = {3: "ảnh trung tính", 4: "lưới trống", 5: "mảng chấm gây nhiễu", 6: "ảnh cảm xúc"}
GREEN, AMBER, RED, GREY = "#2E9E5B", "#D9822B", "#C0392B", "#8A949A"
CHILD, CTRL, GAZE = "#B5673A", "#2F6690", "#2E6F6B"


def phases(tr):
    arr = [t for t, c in tr["ev"] if c in (1, 2)][:3] or [0, 1300, 2600]
    dist = next((t for t, c in tr["ev"] if 3 <= c <= 6), 3900)
    probe = next((t for t, c in tr["ev"] if c == 7), 4950)
    fb = next((t for t, c in tr["ev"] if c == 8), 6450)
    return arr, dist, probe, fb


# ------------------------------------------------------------------ product: dải khung hình
PW, PH, GAP, LBL = 170, 136, 10, 18
HX, HY = 125, 100                # khung cắt ±125 × ±100 px quanh tâm lưới (lưới 200 px chiếm 80% bề ngang)
S = PW / (2 * HX)
FIX_DISP, FIX_MIN = 25, 3        # fixation trên mẫu 20 ms: phân tán ≤ 25 px, ≥ 3 mẫu (60 ms)


def fixations(xs, ys):
    """I-DT trên chuỗi mẫu 20 ms (None = mất tín hiệu) -> [(x, y, số mẫu)]."""
    out, i, n = [], 0, len(xs)
    while i < n:
        if xs[i] is None:
            i += 1
            continue
        j = i + 1
        while j < n and xs[j] is not None:
            wx, wy = xs[i:j + 1], ys[i:j + 1]
            if (max(wx) - min(wx)) + (max(wy) - min(wy)) > FIX_DISP:
                break
            j += 1
        if j - i >= FIX_MIN:
            out.append((float(np.mean(xs[i:j])), float(np.mean(ys[i:j])), j - i))
            i = j
        else:
            i += 1
    return out


def panel(i, title, tr, a, b, heat=None, dots=(), probe=None, conf=None, extra="", pid=None, grid=True, fast=None):
    x0 = i * (PW + GAP)
    P = lambda gx, gy: (x0 + (max(-HX, min(HX, gx)) + HX) * S, LBL + (max(-HY, min(HY, gy)) + HY) * S)  # noqa: E731
    out = [f'<g id="{pid or ""}">' if pid else "<g>",
           f'<text x="{x0 + PW / 2}" y="12" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1F2A30">{title}</text>',
           f'<rect x="{x0}" y="{LBL}" width="{PW}" height="{PH}" rx="5" fill="#E9ECEE"/>']
    gx0, gy0 = P(-100, -100)
    if grid:
        out.append(f'<rect x="{gx0:.1f}" y="{gy0:.1f}" width="{200 * S:.1f}" height="{200 * S:.1f}" fill="#fff" stroke="#9AA4AA"/>')
        for k in range(1, 4):
            out.append(f'<line x1="{gx0 + 50 * k * S:.1f}" x2="{gx0 + 50 * k * S:.1f}" y1="{gy0:.1f}" y2="{gy0 + 200 * S:.1f}" stroke="#D5DADD"/>'
                       f'<line y1="{gy0 + 50 * k * S:.1f}" y2="{gy0 + 50 * k * S:.1f}" x1="{gx0:.1f}" x2="{gx0 + 200 * S:.1f}" stroke="#D5DADD"/>')
    cell = lambda c: P(-75 + 50 * (c % 4), -75 + 50 * (c // 4))  # noqa: E731
    if heat is not None:
        m = max(heat) or 1
        for c, v in enumerate(heat):
            cx, cy = cell(c)
            out.append(f'<rect x="{cx - 24 * S:.1f}" y="{cy - 24 * S:.1f}" width="{48 * S:.1f}" height="{48 * S:.1f}" '
                       f'fill="{CTRL}" fill-opacity="{.30 * v / m:.2f}"/>')
    for j, c in enumerate(dots):
        cx, cy = cell(c)
        op = .25 + (conf[j] if conf else .4)
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{15 * S:.1f}" fill="#5B6A72" fill-opacity="{min(op, .7):.2f}"/>')
    if probe is not None:
        cx, cy = cell(probe)
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{15 * S:.1f}" fill="#5B6A72" fill-opacity=".75"/>')
    # gaze của trẻ trong cửa sổ [a, b): mẫu thô mờ + scanpath (fixation đánh số, mũi tên saccade)
    ia, ib = (a - T0) // GS, min((b - T0) // GS, len(tr["gx"]))
    xs, ys = tr["gx"][ia:ib], tr["gy"][ia:ib]
    n = sum(x is not None for x in xs)
    off_n = sum(x is not None and (abs(x) > 100 or abs(y) > 100) for x, y in zip(xs, ys))
    for j, (x, y) in enumerate(zip(xs, ys)):
        if x is not None:
            px, py = P(x, y)
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.1" fill="{GAZE}" fill-opacity=".28"/>')
    fx = fixations(xs, ys)
    pts = [P(x, y) for x, y, _ in fx]
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#fff" stroke-width="4.2" stroke-linecap="round"/>'
                   f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#0F4744" stroke-width="1.8" '
                   f'marker-end="url(#sx-arrow)"/>')
    for k, ((x, y, d), (px, py)) in enumerate(zip(fx, pts)):
        off = abs(x) > 100 or abs(y) > 100
        r = 3.2 + 2.4 * np.sqrt(d * GS / 100)
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="{AMBER if off else GAZE}" fill-opacity=".78" '
                   f'stroke="#fff" stroke-width="1.2"/>'
                   f'<text x="{px:.1f}" y="{py + 3:.1f}" text-anchor="middle" font-size="{8 if r >= 6 else 7}" font-weight="700" fill="#fff">{k + 1}</text>')
    # bước dịch dài (đuôi Lévy): mẫu 20 ms có ≥ nửa số bước 1 ms dài hơn 3·M — vẽ trên cùng
    for j, (x, y) in enumerate(zip(xs, ys)):
        f = (fast or {}).get(ia + j)
        if x is not None and f is not None and f >= .5:
            px, py = P(x, y)
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="none" stroke="{RED}" stroke-width="1.6"/>')
    share = f"mắt ngoài lưới {round(100 * off_n / n)}%" if n else "mất tín hiệu mắt"
    if fast is not None:
        inw = [f for k, f in fast.items() if ia <= k < ib]
        if inw:
            share += f" · bước dài {round(100 * np.mean(inw))}%"
    oid = f' id="{pid}_off"' if pid else ""
    out.append(f'<text{oid} x="{x0 + 4}" y="{LBL + PH - 5}" font-size="9.5" fill="{AMBER if n and off_n / n > .1 else "#5B6A72"}">{share}</text>')
    out.append(extra)
    out.append("</g>")
    return "".join(out), (x0 + PW / 2, LBL + PH)


def product_svg(tr, R, C, child, lv=None):
    arr, dist, probe, fb = phases(tr)
    fast = None
    if lv:
        fast = {b: f for b, f in lv["child"]["fast"].get(str(tr["k"]), [])}
    end_probe = tr["press"][0] if tr["press"] else fb
    parts, feet = [], []
    for w in range(3):
        g, ft = panel(w, f"Mảng {w + 1} · {tr['load']} chấm", tr, arr[w], arr[w] + 750, heat=R["heat"][w],
                      dots=R["dots"][w], conf=R["conf"][w], pid=f"st_arr{w}", fast=fast)
        parts.append(g)
        feet.append((ft, arr[w], arr[w] + 750))
    g, ft = panel(3, f"Nhiễu · {DIST[tr['dist']]}", tr, dist, dist + 500, pid="st_dist",
                  grid=tr["dist"] in (4, 5))
    parts.append(g)
    feet.append((ft, dist, dist + 500))
    yes = tr["press"] and tr["press"][1] == 9
    right = tr["press"] and (yes == (tr["corr"] == 1))
    x0 = 4 * (PW + GAP)
    lab = ("không bấm" if not tr["press"] else f"bấm {'CÓ' if yes else 'KHÔNG'} · {'đúng' if right else 'SAI'} · {tr['rt']} ms")
    extra = (f'<rect x="{x0 + 8}" y="{LBL + 4}" width="{PW - 16}" height="17" rx="8" fill="{"#DDF0E3" if right else "#FBE3D6"}"/>'
             f'<text x="{x0 + PW / 2}" y="{LBL + 16}" text-anchor="middle" font-size="10.5" font-weight="700" '
             f'fill="{"#23784A" if right else "#B5541E"}">Trẻ {lab}</text>')
    g, ft = panel(4, f"Probe · đáp án {'CÓ' if tr['corr'] == 1 else 'KHÔNG'}", tr, probe, end_probe, heat=R["heat"][3],
                  probe=R["probe"], extra=extra, pid="st_probe")
    parts.append(g)
    feet.append((ft, probe, end_probe))
    ctrl_lab = (f'<text x="{x0 + PW / 2}" y="{LBL + PH + 12}" text-anchor="middle" font-size="10" fill="{CTRL}">'
                f'Ctrl cùng trial: {R["n_right"]}/{R["n_ans"]} trả lời đúng</text>')
    parts.append(ctrl_lab)

    # ---- trục thời gian: đồng tử + bấm nút
    ty0, ty1 = 180, 268
    X = lambda t: 34 + (t - T0) / (T1 - T0) * 846  # noqa: E731
    Y = lambda v: ty1 - (max(-15, min(40, v)) + 15) / 55 * (ty1 - ty0 - 14)  # noqa: E731
    tl = []
    bands = [(arr[w], arr[w] + 750, f"Mảng {w + 1}") for w in range(3)] + [(dist, dist + 500, "Nhiễu"), (probe, fb, "Probe")]
    for a, b, name in bands:
        tl.append(f'<rect x="{X(a):.1f}" y="{ty0}" width="{X(b) - X(a):.1f}" height="{ty1 - ty0}" fill="#EEF2F2"/>'
                  f'<text x="{(X(a) + X(b)) / 2:.1f}" y="{ty0 + 10}" text-anchor="middle" font-size="9.5" fill="#5B6A72">{name}</text>')
    for (fx, fy), a, b in feet:
        tl.append(f'<path d="M{fx:.1f} {fy + 14} L{(X(a) + X(b)) / 2:.1f} {ty0}" stroke="#B8C2C8" stroke-dasharray="2 3" fill="none"/>')
    for v in (0, 10, 20, 30):
        tl.append(f'<line x1="34" x2="880" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{"#9AA4AA" if v == 0 else "#E1DCD1"}" '
                  f'stroke-dasharray="{"" if v == 0 else "2 3"}"/><text x="30" y="{Y(v) + 3:.1f}" text-anchor="end" font-size="9" fill="#8A949A">{v}%</text>')
    up = [f"{X(T0 + k * PS):.1f},{Y(m + s):.1f}" for k, (m, s) in enumerate(zip(R["pm"], R["ps"]))]
    lo = [f"{X(T0 + k * PS):.1f},{Y(m - s):.1f}" for k, (m, s) in enumerate(zip(R["pm"], R["ps"]))][::-1]
    tl.append(f'<polygon points="{" ".join(up + lo)}" fill="{CTRL}" fill-opacity=".14"/>')
    tl.append('<polyline points="' + " ".join(f"{X(T0 + k * PS):.1f},{Y(m):.1f}" for k, m in enumerate(R["pm"])) +
              f'" fill="none" stroke="{CTRL}" stroke-width="1.4" stroke-dasharray="4 3"/>')
    seg, segs = [], []
    for k, v in enumerate(tr["pup"]):
        if v is None:
            segs, seg = segs + ([seg] if seg else []), []
        else:
            seg.append(f"{X(T0 + k * PS):.1f},{Y(v):.1f}")
    segs += [seg] if seg else []
    tl += [f'<polyline points="{" ".join(s)}" fill="none" stroke="{CHILD}" stroke-width="2.2"/>' for s in segs]
    # vùng neo: đồng tử pha probe
    tl.append(f'<rect id="st_pupil_probe" x="{X(probe):.1f}" y="{ty0 + 14}" width="{X(fb) - X(probe):.1f}" height="{ty1 - ty0 - 14}" '
              f'fill="none" stroke="{CHILD}" stroke-dasharray="3 2"/>')
    if R["rt_q"]:
        a, b = X(probe + R["rt_q"][0]), X(probe + R["rt_q"][2])
        tl.append(f'<rect x="{a:.1f}" y="{ty0 + 14}" width="{b - a:.1f}" height="{ty1 - ty0 - 14}" fill="{CTRL}" fill-opacity=".12"/>')
    if tr["press"]:
        xp = X(tr["press"][0])
        tl.append(f'<line id="st_press" x1="{xp:.1f}" x2="{xp:.1f}" y1="{ty0 + 14}" y2="{ty1}" stroke="#1F2A30" stroke-width="1.5"/>'
                  f'<text x="{xp + 3:.1f}" y="{ty0 + 24}" font-size="9.5" fill="#1F2A30">bấm</text>')
    tl.append(f'<text x="880" y="{ty1 + 12}" text-anchor="end" font-size="9.5" fill="#5B6A72">'
              f'<tspan fill="{CHILD}" font-weight="700">━ đồng tử trẻ</tspan>  <tspan fill="{CTRL}">┅ Ctrl cùng trial ± 1 SD · ▮ Ctrl bấm (25–75%)</tspan>'
              f'  · ms so với mảng chấm 1</text>')

    # ---- dải toàn phiên
    T = child["trials"]
    PQ = lv["ctrl_peak_q"] if lv else C["peak_q"]
    sy = 300
    w = 846 / len(T)
    X2 = lambda k: 34 + k * w  # noqa: E731
    rY = lambda v: sy + 60 - min(v, 1600) / 1600 * 40  # noqa: E731
    pY0 = sy + 100
    pY = lambda v: pY0 - max(-15, min(40, v)) / 40 * 26  # noqa: E731
    if lv:   # đỉnh probe đơn vị thô EyeLink — đúng đại lượng của pupil_peak_probe_cv / _skew
        pY = lambda v: pY0 - max(-800, min(2600, v)) / 2600 * 30  # noqa: E731
    ses = [f'<text x="34" y="{sy - 6}" font-size="11" font-weight="700" fill="#1F2A30">Toàn phiên · {len(T)} trial</text>',
           f'<text x="30" y="{sy + 10}" text-anchor="end" font-size="9" fill="#8A949A">KQ</text>'
           f'<text x="30" y="{sy + 46}" text-anchor="end" font-size="9" fill="#8A949A">RT</text>'
           f'<text x="30" y="{pY0 - 6}" text-anchor="end" font-size="9" fill="#8A949A">ĐT</text>',
           f'<rect x="34" y="{rY(C["rt_q"][4]):.1f}" width="846" height="{rY(C["rt_q"][0]) - rY(C["rt_q"][4]):.1f}" fill="{CTRL}" fill-opacity=".08"/>',
           f'<rect x="34" y="{pY(PQ[3]):.1f}" width="846" height="{pY(PQ[1]) - pY(PQ[3]):.1f}" fill="{CTRL}" fill-opacity=".12"/>']
    for k, t in enumerate(T):
        col = "#4A4F52" if t["press"] is None else (GREEN if t["perf"] == 1 else AMBER)
        ses.append(f'<rect x="{X2(k) + .2:.1f}" y="{sy}" width="{w - .4:.2f}" height="12" fill="{col}"/>')
        if t["rt"] is not None:
            ses.append(f'<rect x="{X2(k) + .2:.1f}" y="{rY(t["rt"]):.1f}" width="{w - .4:.2f}" height="{sy + 60 - rY(t["rt"]):.1f}" fill="#7C8B93"/>')
        pk = (lv["child"]["peak_raw"][t["k"]] if t["k"] < len(lv["child"]["peak_raw"]) else None) if lv else t["peak"]
        if pk is not None:
            y = pY(pk)
            out_ = lv and (pk > PQ[4] or pk < PQ[0])     # ngoài p5–p95 của mọi trial Ctrl
            ses.append(f'<rect x="{X2(k) + .2:.1f}" y="{min(y, pY0):.1f}" width="{w - .4:.2f}" height="{abs(pY0 - y):.1f}" '
                       f'fill="{RED if out_ else CHILD}"/>')
    k0 = tr["k"]
    ses.append(f'<rect x="{X2(k0) - 1:.1f}" y="{sy - 2}" width="{w + 2:.1f}" height="{pY0 + 28 - sy:.1f}" fill="none" stroke="#1F2A30" stroke-width="1.4"/>'
               f'<text x="{X2(k0) + w / 2:.1f}" y="{pY0 + 38}" text-anchor="middle" font-size="9" fill="#1F2A30">trial {k0 + 1}</text>')
    om = np.array([t["press"] is None for t in T], float)
    win = 20
    best = int(np.argmax(np.convolve(om, np.ones(win), "valid")))
    n_om = int(om[best:best + win].sum())
    dense = n_om >= 6 or not lv
    ses.append(f'<rect id="st_omit" x="{X2(best):.1f}" y="{sy - 3}" width="{win * w:.1f}" height="18" fill="none" '
               f'stroke="{RED if dense else "none"}" stroke-width="1.6" rx="3"/>'
               + (f'<text x="{X2(best) + win * w / 2:.1f}" y="{sy - 6}" text-anchor="middle" font-size="9.5" fill="{RED}">'
                  f'{n_om}/{win} trial liền không bấm</text>' if dense else ""))
    ses.append(f'<rect id="st_rtrow" x="34" y="{sy + 18}" width="846" height="44" fill="none"/>'
               f'<rect id="st_peakrow" x="34" y="{pY0 - 30}" width="846" height="44" fill="none"/>')
    H = pY0 + 44
    if lv:
        cv, sk = lv["px"]["pupil_peak_probe_cv"], lv["px"]["pupil_peak_probe_skew"]
        ses.append(f'<text x="880" y="{sy - 6}" text-anchor="end" font-size="9.5" fill="#5B6A72">ĐT = đỉnh đồng tử pha probe '
                   f'(đơn vị thô, như agent) · <tspan fill="{RED}" font-weight="700">đỏ = ngoài p5–p95 trial Ctrl · CV {vn(cv[0], 2)}'
                   f' (cao hơn {cv[1]}/{cv[2]} Ctrl) · lệch {vn(sk[0], 1)} (cao hơn {sk[1]}/{sk[2]} Ctrl)</tspan></text>')
        g, H = levy_strip(lv, H + 6)
        ses.append(g)
    defs = ('<defs><marker id="sx-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
            '<path d="M0 0L10 5L0 10z" fill="#0F4744"/></marker></defs>')
    body = defs + "".join(parts) + "".join(tl) + "".join(ses)
    return f'<svg viewBox="0 0 890 {H}" style="display:block;width:100%;height:auto">{body}</svg>', n_om, win


def _band(curves):
    a = np.array([[np.nan if v is None else v for v in c] for c in curves], float)
    return np.nanpercentile(a, 10, 0), np.nanmedian(a, 0), np.nanpercentile(a, 90, 0)


def levy_strip(lv, y0):
    """Hai đồ thị của ĐÚNG đặc trưng Oculomotor agent: phân bố bước dịch mắt mỗi ms (α) và MSD(τ) (γ)."""
    ch, ctrl, u, taus = lv["child"], lv["ctrl"], np.array(lv["u"]), np.array(lv["taus"])
    top, bot = y0 + 32, y0 + 112
    out = [f'<text x="34" y="{y0 + 8}" font-size="11" font-weight="700" fill="#1F2A30">Ánh nhìn lúc nhìn mảng chấm '
           f'(mọi trial tải thấp) — vẽ đúng đại lượng Oculomotor agent dùng</text>',
           f'<text x="880" y="{y0 + 8}" text-anchor="end" font-size="9.5" fill="#5B6A72">'
           f'<tspan fill="{CHILD}" font-weight="700">━ trẻ</tspan>  <tspan fill="{CTRL}">┅ Ctrl trung vị · ▮ Ctrl p10–p90 '
           f'({len(ctrl)} trẻ)</tspan></text>']
    mids = np.sqrt(u[:-1] * u[1:])

    def plot(x0, x1, xs, curves, child, title, xlab, pid, notes, fit=None, corner="tr"):
        lo, md, hi = _band(curves)
        cv = np.array([np.nan if v is None else v for v in child], float)
        allv = np.concatenate([lo[np.isfinite(lo)], hi[np.isfinite(hi)], cv[np.isfinite(cv)]])
        allv = allv[allv > 0]
        ya, yb = np.log10(allv.min()), np.log10(allv.max())
        X = lambda v: x0 + (np.log10(v) - np.log10(xs[0])) / (np.log10(xs[-1]) - np.log10(xs[0])) * (x1 - x0)  # noqa: E731
        Y = lambda v: bot - (np.log10(v) - ya) / (yb - ya) * (bot - top)  # noqa: E731
        o = [f'<g id="{pid}"><rect x="{x0}" y="{top}" width="{x1 - x0}" height="{bot - top}" fill="#F6F8F9" stroke="#D5DADD"/>',
             f'<text x="{x0}" y="{top - 5}" font-size="10" font-weight="700" fill="#3E4C54">{title}</text>']
        if fit:
            o.append(f'<rect x="{X(fit[0]):.1f}" y="{top}" width="{X(fit[1]) - X(fit[0]):.1f}" height="{bot - top}" '
                     f'fill="{CTRL}" fill-opacity=".07"/><text x="{X(fit[1]) - 3:.1f}" y="{top + 10}" text-anchor="end" font-size="8.5" '
                     f'fill="{CTRL}">vùng fit α: M → {vn(fit[1], 1)}·M</text>')
        ok = np.isfinite(lo) & np.isfinite(hi) & (lo > 0)
        up = [f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs[ok], hi[ok])]
        dn = [f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs[ok], lo[ok])][::-1]
        o.append(f'<polygon points="{" ".join(up + dn)}" fill="{CTRL}" fill-opacity=".18"/>')
        o.append('<polyline points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, md) if np.isfinite(b) and b > 0) +
                 f'" fill="none" stroke="{CTRL}" stroke-width="1.4" stroke-dasharray="4 3"/>')
        o.append('<polyline points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, cv) if np.isfinite(b) and b > 0) +
                 f'" fill="none" stroke="{CHILD}" stroke-width="2.4"/>')
        for j, t in enumerate(notes):   # kết luận đặt trong khung, ở góc trống của đồ thị
            ny = top + 13 + 11.5 * j if corner == "tl" else bot - 7 - 11.5 * (len(notes) - 1 - j)
            o.append(f'<text x="{x0 + 6}" y="{ny:.1f}" font-size="9.5" font-weight="700" paint-order="stroke" stroke="#F6F8F9" '
                     f'stroke-width="3" fill="{RED if j == 0 else "#3E4C54"}">{t}</text>')
        o.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{bot + 10}" text-anchor="middle" font-size="8.5" fill="#8A949A">{xlab}</text></g>')
        return "".join(o)

    a, ax, g = lv["fx"]["gaze_levy_alpha_pdf"], lv["fx"]["gaze_levy_alpha_pdf_x"], lv["fx"]["gaze_levy_gamma_msd"]
    gt3c = np.median([c["gt3"] for c in ctrl])
    out.append(plot(34, 440, mids, [c["dens"] for c in ctrl], ch["dens"],
                    "Độ dài bước dịch mắt mỗi 1 ms — phân bố (log–log)", "độ dài bước ÷ bước thường gặp M", "st_levy_pdf",
                    [f"đuôi dày: α {vn(a[0], 2)}, thấp hơn {a[2] - a[1]}/{a[2]} Ctrl",
                     f"ngang: α {vn(ax[0], 2)}, thấp hơn {ax[2] - ax[1]}/{ax[2]} Ctrl",
                     f"bước > 3·M: trẻ {round(100 * ch['gt3'])}% · Ctrl {round(100 * gt3c)}%"], fit=(1, lv["k"]), corner="bl"))
    ms = lambda c: [None if v is None or c[0] is None else v / c[0] for v in c]  # noqa: E731
    out.append(plot(480, 880, taus.astype(float), [ms(c["msd"]) for c in ctrl], ms(ch["msd"]),
                    "Mắt tản ra theo thời gian: MSD(τ) ÷ MSD(1 ms) (log–log)", "τ (ms)", "st_levy_msd",
                    [f"dốc hơn: γ {vn(g[0], 2)}, cao hơn {g[1]}/{g[2]} Ctrl",
                     f"Ctrl trung vị γ {vn(float(np.median([c['gaze_levy_gamma_msd'] for c in ctrl])), 2)}"], corner="tl"))
    return "".join(out), bot + 16


# ------------------------------------------------------------------ bằng chứng của agent
# đặc trưng agent -> (neo trên product, chỉ số phần mềm dùng để kiểm, nhãn chỗ nối, thứ tự dọc)
PRODUCT = [
    (("behav_dprime", "behav_accuracy"), ("st_probe", ("dprime", "fa"), "khung Probe", 2)),
    (("behav_rt", "behav_correct"), ("st_rtrow", ("rt_cv",), "hàng RT", 6)),
    (("behav_lapse_rate", "behav_omission"), ("st_omit", ("omission",), "cụm bỏ sót", 5)),
    (("pupil_tepr_probe_cv", "pupil_peak_probe_cv", "pupil_slope_probe_cv", "pupil_peak_probe_skew",
      "pupil_tepr_probe_skew"), ("st_peakrow", ("pupil_peak_iqr",), "hàng đồng tử", 7)),
    (("pupil_tepr_probe", "pupil_load_effect", "pupil_tepr_peak"), ("st_pupil_probe", ("pupil_peak",), "đồng tử pha probe", 4)),
    (("gaze_levy",), ("st_arr2", ("long_jump",), "khung mảng chấm", 1)),
]
# bất thường trên product mà báo cáo có thể bỏ sót: chỉ số -> (neo, nhãn, thứ tự, tiêu đề)
MISSABLE = {
    "omission": ("st_omit", "cụm bỏ sót", 5, "Trẻ bỏ trống nhiều lượt"),
    "rt_median": ("st_press", "lúc bấm", 4.5, "Trẻ bấm trả lời vội"),
    "on_grid": ("st_probe_off", "mắt ngoài lưới", 3, "Mắt rời vùng bài test"),
    "fa": ("st_probe", "khung Probe", 2, "Trẻ hay nhận chấm chưa thấy là đã thấy"),
}


# đặc trưng agent kiểm bằng CHÍNH giá trị của nó (cùng hàm tính) -> (neo, nhãn chỗ nối, thứ tự dọc, tên)
EXACT = [
    (("gaze_levy_alpha_pdf_x",), ("st_levy_pdf", "đồ thị bước dịch mắt", 1, "α Lévy theo phương ngang")),
    (("gaze_levy_alpha_pdf_y",), ("st_levy_pdf", "đồ thị bước dịch mắt", 1, "α Lévy theo phương dọc")),
    (("gaze_levy_alpha_pdf",), ("st_levy_pdf", "đồ thị bước dịch mắt", 1, "α Lévy của bước dịch mắt")),
    (("gaze_levy_gamma_msd",), ("st_levy_msd", "đồ thị MSD", 1, "độ dốc tản γ")),
    (("gaze_levy_alpha_dfa",), ("st_levy_msd", "đồ thị MSD", 1, "α Lévy ước lượng bằng DFA")),
    (("pupil_peak_probe_cv",), ("st_peakrow", "hàng đồng tử (thô)", 7, "CV đỉnh đồng tử giữa các lượt")),
    (("pupil_peak_probe_skew",), ("st_peakrow", "hàng đồng tử (thô)", 7, "độ lệch phân bố đỉnh đồng tử")),
    (("pupil_peak_probe_sd",), ("st_peakrow", "hàng đồng tử (thô)", 7, "SD đỉnh đồng tử giữa các lượt")),
    (("pupil_tonic_baseline",), ("st_g_base", "đồng tử lúc nghỉ", 7, "đồng tử lúc nghỉ (đơn vị thô)")),
]


def exact_of(feature):
    return next((m for prefixes, m in EXACT if feature.startswith(prefixes)), None)


def exact_values(subject, group, lv):
    """{đặc trưng: (giá trị trẻ, số Ctrl thấp hơn trẻ, số Ctrl)} — Lévy từ build_case_levy, còn lại features.csv."""
    out = {k: v for k, v in lv["fx"].items()}
    f = pd.read_csv("data/processed/features.csv")
    ctrl, me = f[f.group == "Ctrl"], f[(f.subject == subject) & (f.group == group)].iloc[0]
    for (pre,), _ in EXACT:
        if pre in f.columns and pre not in out:
            ref = ctrl[pre].dropna().to_numpy()
            out[pre] = (float(me[pre]), int((ref < me[pre]).sum()), len(ref))
    return out


def exact_fact(name, v):
    val, below, n = v
    hi = below / n >= .5
    rel = f"cao hơn {below}/{n}" if hi else f"thấp hơn {n - below}/{n}"
    num = vn(val, 0) if abs(val) >= 100 else vn(val, 2)
    return f"{name} {num} ({rel} Ctrl)", below / n >= .9 or below / n <= .1


def product_of(feature):
    return next((m for prefixes, m in PRODUCT if feature.startswith(prefixes)), None)


def cards(case, child, ctrl, tr, R, n_om, win, ex=None):
    """Mỗi mục quan sát của báo cáo cho bác sĩ -> một thẻ, nối tới chỗ tương ứng trên product; màu theo dữ liệu gốc."""
    crep = json.loads((Path("outputs/exp_mas_trace_macdys") / TAG / "clinical_reports_nemotron.json").read_text())[f"{child['subject']:02d}"]
    ev = {e["id"]: e for e in crep["evidence"]}
    cl = child["clinical"]
    ref = {k: np.array([c[k] for c in ctrl["clinical"]], float) for k, *_ in METRICS}
    side = {m[0]: m[3] for m in METRICS}
    names = {m[0]: (m[1], m[2]) for m in METRICS}

    def status(keys):
        zs = {k: zone(cl[k], ref[k], side[k]) for k in keys}
        bad = [k for k, (z, *_) in zs.items() if z in ("Bất thường", "Theo dõi")]
        return bool(bad), zs

    def fact(k, zs):
        z, below, n = zs[k]
        rel = f"thấp hơn {n - below}/{n}" if side[k] == "low" else f"cao hơn {below}/{n}"
        return f"{names[k][0].lower()} {fmtv(cl[k], names[k][1])} ({rel} Ctrl)"

    def chips(t):
        return re.sub(r"\[(E\d+)\]", r'<span class="sx-e">\1</span>', html.escape(t))

    C, covered = [], set()
    for o in crep["observations"]:
        ids = [i for i in re.findall(r"\[(E\d+)\]", o["text"]) if i in ev]
        links, facts, oks, order = {}, [], [], 9
        unk = []
        for i in ids:
            e = exact_of(ev[i]["feature"]) if ex else None
            if e and ev[i]["feature"] in ex:
                anchor, lab, od, name = e
                fct, ok = exact_fact(name, ex[ev[i]["feature"]])
                oks.append(ok)
                order = min(order, od)
                if anchor not in links or not ok:
                    links[anchor] = (lab, GREEN if ok else RED)
                facts.append(f"{fct} [{i}]")
                continue
            m = product_of(ev[i]["feature"])
            if not m:
                unk.append(i)
                continue
            anchor, keys, lab, od = m
            covered.update(keys)
            ok, zs = status(keys)
            oks.append(ok)
            order = min(order, od)
            if anchor not in links:
                links[anchor] = (lab, GREEN if ok else RED)
                facts += [fact(k, zs) for k in keys]
        if not oks:
            col, v = GREY, "Không kiểm được bằng mắt"
        elif all(oks):
            col, v = GREEN, "Thấy rõ trên product"
        elif any(oks):
            col, v = AMBER, "Thấy một phần"
        else:
            col, v = RED, "Không thấy trên product"
        see = ("Product: " + "; ".join(facts) + ".") if facts else ""
        see = re.sub(r"\[(E\d+)\]", r'<span class="sx-e">\1</span>', see)
        if unk:
            see += f" {', '.join(unk)}: chỉ số không có trên product (chỉ kiểm được bằng thống kê)."
        C.append(dict(c=col, v=v, src=o["domain"], q=chips(o["text"]), see=see,
                      to=[(a, lab, c) for a, (lab, c) in links.items()], o=order))
    for k, (anchor, lab, od, title) in MISSABLE.items():
        ok, zs = status((k,))
        if ok and k not in covered:
            C.append(dict(c=RED, v="Báo cáo bỏ sót", src="Không có trong báo cáo", q=title,
                          see=f"Product: {fact(k, zs)}.", to=[(anchor, lab, RED)], o=od))
    C.sort(key=lambda c: c["o"])
    out = []
    for c in C:
        tags = "".join(f'<span class="sx-to" data-to="{a}" data-c="{col}" style="border-color:{col};color:{col}">◂ {lab}</span>'
                       for a, lab, col in c["to"]) or '<span class="sx-to" style="border-color:#B8C2C8;color:#8A949A">không có chỗ nối</span>'
        out.append(f'<div class="sx-card" style="border-left-color:{c["c"]}"><div class="sx-h">{tags}'
                   f'<b class="sx-v" style="background:{c["c"]}">{c["v"]}</b></div>'
                   f'<div class="sx-q"><span>{html.escape(c["src"])}:</span> {c["q"]}</div>'
                   f'<div class="sx-s">{c["see"]}</div></div>')
    n = {GREEN: 0, AMBER: 0, RED: 0, GREY: 0}
    for c in C:
        n[c["c"]] += 1
    return "".join(out), n, len(C), crep


def gauges(child, ctrl, lv=None):
    keys = ["dprime", "fa", "omission", "rt_median", "rt_cv", "pupil_peak", "on_grid", "long_jump"]
    names = dict((m[0], (m[1], m[2], m[3])) for m in METRICS)
    if lv:
        keys = ["dprime", "fa", "omission", "rt_median", "rt_cv", "on_grid"]
        names.update(dprime=("Độ nhạy trí nhớ d′", "f2", "low"), fa=("Báo động giả", "pct", "high"),
                     omission=("Bỏ sót (không bấm)", "pct", "high"), rt_median=("RT trung vị (thấp = vội)", "ms", "low"),
                     rt_cv=("Dao động RT (CV)", "f2", "high"), on_grid=("Mắt trong lưới", "pct", "low"))
    ref = {k: np.array([c[k] for c in ctrl["clinical"]], float) for k in keys}
    cells = []
    for k in keys:
        name, f, side = names[k]
        v = child["clinical"][k]
        zz, below, n = zone(v, ref[k], side)
        rel = f"thấp hơn {n - below}/{n}" if side == "low" else f"cao hơn {below}/{n}"
        cells.append(f'<div class="sx-g"><div class="sx-gn">{name}</div><div class="sx-gv">{fmtv(v, f)}</div>'
                     f'<span id="st_g_{k}">{gauge(v, ref[k], ZONE_C[zz])}</span>'
                     f'<div class="sx-gz" style="color:{ZONE_C[zz]}">{zz} <small>· {rel} Ctrl</small></div></div>')
    if lv:   # 2 đồng hồ đo ĐÚNG đặc trưng agent dùng
        f = pd.read_csv("data/processed/features.csv")
        me = f[(f.subject == child["subject"]) & (f.group == child["group"])].iloc[0]
        base_ref = f[f.group == "Ctrl"].pupil_tonic_baseline.to_numpy(float)
        a_ref = np.array([c["gaze_levy_alpha_pdf"] for c in lv["ctrl"]], float)
        for gid, name, v, ref, side, txt in (
                ("st_g_base", "Đồng tử lúc nghỉ (thô)", float(me.pupil_tonic_baseline), base_ref, "high",
                 vn(float(me.pupil_tonic_baseline), 0)),
                ("st_g_alpha", "α Lévy (thấp = bước dài)", lv["fx"]["gaze_levy_alpha_pdf"][0], a_ref, "low",
                 vn(lv["fx"]["gaze_levy_alpha_pdf"][0], 2))):
            zz, below, n = zone(v, ref, side)
            rel = f"thấp hơn {n - below}/{n}" if side == "low" else f"cao hơn {below}/{n}"
            cells.append(f'<div class="sx-g"><div class="sx-gn">{name}</div><div class="sx-gv">{txt}</div>'
                         f'<span id="{gid}">{gauge(v, ref, ZONE_C[zz])}</span>'
                         f'<div class="sx-gz" style="color:{ZONE_C[zz]}">{zz} <small>· {rel} Ctrl</small></div></div>')
    return "".join(cells)


def build(index, trial_no):
    child = json.loads((DATA / f"session_{index:02d}.json").read_text())
    ctrl = json.loads((DATA / "ctrl_ref.json").read_text())
    case = json.loads((Path("outputs/exp_mas_trace_macdys") / TAG / "cases.json").read_text())[f"{child['subject']:02d}"]
    tr = child["trials"][trial_no - 1]
    R = ctrl["trial"][tr["k"]]
    assert R["probe_ok"], "trial này suy luận chấm không nhất quán — chọn trial khác"
    lv = None
    if (DATA / f"levy_{index:02d}.json").exists():
        lv = json.loads((DATA / "levy_ctrl.json").read_text())
        lv["ctrl_peak_q"] = lv.pop("peak_raw_q")
        lv["child"] = json.loads((DATA / f"levy_{index:02d}.json").read_text())
        lv["fx"] = {}
        for k in ("gaze_levy_alpha_pdf", "gaze_levy_alpha_pdf_x", "gaze_levy_alpha_pdf_y", "gaze_levy_alpha_dfa",
                  "gaze_levy_gamma_msd"):
            ref = np.array([c[k] for c in lv["ctrl"]], float)
            lv["fx"][k] = (lv["child"][k], int((ref < lv["child"][k]).sum()), len(ref))
        lv["px"] = exact_values(child["subject"], child["group"], {"fx": {}})
        ex = {**lv["px"], **lv["fx"]}
    svg, n_om, win = product_svg(tr, R, ctrl, child, lv)
    card_html, n, n_all, crep = cards(case, child, ctrl, tr, R, n_om, win, ex if lv else None)
    bf = case["board_final"]
    return f'''<!-- STATIC:BEGIN -->
<section class="slide">
<style>
  .sx{{display:grid;grid-template-columns:minmax(0,1.32fr) minmax(0,1fr);gap:46px;align-items:start}}
  .sx-app{{background:#fff;border:1px solid #C9D3DA;border-radius:10px;overflow:hidden;box-shadow:0 4px 18px rgba(31,42,48,.08)}}
  .sx-bar{{background:#1F2A30;color:#C9D3DA;font-size:12px;padding:6px 10px}} .sx-bar b{{color:#F6E7DD}}
  .sx-pat{{background:#EEF2F4;border-bottom:1px solid #D7DEE2;padding:5px 12px;font-size:12px;display:flex;flex-wrap:wrap;gap:3px 14px;color:#3E4C54}}
  .sx-body{{padding:8px 12px 10px}}
  .sx-gs{{display:grid;grid-template-columns:repeat({4 if not lv else 8},minmax(0,1fr));gap:6px 8px;margin-top:4px}}
  .sx-gs.k8 .sx-gn{{font-size:10px;min-height:2.5em}} .sx-gs.k8 .sx-gz small{{display:block}}
  .sx-g{{font-size:11px;line-height:1.25}} .sx-gn{{color:var(--muted)}} .sx-gv{{font-weight:700;font-size:13px}}
  .sx-g svg{{width:100%!important;height:auto!important;max-width:160px}} .sx-gz{{font-weight:700;font-size:10.5px}}
  .sx-gz small{{font-weight:400;color:var(--muted)}}
  .sx-right{{display:flex;flex-direction:column;gap:8px}}
  .sx-sum{{font-size:12.5px;color:var(--muted);line-height:1.5}} .sx-sum b{{color:var(--ink)}}
  .sx-card{{background:#fff;border:1px solid var(--line);border-left:4px solid;border-radius:8px;padding:6px 10px}}
  .sx-h{{display:flex;flex-wrap:wrap;gap:4px 6px;align-items:center}}
  .sx-to{{font-size:10.5px;border:1px solid;border-radius:9px;padding:0 6px;background:#fff;white-space:nowrap}}
  .sx-v{{margin-left:auto;color:#fff;font-size:10.5px;padding:1px 8px;border-radius:9px}}
  .sx-q{{font-family:ui-monospace,Menlo,monospace;font-size:10.5px;color:#3E4C54;margin-top:4px;line-height:1.4}}
  .sx-q span{{font-family:inherit;color:var(--muted)}}
  .sx-e{{display:inline-block;background:var(--teal-soft);color:var(--teal);border-radius:8px;padding:0 5px;
    font-size:10px;font-weight:700;font-family:inherit}}
  .sx-q{{font-family:inherit!important;font-size:12px!important;color:var(--ink)!important}}
  .sx-s{{font-size:11.5px;color:var(--muted);line-height:1.45;margin-top:3px}} .sx-s b{{color:var(--ink)}}
</style>
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Báo cáo cho bác sĩ nối vào “phần mềm của bác sĩ” — câu nào kiểm được trên dữ liệu gốc?</span></p>
  <div class="vx sx"><svg class="links"></svg>
    <div class="sx-app">
      <div class="sx-bar">Đánh giá trí nhớ làm việc thị giác–không gian (Sternberg) · <b>bản mô phỏng tĩnh</b> dựng từ dataset gốc</div>
      <div class="sx-pat"><b>Trẻ #{child["subject"]}</b><span>{child["age"]:.0f} tuổi · phiên không dùng thuốc</span>
        <span>trial {trial_no}/{len(child["trials"])} · {"bài khó (6 chấm)" if tr["load"] == 2 else "bài dễ (3 chấm)"} · nhiễu: {DIST[tr["dist"]]}</span>
        <span>nền xanh = <b>chỗ 22 trẻ Ctrl nhìn, cùng trial</b> · chấm xám = vị trí chấm suy ra từ mắt Ctrl ·
          <b style="color:#2E6F6B">● mắt trẻ</b>: vòng = 1 lần dừng mắt (to = lâu), số = thứ tự, mũi tên = hướng di chuyển · <b style="color:#D9822B">●</b> = dừng ngoài lưới{
          ' · <b style="color:#C0392B">○</b> = bước dịch mắt dài (> 3·M, đuôi Lévy)' if lv else ""}</span></div>
      <div class="sx-body">
        {svg}
        <div class="sx-gs{" k8" if lv else ""}">{gauges(child, ctrl, lv)}</div>
      </div>
    </div>
    <div class="sx-right">
      <div class="sx-sum">Hệ kết luận <b style="color:var(--warm)">{bf["final_risk_level"].replace("_", " ").upper()}</b>
        (độ tin cậy {vn(bf["overall_confidence"], 2)}, nhãn thật {child["group"]}). Mỗi thẻ = một câu của <b>báo cáo cho bác sĩ</b>
        (nguyên văn), nối vào chỗ kiểm được trên product: <b style="color:{GREEN}">{n[GREEN]} thấy rõ</b> ·
        <b style="color:{AMBER}">{n[AMBER]} một phần</b> · <b style="color:{RED}">{n[RED]} không thấy / báo cáo bỏ sót</b> ·
        <b style="color:{GREY}">{n[GREY]} không kiểm được bằng mắt</b>. Mã <span class="sx-e">E#</span> tra ở bảng bằng chứng.</div>
      {card_html}
    </div>
  </div>
  <div class="foot"><span>Product tĩnh từ dữ liệu gốc (Events, gaze/đồng tử EyeLink 1 kHz) · chuẩn = 22 Ctrl cùng chuỗi trial ·
    vị trí chấm suy ra từ mắt Ctrl · báo cáo bác sĩ (Nemotron): clinical_reports_nemotron.json, outputs/exp_mas_trace_macdys/{TAG} · scripts/slide_case_static.py</span><span>0 / 0</span></div>
</section>
<!-- STATIC:END -->'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=1)
    ap.add_argument("--trial", type=int, default=116, help="số thứ tự trial (1-based) đem trải theo thời gian")
    args = ap.parse_args()
    block = build(args.index, args.trial)
    deck = DECK.read_text()
    if "<!-- STATIC:BEGIN -->" in deck:
        deck = re.sub(r"<!-- STATIC:BEGIN -->.*?<!-- STATIC:END -->", lambda m: block, deck, flags=re.S)
    else:
        deck = deck.replace("<!-- REPLAY:END -->", "<!-- REPLAY:END -->\n\n" + block, 1)
    DECK.write_text(renumber(deck))
    print("ok", DECK, f"{len(block) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
