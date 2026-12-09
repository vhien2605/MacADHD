"""Sinh slide 26 "Bảng ô chấm + đường đi của mắt ↔ mô tả của agent" cho một trẻ.

Chỉ vẽ đúng thứ agent nói về mắt: bảng ô chấm của một trial tải thấp (3 mảng chấm, vị trí chấm suy ra từ mắt 22 Ctrl
cùng trial), đường đi gaze của trẻ (mỗi 4 ms) và của một trẻ Ctrl điển hình cùng trial. Đoạn đường được tô theo
ĐÚNG phân bố agent dùng (bước dịch mắt 1 ms so với bước thường gặp M, xem scripts/build_case_gaze.py):
Product chỉ vẽ đường đi của mắt (một màu); vòng nhỏ đậm = chỗ thẻ bên phải trỏ tới.
Bên phải: từng câu về mắt trong báo cáo cho bác sĩ (nguyên văn + dịch), nối vào chỗ thấy được trên bảng, kèm số cả
phiên so với Ctrl; thêm điều dữ liệu thấy mà báo cáo không nói.

Ghi vào outputs/slide_gaze_cases.html (tách khỏi deck chính cho đỡ loãng), mỗi trẻ một khối STATIC / GAZE2 / GAZE3.

    .venv/bin/python scripts/build_case_gaze.py --index 2 --trial 144
    .venv/bin/python scripts/slide_case_gaze.py --index 2                                     # slide 26, trẻ 3
    .venv/bin/python scripts/slide_case_gaze.py --index 17 --marker GAZE2 --after STATIC     # trẻ 18
    .venv/bin/python scripts/slide_case_gaze.py --index 46 --marker GAZE3 --after GAZE2      # trẻ 30
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.make_slides_audit import renumber  # noqa: E402
from scripts.slide_case_replay import TAG, vn  # noqa: E402

DECK = Path("outputs/slide_gaze_cases.html")   # file riêng, tách khỏi deck chính bao_cao_slide.html
DATA = Path("outputs/case_replay")
GREEN, AMBER, RED, GREY = "#2E9E5B", "#D9822B", "#C0392B", "#8A949A"
# Câu cố định do MÃ Reporter v7 chèn (release_v7.json · reliability_sentences, model_sentences), không phải lời LLM:
# không dựng thẻ, không đếm vào tỉ lệ khớp.
CODE_SENT = re.compile(r"^(The system is (?:not stable|less certain) (?:on|about) this measure|This rests on only \d+ turns?"
                       r"|The pupil-pattern model relied on this part of the turn|The pupil curve in this part of the turn differed)\b", re.I)
HOR, VER, PATH, CTRL = "#C0392B", "#7B4FA0", "#2E6F6B", "#2F6690"

HALF = .3                        # đoạn 20 ms được tô khi ≥ 30% bước 1 ms trong đó là bước dài
PW, PH, GAP, LAB, TOP = 236, 236, 12, 0, 40
HX = 108                         # khung cắt ±108 px quanh tâm lưới (paper: lưới 200 × 200 px, ô 50 px, chấm Ø 30 px)
S = PW / (2 * HX)
WIN = ("Mảng 1 · 0–750 ms", "Mảng 2 · 1300–2050 ms", "Mảng 3 · 2600–3350 ms")


def rank(v, ref):
    ref = np.asarray([r for r in ref if r is not None and np.isfinite(r)])
    return int((ref < v).sum()), len(ref), float(np.median(ref))


BW, VH, GAP2 = 300, 135, 12      # mỗi bảng 300 × 300; khung nhìn ±135 px quanh tâm lưới (thấy cả lúc mắt ra ngoài lưới)
K = BW / (2 * VH)
# chỉ số điểm (mỗi 20 ms) của từng pha trong d["full"]: + 500 → mảng 1 → + → mảng 2 → + → mảng 3 (paper)
SPANS = {"pre1": (0, 25), "a1": (25, 63), "pre2": (63, 91), "a2": (91, 129), "pre3": (129, 157), "a3": (157, 195)}


def stops(pts, disp=12, min_n=3):
    """Các lần mắt dừng theo thứ tự thời gian: [(x, y, pha)] — I-DT trên chuỗi điểm 20 ms (None = mất tín hiệu)."""
    out, i, n = [], 0, len(pts)
    while i < n:
        if not pts[i]:
            i += 1
            continue
        j = i + 1
        while j < n and pts[j]:
            xs, ys = [p[0] for p in pts[i:j + 1]], [p[1] for p in pts[i:j + 1]]
            if (max(xs) - min(xs)) + (max(ys) - min(ys)) > disp:
                break
            j += 1
        if j - i >= min_n:
            seg = pts[i:j]
            out.append((float(np.mean([p[0] for p in seg])), float(np.mean([p[1] for p in seg])), seg[len(seg) // 2][4]))
            i = j
        else:
            i += 1
    return out


def panel(x0, y0, d, w, dots, spread, pid, used):
    """Bảng của mảng w: lưới, chấm của mảng w, đường mắt từ lúc nhìn dấu + ngay trước (đứt) tới hết 750 ms chấm hiện (liền)."""
    P = lambda x, y: (x0 + (max(-VH, min(VH, x)) + VH) * K, y0 + (max(-VH, min(VH, y)) + VH) * K)  # noqa: E731
    o = [f'<rect x="{x0}" y="{y0}" width="{BW}" height="{BW}" rx="8" fill="#EEF1F3"/>']
    gx, gy = P(-100, -100)
    o.append(f'<rect x="{gx:.1f}" y="{gy:.1f}" width="{200 * K:.1f}" height="{200 * K:.1f}" fill="#fff" stroke="#9AA4AA" stroke-width="1.2"/>')
    for k in range(1, 4):
        o.append(f'<line x1="{gx + 50 * k * K:.1f}" x2="{gx + 50 * k * K:.1f}" y1="{gy:.1f}" y2="{gy + 200 * K:.1f}" stroke="#DCE1E4"/>'
                 f'<line y1="{gy + 50 * k * K:.1f}" y2="{gy + 50 * k * K:.1f}" x1="{gx:.1f}" x2="{gx + 200 * K:.1f}" stroke="#DCE1E4"/>')
    cx, cy = P(0, 0)
    o.append(f'<path d="M{cx - 7:.1f} {cy:.1f}h14M{cx:.1f} {cy - 7:.1f}v14" stroke="#1F2A30" stroke-width="1.6"/>')
    for c in dots:
        dx, dy = P(-75 + 50 * (c % 4), -75 + 50 * (c // 4))
        o.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="{15 * K:.1f}" fill="#8A949A" fill-opacity=".5"/>')
    a0, a1 = SPANS[f"pre{w + 1}"][0], SPANS[f"a{w + 1}"][1]
    pts = d["full"][a0:a1]
    arr = [p for p in pts if p and p[4] == f"a{w + 1}"]
    for p0, p1 in zip(pts, pts[1:]):
        if p0 and p1:
            (x1, y1), (x2, y2) = P(p0[0], p0[1]), P(p1[0], p1[1])
            o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{PATH}" '
                     + ('stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>' if p1[4].startswith("a")
                        else 'stroke-width="2.5" stroke-dasharray="4 4" stroke-opacity=".75"/>'))
    segs = [(p0, p1) for p0, p1 in zip(pts, pts[1:]) if p0 and p1 and p1[4].startswith("a")]
    # số thứ tự các lần mắt DỪNG (I-DT trên điểm 20 ms: lệch ≤ 12 px trong ≥ 60 ms) -> đọc được chiều đi 1 → 2 → 3
    ok = [p for p in pts if p]
    placed = []
    for k, (cx_, cy_, ph) in enumerate(stops(pts), start=1):
        x, y = P(cx_, cy_)
        while any(abs(x - a) < 15 and abs(y - b) < 15 for a, b in placed):   # tránh số đè lên nhau
            x += 15
        placed.append((x, y))
        arr_ = ph.startswith("a")
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8.5" fill="{PATH if arr_ else "#fff"}" stroke="{PATH}" stroke-width="1.6"/>'
                 f'<text x="{x:.1f}" y="{y + 3.6:.1f}" text-anchor="middle" font-size="10" font-weight="700" '
                 f'fill="{"#fff" if arr_ else PATH}">{k}</text>')

    def target(tid, x, y, col):      # đích của đường nối, chỉ vẽ khi có thẻ trỏ tới
        if tid in used:
            o.append(f'<circle id="{tid}" cx="{x:.1f}" cy="{y:.1f}" r="7" fill="none" stroke="#1F2A30" stroke-width="2"/>')
    for key, i, col in (("h", 2, HOR), ("v", 3, VER), ("l", None, "#1F2A30")):
        cand = [(p0, p1) for p0, p1 in segs if (p1[2] >= HALF or p1[3] >= HALF) and (i is None or p1[i] >= HALF)]
        if cand:
            p0, p1 = max(cand, key=lambda ab: np.hypot(ab[1][0] - ab[0][0], ab[1][1] - ab[0][1]))
            (x1, y1), (x2, y2) = P(p0[0], p0[1]), P(p1[0], p1[1])
            target(f"{pid}{w}_{key}", (x1 + x2) / 2, (y1 + y2) / 2, col)
    if arr:
        mx, my = float(np.median([p[0] for p in arr])), float(np.median([p[1] for p in arr]))
        drift = max(arr, key=lambda p: np.hypot(p[0] - mx, p[1] - my))      # chỗ mắt trôi xa nhất khỏi chỗ đứng
        target(f"{pid}{w}_spe", *P(drift[0], drift[1]), AMBER)
        far = max(arr, key=lambda p: max(abs(p[0]), abs(p[1])))
        if max(abs(far[0]), abs(far[1])) > 100:
            target(f"{pid}{w}_off", *P(far[0], far[1]), AMBER)
        else:   # nhận định "ít ra ngoài lưới": điểm mắt xa tâm nhất của mảng vẫn nằm trong lưới
            target(f"{pid}{w}_in", *P(far[0], far[1]), AMBER)
        # nhận định "gần giữa lưới": vị trí mắt trung bình lúc chấm hiện
        target(f"{pid}{w}_ctr", *P(float(np.mean([p[0] for p in arr])), float(np.mean([p[1] for p in arr]))), AMBER)
    return "".join(o)


def board(G, R, used=frozenset(), pre="gz"):
    ch, cp = G["child"], G["ctrl_pick"]
    med_sp = float(np.median([c["spread"] for c in G["ctrl_stats"]]))
    W = 3 * BW + 2 * GAP2
    o = []
    for w in range(3):
        o.append(f'<text x="{w * (BW + GAP2) + BW / 2}" y="14" text-anchor="middle" font-size="14" font-weight="700" '
                 f'fill="#1F2A30">Mảng {w + 1} <tspan font-weight="400" fill="#5B6A72">· 1 chấm, hiện 750 ms</tspan></text>')
    who = "ADHD, không dùng thuốc" if "ADHD" in ch["group"] else "trẻ đối chứng"
    rows = [(ch, f"{pre}_c", f"Trẻ #{ch['subject']}", who, PATH, used),
            (cp, f"{pre}_k", f"Ctrl #{cp['subject']}", "trẻ đối chứng khác, cùng trial", CTRL, frozenset())]
    y = 24
    for d, pid, name, sub, colr, u in rows:
        o.append(f'<text x="0" y="{y + 16}" font-size="14" font-weight="700" fill="{colr}">{name}'
                 f'<tspan font-size="12" font-weight="400" fill="#5B6A72"> · {sub}</tspan></text>')
        for w in range(3):
            o.append(panel(w * (BW + GAP2), y + 24, d, w, R["dots"][w], d["stats"]["spread"], pid, u))
        y += 24 + BW + 26
    return f'<svg viewBox="0 0 {W} {y}" style="display:block;width:100%;height:auto">{"".join(o)}</svg>', med_sp


GLOSS = {  # đặc trưng -> (câu agent nói, dịch nghĩa không gian, số đo, chỗ nối, nhãn chỗ nối)
    "gaze_levy_alpha_pdf_x": ("horiz", "chỗ dịch ngang dài", "Mắt hay dịch ngang (sang trái / phải) những bước dài, đột ngột"),
    "gaze_levy_alpha_pdf_y": ("vert", "chỗ dịch dọc dài", "Mắt hay dịch dọc (lên / xuống) những bước dài"),
    "gaze_levy_alpha_pdf": ("long", "chỗ dịch dài", "Mắt hay dịch những bước dài, mọi hướng"),
    "gaze_levy_gamma_msd": ("spread", "chỗ mắt trôi", "Mắt không đứng yên trên chấm: trôi khỏi chỗ đang nhìn nhanh hơn"),
    "gaze_levy_alpha_dfa": ("spread", "chỗ mắt trôi", "Đường đi của mắt tản rộng theo thời gian"),
    # chỉ số vị trí mắt — chỉ có ở mục "quan sát bổ sung" (MASADHD_FULL_COVERAGE), không phải đầu vào mô hình
    "gaze_off_grid_rate": ("off", "chỗ ra ngoài lưới", "Mắt rời khỏi bảng ô chấm nhiều hơn"),
    "gaze_dist_center_mean": ("off", "chỗ xa giữa lưới", "Mắt nằm xa giữa bảng ô chấm"),
    "gaze_fix_stability_probe": ("probe", "pha chấm thử", "Độ vững của mắt lúc chấm thử hiện"),
    "gaze_off_grid_probe": ("probe", "pha chấm thử", "Mắt ra ngoài lưới lúc chấm thử hiện"),
}
MEASURE = {
    "horiz": ("bước dịch ngang dài", "pct"),
    "vert": ("bước dịch dọc dài", "pct"),
    "long": ("bước dịch dài", "pct"),
    "spread": ("mắt rời chỗ cũ sau 100 ms", "px"),
    "off": ("thời gian mắt ngoài lưới", "pct"),
}


def fmt(v, kind):
    return f"{round(100 * v)}%" if kind == "pct" else f"{vn(v, 0) if v >= 10 else vn(v, 1)} px"


def best_panel(G, key):
    t = G["child"]["trial"]
    if key == "off":
        return int(np.argmax([w["off"] or 0 for w in t]))
    if key in ("horiz", "vert"):
        return int(np.argmax([w[key] or 0 for w in t]))
    if key == "long":
        return int(np.argmax([(w["horiz"] or 0) + (w["vert"] or 0) for w in t]))
    return int(np.argmax([w["valid"] for w in t]))


LOC_V2 = os.getenv("MASADHD_GAZE_LOC_V2") == "1"   # sửa nối thẻ↔mảng (nguyên nhân của "Không có trên trial này"); mặc định tắt


def panels_with_marker(G, key):
    """Mảng THỰC SỰ có dấu khoanh cho `key` (cùng điều kiện với panel(): đoạn 20 ms lúc chấm hiện có ≥ HALF bước dài)."""
    out = []
    for w in range(3):
        pts = G["child"]["full"][SPANS[f"pre{w + 1}"][0]:SPANS[f"a{w + 1}"][1]]
        segs = [p1 for p0, p1 in zip(pts, pts[1:]) if p0 and p1 and p1[4].startswith("a")]
        i = {"horiz": 2, "vert": 3}.get(key)
        if any((p[2] >= HALF or p[3] >= HALF) and (i is None or p[i] >= HALF) for p in segs):
            out.append(w)
    return out


def best_panel_marked(G, key):
    """Như best_panel, nhưng chỉ chọn trong các mảng có dấu thật; không có mảng nào → giữ best_panel (sẽ ra xám)."""
    w = best_panel(G, key)
    if not LOC_V2 or key not in ("horiz", "vert", "long"):
        return w
    ok = panels_with_marker(G, key)
    if not ok or w in ok:
        return w
    t = G["child"]["trial"]
    score = {"horiz": lambda x: x["horiz"] or 0, "vert": lambda x: x["vert"] or 0,
             "long": lambda x: (x["horiz"] or 0) + (x["vert"] or 0)}[key]
    return max(ok, key=lambda j: score(t[j]))


# "Dịch": dịch ĐÚNG kết quả của mục bằng chứng theo chiều trẻ lệch (thấp hơn / cao hơn Ctrl), không dùng câu cố định
VI_DIR = {
    "gaze_levy_alpha_pdf": ("mắt kém vững trên chấm: nhiều bước dịch lớn hơn", "mắt vững trên chấm hơn"),
    "gaze_levy_alpha_pdf_x": ("mắt kém vững theo chiều ngang: nhiều bước dịch ngang lớn", "mắt vững theo chiều ngang hơn"),
    "gaze_levy_alpha_pdf_y": ("mắt kém vững theo chiều dọc: nhiều bước dịch lên / xuống lớn", "mắt vững theo chiều dọc hơn"),
    "gaze_levy_gamma_msd": ("mắt trôi khỏi chỗ đang nhìn chậm hơn", "mắt trôi khỏi chỗ đang nhìn nhanh hơn"),
    "gaze_levy_alpha_dfa": ("đường đi của mắt kém đều hơn", "đường đi của mắt đều hơn"),
    "gaze_off_grid_rate": ("ít thời gian mắt ở ngoài lưới hơn", "nhiều thời gian mắt ở ngoài lưới hơn"),
    "gaze_off_grid_probe": ("lúc chấm thử hiện, mắt ít ra ngoài lưới hơn", "lúc chấm thử hiện, mắt ra ngoài lưới nhiều hơn"),
    "gaze_off_grid_distractor": ("lúc có tranh gây nhiễu, mắt ít ra ngoài lưới hơn", "lúc có tranh gây nhiễu, mắt ra ngoài lưới nhiều hơn"),
    "gaze_dist_center_mean": ("mắt ở gần giữa lưới hơn", "mắt ở xa giữa lưới hơn"),
    "gaze_fix_stability_probe": ("mắt vững hơn khi nhìn chấm thử", "mắt rung nhiều hơn khi nhìn chấm thử"),
}


def vi_of(e):
    m = re.match(r"(higher|lower) than (\d+) of (\d+)", e.get("comparison", ""))
    lo, hi = VI_DIR.get(e["feature"], ("thấp hơn trẻ đối chứng", "cao hơn trẻ đối chứng"))
    if not m:
        return lo if (e.get("z") or 0) < 0 else hi
    return f"{hi if m.group(1) == 'higher' else lo} — {'cao' if m.group(1) == 'higher' else 'thấp'} hơn {m.group(2)}/{m.group(3)} trẻ đối chứng"


# chiều của số đo trên bảng so với z của đặc trưng agent: α thấp = NHIỀU bước dài
SIGN = {"gaze_levy_alpha_pdf": -1, "gaze_levy_alpha_pdf_x": -1, "gaze_levy_alpha_pdf_y": -1, "gaze_levy_alpha_dfa": -1}


def cards(G, crep, index, pre="gz"):
    ch, cs, cp = G["child"]["stats"], G["ctrl_stats"], G["ctrl_pick"]
    ev = {e["id"]: e for e in crep["evidence"]}
    eye = lambda o: "eye" in o["domain"].lower()  # noqa: E731
    sents = [(t, False) for o in crep["observations"] if eye(o) for t in [o["text"]]]
    sents += [(o["text"], True) for o in crep.get("other_observations", []) if eye(o)]
    # câu ở mục "conflicting" (thường gặp khi kết luận là nguy cơ thấp): lấy câu dẫn bằng chứng ánh nhìn
    sents += [(t, False) for t in crep.get("against", []) if any(
        "eye" in ev[i]["domain"].lower() for i in re.findall(r"\[(E\d+)\]", t) if i in ev)]
    cl = json.loads((DATA / f"session_{index:02d}.json").read_text())["clinical"]
    off_ref = [1 - c["on_grid"] for c in json.loads((DATA / "ctrl_ref.json").read_text())["clinical"]]
    out, said = [], set()

    def compare(key, want=1):
        """Số đo cả phiên trên bảng so với Ctrl; khớp nếu cùng điều agent nói: want=+1 cao hơn hẳn, −1 thấp hơn hẳn,
        0 = trong khoảng Ctrl."""
        if key == "off":
            v, ref, kind, name = 1 - cl["on_grid"], off_ref, "pct", "mắt ngoài lưới (lúc có kích thích)"
        else:
            v, ref, kind, name = ch[key], [c[key] for c in cs], MEASURE[key][1], MEASURE[key][0]
        below, n, med = rank(v, ref)
        frac = below / n
        rel = (f"{'nhiều' if key != 'spread' else 'xa'} hơn {below}/{n} Ctrl" if frac >= .5
               else f"{'ít' if key != 'spread' else 'gần'} hơn {n - below}/{n} Ctrl")
        ok = frac >= .75 if want > 0 else frac <= .25 if want < 0 else .1 < frac < .9   # cùng chiều agent nói
        return f"<b>Cả phiên</b>: {name} — trẻ <b>{fmt(v, kind)}</b>, Ctrl {fmt(med, kind)} → <b>{rel}</b>.", ok

    def trial_txt(key, w, want=1):
        if want <= 0:   # agent nói trẻ ở phía bình thường / ít hơn Ctrl
            return {"spread": f"Trên bảng: lúc chấm hiện, mắt trẻ đứng gọn quanh một chỗ, giống Ctrl #{cp['subject']}.",
                    "horiz": "Trên bảng: ít đoạn dịch ngang lớn, giống Ctrl.",
                    "vert": "Trên bảng: ít đoạn dịch lên / xuống lớn, giống Ctrl.",
                    "long": "Trên bảng: đường đi gọn, ít bước dịch lớn, giống Ctrl.",
                    "off": "Trên bảng: mắt nằm trong lưới ở cả 3 mảng."}[key]
        return {"spread": f"Trên bảng: lúc chấm hiện, mắt trẻ không đứng yên mà trôi thành vệt; mắt Ctrl #{cp['subject']} đứng gọn một chỗ.",
                "horiz": f"Trên bảng: chỗ khoanh lúc chấm {w + 1} hiện — mắt dịch ngang.",
                "vert": f"Trên bảng: chỗ khoanh lúc chấm {w + 1} hiện — mắt kéo thành vệt lên / xuống.",
                "long": f"Trên bảng: chỗ khoanh lúc chấm {w + 1} hiện.",
                "off": f"Trên bảng: chỗ khoanh lúc chấm {w + 1} hiện — mắt ở ngoài lưới, xa chấm."}[key]

    TO = {"spread": "spe", "horiz": "h", "vert": "v", "long": "l", "off": "off"}
    for sent, other in [(x, o) for t, o in sents for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", t)]:
        ids = list(dict.fromkeys(i for i in re.findall(r"\[(E\d+)\]", sent) if i in ev and ev[i]["feature"] in GLOSS))
        if not ids or CODE_SENT.match(sent.strip()):
            continue
        q = "“" + re.sub(r"\s*\[(E\d+)\]", r"”&nbsp;<span class='gz-e'>\1</span>", html.escape(sent.strip()).rstrip("."), count=1)
        q = re.sub(r"\s*\[(E\d+)\]", r"<span class='gz-e'>\1</span>", q)
        rows = []   # MỖI mã trong câu một dòng đối chiếu + một đường nối (báo cáo gọn gộp nhiều mã vào một câu)
        for i in ids:
            e = ev[i]
            f = e["feature"]
            key = GLOSS[f][0]
            if key == "probe":   # đo lúc chấm thử hiện — bảng chỉ vẽ 3 mảng chấm
                rows.append(dict(id=i, c=GREY, v="Không có trên bảng", vi=vi_of(e), to="", lab=GLOSS[f][1],
                                 see="Đo lúc chấm thử (probe) hiện; bảng chỉ vẽ 3 mảng chấm — kiểm bằng số liệu."))
                continue
            said.add(key)
            w = best_panel_marked(G, key)
            z = e.get("z") or 0
            want = int(np.sign(z)) * SIGN.get(f, 1)          # chiều agent nói (α thấp = nhiều bước dài)
            cmp_, ok = compare(key, want if abs(z) >= 1 else 0)
            if abs(z) < 1 and not ok:   # agent chỉ nói lệch NHẸ: khớp nếu cùng chiều (không đòi 25% ngoài cùng)
                _, ok = compare(key, 0)
                ok = ok or compare(key, want)[1]
            if LOC_V2 and f == "gaze_off_grid_rate" and want <= 0 and ok and not any((p["off"] or 0) > 0 for p in G["child"]["trial"]):
                # nhận định "ÍT ra ngoài lưới hơn": kiểm trên trial bằng chính điều nó khẳng định — không có mẫu nào ra ngoài lưới ở cả 3 mảng
                w0 = best_panel(G, "spread")   # mảng nhiều mẫu hợp lệ nhất (quy tắc cố định, không chọn mảng đẹp)
                rows.append(dict(id=i, c=GREEN, v="Khớp với bảng", vi=vi_of(e), to=f"{pre}_c{w0}_in", lab="chỗ xa tâm nhất, vẫn trong lưới",
                                 see=f"Trên bảng: chỗ khoanh lúc chấm {w0 + 1} hiện — điểm mắt xa tâm nhất vẫn nằm trong lưới; "
                                     "cả 3 mảng không có mẫu nào ra ngoài lưới. " + cmp_))
                continue
            if LOC_V2 and f == "gaze_dist_center_mean" and want <= 0 and ok:
                # nhận định "GẦN giữa lưới hơn": kiểm trên đúng đại lượng của nó — khoảng cách TB tới tâm lúc chấm hiện,
                # cùng trial (cùng vị trí chấm) với Ctrl đã chọn theo quy tắc điển hình; xanh chỉ khi trẻ < Ctrl
                dist = lambda d: float(np.mean([np.hypot(q[0], q[1]) for a, b in ((25, 63), (91, 129), (157, 195))  # noqa: E731
                                                for q in d["full"][a:b] if q and q[4].startswith("a")]))
                dc, dk = dist(G["child"]), dist(G["ctrl_pick"])
                if dc < dk:
                    w0 = best_panel(G, "spread")
                    rows.append(dict(id=i, c=GREEN, v="Khớp với bảng", vi=vi_of(e), to=f"{pre}_c{w0}_ctr", lab="vị trí mắt TB",
                                     see=f"Trên bảng: chỗ khoanh lúc chấm {w0 + 1} hiện = vị trí mắt trung bình. "
                                         f"Lúc chấm hiện, mắt trẻ cách tâm lưới TB <b>{round(dc)} px</b>, "
                                         f"Ctrl #{cp['subject']} (cùng trial, cùng vị trí chấm) <b>{round(dk)} px</b> → gần hơn. " + cmp_))
                    continue
            rows.append(dict(id=i, c=GREEN if ok else RED, v="Khớp với bảng" if ok else "Không thấy", vi=vi_of(e),
                             # mô tả "Trên bảng" theo DỮ LIỆU (trẻ có lệch hẳn về phía nhiều hơn Ctrl không), không theo lời agent
                             see=trial_txt(key, w, 1 if compare(key, 1)[1] else 0) + " " + cmp_, to=f"{pre}_c{w}_{TO[key]}",
                             lab=GLOSS[f][1]))
        worst = RED if any(r["c"] == RED for r in rows) else GREEN if any(r["c"] == GREEN for r in rows) else GREY
        out.append(dict(c=worst, q=q, other=other, rows=rows))
    # điều dữ liệu thấy rõ trên bảng mà báo cáo không nói
    for key, vi in (("vert", "Mắt dịch dọc (lên / xuống) những bước dài — còn nhiều hơn cả bước ngang"),):
        cmp_, ok = compare(key)
        if ok and key not in said:
            w = best_panel(G, key)
            out.append(dict(c=AMBER, q=f'<span class="miss">Không có trong báo cáo: {vi[0].lower() + vi[1:]}</span>',
                            rows=[dict(id="", c=AMBER, v="Báo cáo chưa nói", vi="",
                                       see=trial_txt(key, w) + " " + cmp_, to=f"{pre}_c{w}_v", lab="chỗ dịch dọc dài")]))
    return out


def offgrid_card(index, G, pre="gz"):
    cl = json.loads((DATA / f"session_{index:02d}.json").read_text())["clinical"]
    ref = [c["on_grid"] for c in json.loads((DATA / "ctrl_ref.json").read_text())["clinical"]]
    below, n, med = rank(cl["on_grid"], ref)
    if (n - below) / n < .9:
        return None
    w = best_panel(G, "off")
    return dict(c=RED, q='<span class="miss">Không có trong báo cáo: mắt rời khỏi bảng ô chấm khi chấm đang hiện</span>',
                rows=[dict(id="", c=RED, v="Báo cáo bỏ sót", vi="",
                           see=f"Trên bảng: chỗ khoanh lúc chấm {w + 1} hiện — mắt ra ngoài lưới. "
                               f"<b>Cả phiên</b>: mắt trong lưới {round(100 * cl['on_grid'])}%, Ctrl {round(100 * med)}% → "
                               f"<b>ít hơn {n - below}/{n} Ctrl</b>.", to=f"{pre}_c{w}_off", lab="ngoài lưới")])


def build(index, marker="STATIC"):
    pre = f"gz{index}"
    G = json.loads((DATA / f"gaze_{index:02d}.json").read_text())
    ctrl = json.loads((DATA / "ctrl_ref.json").read_text())
    child = json.loads((DATA / f"session_{index:02d}.json").read_text())
    k = G["trial"] - 1
    R = ctrl["trial"][k]
    run = Path(os.getenv("MASADHD_VIS_TRACE_ROOT", "outputs/exp_mas_trace_macdys")) / os.getenv("MASADHD_VIS_TAG", TAG)
    report_name = os.getenv("MASADHD_VIS_REPORT_NAME")
    # báo cáo có mục "quan sát bổ sung" (MASADHD_FULL_COVERAGE, scripts/run_clinical_reports.py --name nemotron_cov) nếu có
    rep_file = next(f for f in ((run / report_name,) if report_name else
                     (run / "clinical_reports_nemotron_num.json", run / "clinical_reports_nemotron.json"))
                     if f.exists() and f"{G['child']['subject']:02d}" in json.loads(f.read_text()))
    crep = json.loads(rep_file.read_text())[f"{G['child']['subject']:02d}"]
    C = cards(G, crep, index, pre)
    og = offgrid_card(index, G, pre)
    if og and not any(r["to"].endswith("_off") for c in C for r in c["rows"]):
        C.append(og)
    svg, med_sp = board(G, R, frozenset(r["to"] for c in C for r in c["rows"]), pre)
    # A session-wide feature can be valid even when the chosen illustrative trial
    # has no matching long step/off-grid sample. Do not draw a link to thin air.
    visible = set(re.findall(r'\bid="([^"]+)"', svg))
    for card in C:
        for row in card["rows"]:
            if row["to"] and row["to"] not in visible:
                row.update(to="", c=GREY, v="Không có trên trial này",
                           see="Số đo cả phiên có trong báo cáo, nhưng trial minh hoạ không có vị trí tương ứng để khoanh.")
        if any(row["c"] == GREY for row in card["rows"]):
            card["c"] = GREY
    case = json.loads((run / "cases.json").read_text())[f"{G['child']['subject']:02d}"]
    bf = case["board_final"]
    tr = child["trials"][k]
    def row_html(r):
        chip = (f'<span class="gz-to" data-to="{r["to"]}" data-c="{r["c"]}" style="border-color:{r["c"]};color:{r["c"]}">◂ {r["lab"]}</span>'
                if r["to"] else f'<span class="gz-to" style="border-color:{GREY};color:{GREY}">{r["lab"]}</span>')
        code = f'<span class="gz-e">{r["id"]}</span>' if r["id"] else ""
        vi = f'<div class="gz-vi">{r["vi"]}</div>' if r["vi"] else ""
        return (f'<div class="gz-row"><div class="gz-h">{code}{chip}<b class="gz-v" style="background:{r["c"]}">{r["v"]}</b></div>'
                f'{vi}<div class="gz-s">{r["see"]}</div></div>')
    html_cards = "".join(
        f'<div class="gz-card" style="border-left-color:{c["c"]}">'
        + (f'<div class="gz-h"><span class="gz-oth">bổ sung · không dùng để kết luận</span></div>' if c.get("other") else "")
        + f'<div class="gz-q{" miss" if "miss" in c["q"] else ""}">{c["q"]}</div>'
        + "".join(row_html(r) for r in c["rows"]) + "</div>" for c in C)
    rows_all = [r for c in C for r in c["rows"]]
    n_ok = sum(r["c"] == GREEN for r in rows_all)
    n_chk = sum(r["c"] in (GREEN, RED) and r["v"] != "Báo cáo bỏ sót" for r in rows_all)
    return f'''<!-- {marker}:BEGIN -->
<section class="slide">
<style>
  .gz{{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);gap:34px;align-items:start}}
  .gz-app{{background:#fff;border:1px solid #C9D3DA;border-radius:10px;overflow:hidden;box-shadow:0 4px 18px rgba(31,42,48,.08)}}
  .gz-bar{{background:#1F2A30;color:#C9D3DA;font-size:12px;padding:6px 12px}} .gz-bar b{{color:#F6E7DD}}
  .gz-body{{padding:8px 12px 6px}}
  .gz-leg{{display:flex;flex-wrap:wrap;gap:2px 14px;font-size:11.5px;color:#3E4C54;margin-top:4px;line-height:1.45}}
  .gz-leg i{{display:inline-block;width:18px;height:4px;border-radius:2px;vertical-align:middle;margin-right:5px}}
  .gz-right{{display:flex;flex-direction:column;gap:5px;max-height:680px;overflow-y:auto;padding-right:4px}}
  .gz-sum{{font-size:12.5px;color:var(--muted);line-height:1.5}} .gz-sum b{{color:var(--ink)}}
  .gz-card{{background:#fff;border:1px solid var(--line);border-left:4px solid;border-radius:8px;padding:4px 9px;flex:none}}
  .gz-h{{display:flex;gap:6px;align-items:center}}
  .gz-to{{font-size:10.5px;border:1px solid;border-radius:9px;padding:0 6px;background:#fff;white-space:nowrap}}
  .gz-row{{border-top:1px dashed #E1DCD1;margin-top:3px;padding-top:3px}} .gz-row .gz-h .gz-e{{margin-right:2px}}
  .gz-oth{{font-size:10px;color:#5B6A72;background:#EEF1F3;border-radius:9px;padding:0 6px;white-space:nowrap}}
  .gz-v{{margin-left:auto;color:#fff;font-size:10.5px;padding:1px 8px;border-radius:9px}}
  .gz-q{{font-size:11.5px;font-weight:600;color:var(--ink);margin-top:2px;line-height:1.35}}
  .gz-q.miss{{font-weight:700;font-style:normal}}
  .gz-vi{{font-size:10.5px;color:var(--muted);margin-top:1px;line-height:1.35}} .gz-vi:before{{content:"Dịch ý chính: "}}
  .gz-vi.miss:before{{content:""}}
  .gz-e{{display:inline-block;background:var(--teal-soft);color:var(--teal);border-radius:8px;padding:0 5px;font-size:10px;font-weight:700;font-style:normal}}
  .gz-s{{font-size:10.5px;color:#3E4C54;line-height:1.4;margin-top:2px}} .gz-s b{{color:var(--ink)}}
</style>
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Agent mô tả mắt trẻ di chuyển thế nào — đối chiếu trên bảng ô chấm và đường đi thật của mắt</span></p>
  <div class="vx gz"><svg class="links"></svg>
    <div class="gz-app">
      <div class="gz-bar">Sternberg · trial {G["trial"]}/159 · bài dễ: 3 mảng × 1 chấm, mỗi mảng 750 ms (theo paper) · gaze EyeLink 1 kHz, mỗi điểm vẽ = trung bình 20 ms</div>
      <div class="gz-body">
        {svg}
        <div class="gz-leg">
          <span><b>+</b> dấu nhìn giữa màn hình · <span style="color:#8A949A">●</span> chấm của mảng</span>
          <span><i style="background:{PATH};height:2px;opacity:.6"></i>mắt lúc nhìn dấu + (500 ms trước)</span>
          <span><i style="background:{PATH}"></i>mắt lúc chấm hiện (750 ms)</span>
          <span><b>①②③</b> thứ tự các lần mắt dừng (≥ 60 ms) — đọc theo số để thấy chiều đi; số nền trắng = lúc nhìn dấu +,
            nền xanh = lúc chấm hiện · ◯ đậm = chỗ thẻ bên phải trỏ tới</span>
        </div>
        <div class="gz-leg" style="color:var(--muted);font-size:10.5px;margin-top:0">Vị trí chấm suy ra từ chỗ 22 Ctrl cùng nhìn ·
          Ctrl #{G["ctrl_pick"]["subject"]} = Ctrl có số đo gần trung vị nhất</div>
      </div>
    </div>
    <div class="gz-right">
      <div class="gz-sum">Hệ kết luận <b style="color:var(--warm)">{bf["final_risk_level"].replace("_", " ").upper()}</b>
        (nhãn thật {G["child"]["group"]}{", đúng" if (bf["final_risk_level"] == "high_risk") == ("ADHD" in G["child"]["group"]) else ", <b style='color:#C0392B'>sai</b>"}). Mỗi thẻ = một câu về <b>mắt</b> trong báo cáo (<b>nguyên văn</b>), đối chiếu trên bảng:
        <b style="color:{GREEN}">{n_ok}/{n_chk} bằng chứng kiểm được trên bảng là khớp</b>{"" if all(r["c"] == GREEN for r in rows_all) else ", cùng điều bảng cho thấy mà báo cáo không nói"}.</div>
      {html_cards}
    </div>
    <script>document.currentScript.previousElementSibling.addEventListener("scroll",
      function(){{window.dispatchEvent(new Event("resize"))}})</script>
  </div>
  <div class="foot"><span>Dữ liệu gốc Rojas-Líbano et al. 2019 · scripts/build_case_gaze.py, slide_case_gaze.py · báo cáo: {run.name}/{rep_file.name}</span><span>0 / 0</span></div>
</section>
<!-- {marker}:END -->'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=2)
    ap.add_argument("--marker", default="STATIC", help="khối trong deck: STATIC = slide 26; GAZE<n> = slide thêm")
    ap.add_argument("--after", default="STATIC", help="khối mới chèn ngay sau khối này")
    args = ap.parse_args()
    block = build(args.index, args.marker)
    deck = DECK.read_text()
    if f"<!-- {args.marker}:BEGIN -->" in deck:
        deck = re.sub(rf"<!-- {args.marker}:BEGIN -->.*?<!-- {args.marker}:END -->", lambda m: block, deck, flags=re.S)
    elif f"<!-- {args.after}:END -->" in deck:
        deck = deck.replace(f"<!-- {args.after}:END -->", f"<!-- {args.after}:END -->\n\n" + block, 1)
    else:   # thêm vào cuối dải slide
        deck = deck.replace("</div><!-- /track -->", block + "\n\n</div><!-- /track -->", 1)
    DECK.write_text(renumber(deck))
    print("ok", DECK, f"{len(block) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
