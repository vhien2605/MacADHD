"""Slide "đồng tử ↔ lời giải thích của agent" cho từng trẻ minh hoạ, đặt ngay sau slide ánh nhìn của trẻ đó trong
outputs/slide_gaze_cases.html (khối PUP1 / PUP2 / PUP3).

Bên trái chỉ vẽ đúng thứ agent nói về đồng tử (một màu cho trẻ, xám cho Ctrl):
  A  đồng tử trong một lượt (trung bình các lượt, đã trừ mức nghỉ 500 ms trước mảng 1) — trẻ và dải Ctrl
  B  cùng đường đó tách theo tải 3 chấm / 6 chấm  -> pupil_load_effect   (chỉ vẽ nếu agent nói)
  C  tách theo tranh cảm xúc / ô trống           -> pupil_distractor_effect
  D  đỉnh giãn lúc chấm thử của TỪNG lượt theo thứ tự (trẻ | một Ctrl điển hình) -> pupil_peak_probe_cv / _skew
  E  số đo còn lại, mỗi hàng một thước: chấm xám = từng Ctrl, hình thoi = trẻ
Bên phải: từng câu về đồng tử trong báo cáo cho bác sĩ (nguyên văn tiếng Anh + dịch ý), mỗi mã E# một dòng đối chiếu và
một đường nối vào chỗ thấy được trên đồ thị; "Khớp" khi số đo của trẻ so với Ctrl (trừ chính trẻ) lệch đúng chiều agent nói.

    .venv/bin/python scripts/build_case_pupil.py
    .venv/bin/python scripts/slide_case_pupil.py
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.make_slides_audit import renumber  # noqa: E402
from scripts.slide_case_gaze import AMBER, CODE_SENT, GREEN, GREY, RED  # noqa: E402
from scripts.slide_case_replay import TAG, vn  # noqa: E402

DECK = Path("outputs/slide_gaze_cases.html")
DATA = Path(os.getenv("CASE_PUPIL_OUT", "outputs/case_replay/pupil_traces.json"))
CHILDREN = [(2, "PUP1", "STATIC"), (17, "PUP2", "GAZE2"), (46, "PUP3", "GAZE3")]
KID, CTL, INK = "#B5651D", "#8A949A", "#1F2A30"
W = 820
PROBE = (4950, 6450)
PHASES = [(0, 750, "mảng 1"), (1300, 2050, "mảng 2"), (2600, 3350, "mảng 3"), (3900, 4400, "tranh"), (4950, 6450, "chấm thử")]

# đặc trưng -> (đồ thị, nhãn chỗ nối, tên số đo tiếng Việt, kiểu số)
FEAT = {
    "pupil_tepr_probe": ("A", "pha chấm thử", "mức giãn lúc chấm thử", "u"),
    "pupil_load_effect": ("B", "khoảng 6 − 3 chấm", "giãn thêm khi 6 chấm so với 3 chấm", "u"),
    "pupil_distractor_effect": ("C", "khoảng cảm xúc − trống", "giãn thêm sau tranh cảm xúc so với ô trống", "u"),
    "pupil_peak_probe_cv": ("D", "độ tản từng lượt", "độ dao động đỉnh giãn giữa các lượt (CV)", "r"),
    "pupil_peak_probe_skew": ("D", "lượt vọt cao", "độ lệch về phía lượt vọt cao (skew)", "r"),
    "pupil_tonic_baseline": ("E", "mức nghỉ", "cỡ đồng tử lúc nghỉ trước mỗi lượt", "u"),
    "pupil_tepr_probe_cv": ("E", "dao động mức giãn", "độ dao động mức giãn lúc chấm thử giữa các lượt (CV)", "r"),
    "pupil_slope_probe_cv": ("E", "dao động tốc độ giãn", "độ dao động tốc độ giãn lúc chấm thử giữa các lượt (CV)", "r"),
    "pupil_tepr_probe_skew": ("E", "lượt giãn bất thường", "độ lệch mức giãn lúc chấm thử (skew)", "r"),
    "pupil_slope_probe_skew": ("E", "lượt giãn nhanh bất thường", "độ lệch tốc độ giãn (skew)", "r"),
    "pupil_blink_rate_min": ("E", "chớp mắt", "số lần chớp mắt mỗi phút", "r"),
}
RULER = {   # nhãn ngắn cho từng thước ở đồ thị E
    "pupil_tonic_baseline": "Cỡ đồng tử lúc nghỉ",
    "pupil_tepr_probe_cv": "Dao động mức giãn giữa các lượt",
    "pupil_slope_probe_cv": "Dao động tốc độ giãn giữa các lượt",
    "pupil_tepr_probe_skew": "Lượt giãn bất thường (skew)",
    "pupil_slope_probe_skew": "Lượt giãn nhanh bất thường",
    "pupil_blink_rate_min": "Chớp mắt / phút",
}
VI_DIR = {   # (thấp hơn Ctrl, cao hơn Ctrl)
    "pupil_tepr_probe": ("đồng tử giãn ít hơn khi nhớ lại câu trả lời", "đồng tử giãn nhiều hơn khi nhớ lại câu trả lời"),
    "pupil_load_effect": ("đồng tử gần như không giãn thêm khi bài khó hơn (6 chấm)", "đồng tử giãn thêm nhiều hơn khi bài khó hơn (6 chấm)"),
    "pupil_distractor_effect": ("đồng tử phản ứng yếu hơn với tranh cảm xúc", "đồng tử phản ứng mạnh hơn với tranh cảm xúc"),
    "pupil_peak_probe_cv": ("phản ứng đồng tử lúc trả lời đều hơn giữa các lượt", "phản ứng đồng tử lúc trả lời thất thường giữa các lượt"),
    "pupil_peak_probe_skew": ("ít lượt đồng tử phản ứng khác thường", "có những lượt đồng tử phản ứng khác hẳn (vọt cao)"),
    "pupil_tonic_baseline": ("đồng tử lúc nghỉ nhỏ hơn", "đồng tử lúc nghỉ to hơn (mức tỉnh táo nền cao hơn)"),
    "pupil_tepr_probe_cv": ("mức giãn lúc trả lời đều hơn giữa các lượt", "mức giãn lúc trả lời thất thường giữa các lượt"),
    "pupil_slope_probe_cv": ("tốc độ giãn đều hơn giữa các lượt", "tốc độ giãn thất thường giữa các lượt"),
}


def fmt(v, kind):
    return vn(v, 2) if kind == "r" else f"{v:.0f}".replace("-", "−")


def rank(v, ref):
    ref = np.asarray(ref, float)
    ref = ref[np.isfinite(ref)]
    return int((ref < v).sum()), int(ref.size), float(np.median(ref))


def vi_of(e):
    m = re.match(r"(higher|lower) than (\d+) of (\d+)", e.get("comparison", ""))
    lo, hi = VI_DIR.get(e["feature"], ("thấp hơn trẻ đối chứng", "cao hơn trẻ đối chứng"))
    if not m:
        return lo if (e.get("z") or 0) < 0 else hi
    return f"{hi if m.group(1) == 'higher' else lo} — {'cao' if m.group(1) == 'higher' else 'thấp'} hơn {m.group(2)}/{m.group(3)} trẻ đối chứng"


# ------------------------------------------------------------------------------------------------ đồ thị
def tx(t, x0, w):
    return x0 + (t + 500) / 6950 * w


def axis_trace(x0, y0, w, h, lo, hi, title, o):
    ys = lambda v: y0 + h - (v - lo) / (hi - lo) * h  # noqa: E731
    o.append(f'<text x="{x0}" y="{y0 - 8}" font-size="13" font-weight="700" fill="{INK}">{title}</text>')
    for a, b, lab in PHASES:
        o.append(f'<rect x="{tx(a, x0, w):.1f}" y="{y0}" width="{tx(b, x0, w) - tx(a, x0, w):.1f}" height="{h}" '
                 f'fill="{"#F3E6DA" if lab == "chấm thử" else "#EEF1F3"}"/>'
                 f'<text x="{(tx(a, x0, w) + tx(b, x0, w)) / 2:.1f}" y="{y0 + h + 13}" font-size="10" fill="#5B6A72" '
                 f'text-anchor="middle">{lab}</text>')
    o.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{ys(0):.1f}" y2="{ys(0):.1f}" stroke="#B9C2C8" stroke-dasharray="3 3"/>'
             f'<text x="{x0 - 4}" y="{ys(0) + 3:.1f}" font-size="9.5" fill="#5B6A72" text-anchor="end">0</text>'
             f'<text x="{x0 - 4}" y="{ys(hi) + 9:.1f}" font-size="9.5" fill="#5B6A72" text-anchor="end">+{hi:.0f}</text>'
             f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#C9D3DA"/>')
    return ys


def line(tr, x0, w, ys, col, dash="", sw=2.6):
    pts = [(tx(-500 + 50 * i + 25, x0, w), ys(v)) for i, v in enumerate(tr) if v is not None]
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return f'<polyline points="{d}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-dasharray="{dash}" stroke-linejoin="round"/>'


def probe_mean(tr):
    a = np.array([np.nan if v is None else v for v in tr], float)
    return float(np.nanmean(a[(PROBE[0] + 500) // 50:(PROBE[1] + 500) // 50]))


def bracket(x, ya, yb, col, lab, pid=None):
    o = (f'<path d="M{x - 5:.1f},{ya:.1f} H{x:.1f} V{yb:.1f} H{x - 5:.1f}" fill="none" stroke="{col}" stroke-width="2.2"/>'
         f'<text x="{x + 4:.1f}" y="{(ya + yb) / 2 + 3.5:.1f}" font-size="10" fill="{col}" font-weight="700">{lab}</text>')
    if pid:
        o += f'<circle id="{pid}" cx="{x:.1f}" cy="{(ya + yb) / 2:.1f}" r="6" fill="none" stroke="{INK}" stroke-width="2"/>'
    return o


def scatter(x0, y0, w, h, vals, lo, hi, col, title, pid=None):
    o = [f'<text x="{x0}" y="{y0 - 6}" font-size="11.5" fill="{INK}">{title}</text>',
         f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#fff" stroke="#C9D3DA"/>']
    v = np.asarray(vals, float)
    q1, q3 = np.nanpercentile(v, [25, 75])
    odd = v > q3 + 1.5 * (q3 - q1)
    ys = lambda u: y0 + h - (min(max(u, lo), hi) - lo) / (hi - lo) * h  # noqa: E731
    o.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{ys(0):.1f}" y2="{ys(0):.1f}" stroke="#B9C2C8" stroke-dasharray="3 3"/>')
    n = len(v)
    for i, u in enumerate(v):
        if np.isfinite(u):
            o.append(f'<circle cx="{x0 + 4 + i / max(n - 1, 1) * (w - 8):.1f}" cy="{ys(u):.1f}" r="2.6" fill="{col}" fill-opacity=".75"/>')
    for i in np.where(odd)[0]:
        o.append(f'<circle cx="{x0 + 4 + i / max(n - 1, 1) * (w - 8):.1f}" cy="{ys(v[i]):.1f}" r="6" fill="none" stroke="{INK}" stroke-width="1.3"/>')
    if pid:
        o.append(f'<rect id="{pid}" x="{x0 + w / 2 - 2}" y="{y0 + h / 2 - 2}" width="4" height="4" fill="none"/>')
        for k, i in enumerate(np.where(odd)[0][:1]):
            o.append(f'<circle id="{pid}s" cx="{x0 + 4 + i / max(n - 1, 1) * (w - 8):.1f}" cy="{ys(v[i]):.1f}" r="6" fill="none"/>')
    return "".join(o), int(odd.sum()), float(np.nanstd(v) / abs(np.nanmean(v)))


def ruler(x0, y, w, lab, child, ref, kind, pid):
    a = np.asarray(ref, float)
    lo, hi = np.nanmin(np.r_[a, child]), np.nanmax(np.r_[a, child])
    pad = (hi - lo) * .06 or 1
    xs = lambda u: x0 + 230 + (u - lo + pad) / (hi - lo + 2 * pad) * (w - 230)  # noqa: E731
    o = [f'<text x="{x0}" y="{y + 4}" font-size="11" fill="{INK}">{lab}</text>',
         f'<line x1="{x0 + 230}" x2="{x0 + w}" y1="{y}" y2="{y}" stroke="#C9D3DA"/>']
    o += [f'<circle cx="{xs(u):.1f}" cy="{y}" r="4" fill="{CTL}" fill-opacity=".7"/>' for u in a if np.isfinite(u)]
    cx = xs(child)
    o.append(f'<path d="M{cx:.1f},{y - 8} L{cx + 7:.1f},{y} L{cx:.1f},{y + 8} L{cx - 7:.1f},{y} Z" fill="{KID}"/>'
             f'<circle id="{pid}" cx="{cx:.1f}" cy="{y}" r="11" fill="none" stroke="{INK}" stroke-width="1.8"/>'
             f'<text x="{cx:.1f}" y="{y - 12}" font-size="9.5" fill="{KID}" text-anchor="middle" font-weight="700">{fmt(child, kind)}</text>')
    return "".join(o)


# ------------------------------------------------------------------------------------------------ dữ liệu
def load(index):
    T = json.loads(DATA.read_text())
    F = pd.read_csv("data/processed/features.csv")
    row = F.iloc[index]
    sid = int(row.subject)
    ctrlF = F[(F.group == "Ctrl") & (F.subject != sid)]
    ch = T["child"][str(index)]
    ctrlT = [c for c in T["ctrl"] if c["subject"] != sid]
    tr = pd.read_csv("data/processed/trials.csv")
    tr = tr[tr.group.isin(["Ctrl", row.group])]
    per = {s: g.sort_values("trial_index") for (s, gr), g in tr.groupby(["subject", "group"]) if gr == "Ctrl" or s == sid}
    return row, ctrlF, ch, ctrlT, per


def build(index, marker):
    row, ctrlF, ch, ctrlT, per = load(index)
    sid = int(row.subject)
    pre = f"pp{index}"
    run = Path(os.getenv("MASADHD_VIS_TRACE_ROOT", "outputs/exp_mas_trace_macdys")) / os.getenv("MASADHD_VIS_TAG", TAG)
    report_name = os.getenv("MASADHD_VIS_REPORT_NAME", "clinical_reports_nemotron_num.json")
    crep = json.loads((run / report_name).read_text())[f"{sid:02d}"]
    case = json.loads((run / "cases.json").read_text())[f"{sid:02d}"]
    ev = {e["id"]: e for e in crep["evidence"]}
    pup = lambda d: "pupil" in d.lower()  # noqa: E731
    sents = [(o["text"], False) for o in crep["observations"] if pup(o["domain"])]
    sents += [(o["text"], True) for o in crep.get("other_observations", []) if pup(o["domain"])]
    sents += [(t, False) for t in crep.get("against", [])]
    # The clinical summary can explicitly cite pupil evidence that was omitted
    # from observations. It is still the agent's own wording, not a missing claim.
    already = {i for t, _ in sents for i in re.findall(r"\[(E\d+)\]", t)}
    for sentence in re.split(r"(?<=\])\.\s+(?=[A-Z])", crep.get("summary", "")):
        ids = {i for i in re.findall(r"\[(E\d+)\]", sentence)
               if i in ev and ev[i]["feature"] in FEAT}
        if ids and ids.isdisjoint(already):
            sents.append((sentence, False))
            already.update(ids)
    cited = [ev[i]["feature"] for t, _ in sents for i in re.findall(r"\[(E\d+)\]", t)
             if i in ev and ev[i]["feature"] in FEAT]
    cited = list(dict.fromkeys(cited))
    missed = [e for e in crep["evidence"] if pup(e["domain"]) and e["feature"] in FEAT and e["feature"] not in cited]
    cited += [e["feature"] for e in missed]

    # ---- vẽ
    o, y = [], 26
    ctl_all = np.array([[np.nan if v is None else v for v in c["all"]] for c in ctrlT], float)
    med, q1, q3 = np.nanmedian(ctl_all, 0), np.nanpercentile(ctl_all, 25, 0), np.nanpercentile(ctl_all, 75, 0)
    kid = np.array([np.nan if v is None else v for v in ch["all"]], float)
    lo = min(np.nanmin(q1), np.nanmin(kid), -100)
    hi = max(np.nanmax(q3), np.nanmax(kid), 300)
    x0, w, h = 40, W - 120, 150
    ys = axis_trace(x0, y, w, h, lo, hi, "A · Đồng tử trong một lượt (trung bình mọi lượt, đã trừ mức nghỉ trước lượt)", o)
    band = [(tx(-500 + 50 * i + 25, x0, w), ys(a), ys(b)) for i, (a, b) in enumerate(zip(q1, q3)) if np.isfinite(a)]
    o.append('<path d="M' + " L".join(f"{x:.1f},{a:.1f}" for x, a, _ in band) + " L" +
             " L".join(f"{x:.1f},{b:.1f}" for x, _, b in band[::-1]) + f' Z" fill="{CTL}" fill-opacity=".22"/>')
    o.append(line([None if not np.isfinite(v) else v for v in med], x0, w, ys, CTL, sw=2))
    o.append(line(ch["all"], x0, w, ys, KID))
    pk, pc = probe_mean(ch["all"]), float(np.nanmean(med[(PROBE[0] + 500) // 50:(PROBE[1] + 500) // 50]))
    xr = tx(PROBE[1], x0, w) + 12
    o.append(bracket(xr, ys(0), ys(pk), KID, "trẻ", f"{pre}_A" if "pupil_tepr_probe" in cited else None))
    o.append(bracket(xr + 34, ys(0), ys(pc), CTL, "Ctrl"))
    y += h + 50

    def cond_panel(x0, key_a, key_b, lab_a, lab_b, title, pid, f):
        hw = (W - 60) / 2 - 70
        a = np.array([np.nan if v is None else v for v in ch[key_a]], float)
        b = np.array([np.nan if v is None else v for v in ch[key_b]], float)
        lo_, hi_ = min(np.nanmin(a), np.nanmin(b), -100), max(np.nanmax(a), np.nanmax(b), 300)
        ys_ = axis_trace(x0, y, hw, 120, lo_, hi_, title, o)
        o.append(line(ch[key_b], x0, hw, ys_, KID, "5 4", 2.2) + line(ch[key_a], x0, hw, ys_, KID))
        ga, gb = probe_mean(ch[key_a]), probe_mean(ch[key_b])
        cg = float(np.median(ctrlF[f]))
        xr_ = tx(PROBE[1], x0, hw) + 10
        o.append(bracket(xr_, ys_(gb), ys_(ga), KID, f"{row[f]:+.0f}".replace("-", "−"), pid))
        cgs = f"{cg:+.0f}".replace("-", "−")
        o.append(f'<text x="{x0 + hw}" y="{y + 120 + 43}" font-size="10" fill="#5B6A72" text-anchor="end">Ctrl trung vị {cgs}</text>')
        o.append(f'<line x1="{x0}" x2="{x0 + 18}" y1="{y + 120 + 40}" y2="{y + 120 + 40}" stroke="{KID}" stroke-width="2.6"/>'
                 f'<text x="{x0 + 22}" y="{y + 120 + 43}" font-size="10" fill="#3E4C54">{lab_a}</text>'
                 f'<line x1="{x0 + 110}" x2="{x0 + 128}" y1="{y + 120 + 40}" y2="{y + 120 + 40}" stroke="{KID}" stroke-width="2.2" stroke-dasharray="5 4"/>'
                 f'<text x="{x0 + 132}" y="{y + 120 + 43}" font-size="10" fill="#3E4C54">{lab_b}</text>')
        return ga - gb, cg

    if "pupil_load_effect" in cited or "pupil_distractor_effect" in cited:
        cond_panel(40, "high", "low", "6 chấm (khó)", "3 chấm (dễ)", "B · Bài khó vs bài dễ", f"{pre}_B", "pupil_load_effect")
        cond_panel(40 + (W - 60) / 2 + 20, "emo", "empty", "sau tranh cảm xúc", "sau ô trống", "C · Tranh cảm xúc vs ô trống", f"{pre}_C", "pupil_distractor_effect")
        y += 120 + 80

    # D: đỉnh giãn từng lượt
    pick = None
    if any(FEAT[f][0] == "D" for f in cited):
        cvs = ctrlF.set_index("subject")["pupil_peak_probe_cv"]
        pick = int((cvs - cvs.median()).abs().idxmin())
        vk = per[sid]["pupil_peak_probe"].to_numpy()
        vc = per[pick]["pupil_peak_probe"].to_numpy()
        both = np.r_[vk, vc]
        lo_, hi_ = min(np.nanpercentile(both, 1), 0), np.nanpercentile(both, 99.5)
        hw = (W - 60) / 2 - 10
        o.append(f'<text x="40" y="{y - 22}" font-size="13" font-weight="700" fill="{INK}">D · Đỉnh giãn lúc chấm thử của TỪNG lượt '
                 f'(theo thứ tự lượt, cùng thang)</text>')
        s1, odd_k, _ = scatter(40, y, hw, 110, vk, lo_, hi_, KID, f"Trẻ #{sid}", f"{pre}_D")
        s2, odd_c, _ = scatter(40 + hw + 20, y, hw, 110, vc, lo_, hi_, CTL, f"Ctrl #{pick} (độ dao động gần trung vị Ctrl)")
        o += [s1, s2, f'<text x="40" y="{y + 126}" font-size="10" fill="#5B6A72">◯ = lượt vọt cao bất thường '
                       f'(trên Q3 + 1,5·IQR của chính trẻ đó) · trẻ {odd_k} lượt, Ctrl {odd_c} lượt</text>']
        y += 110 + 50

    # E: thước so với từng Ctrl
    erow = [f for f in cited if FEAT[f][0] == "E"]
    if erow:
        o.append(f'<text x="40" y="{y - 8}" font-size="13" font-weight="700" fill="{INK}">E · So với từng trẻ Ctrl '
                 f'(<tspan fill="{CTL}">●</tspan> một Ctrl · <tspan fill="{KID}">◆</tspan> trẻ)</text>')
        y += 22
        for f in erow:
            o.append(ruler(40, y, W - 80, RULER.get(f, FEAT[f][1]), float(row[f]), ctrlF[f].to_numpy(), FEAT[f][3], f"{pre}_E_{f}"))
            y += 40
    svg = f'<svg viewBox="0 0 {W} {y}" style="display:block;width:100%;height:auto">{"".join(o)}</svg>'

    # ---- thẻ
    def compare(f, want, strong):
        v, ref = float(row[f]), ctrlF[f].to_numpy()
        below, n, m = rank(v, ref)
        frac = below / n
        rel = f"cao hơn {below}/{n} Ctrl" if frac >= .5 else f"thấp hơn {n - below}/{n} Ctrl"
        ok = (frac >= (.75 if strong else .5)) if want > 0 else (frac <= (.25 if strong else .5))
        return v, m, rel, ok

    def see(f, v, m, rel):
        k, name = FEAT[f][3], FEAT[f][2]
        txt = {"A": "Đồ thị A: ngoặc ở pha chấm thử — đường trẻ so với đường Ctrl.",
               "B": "Đồ thị B: ngoặc ở pha chấm thử — khoảng cách giữa đường 6 chấm và 3 chấm.",
               "C": "Đồ thị C: ngoặc ở pha chấm thử — khoảng cách giữa đường sau tranh cảm xúc và sau ô trống.",
               "D": (f"Đồ thị D: chấm của trẻ tản {'rộng' if 'cao' in rel else 'gọn'} hơn Ctrl #{pick}." if f.endswith("_cv")
                     else f"Đồ thị D: các lượt khoanh ◯ là lượt vọt cao bất thường."),
               "E": "Đồ thị E: hình thoi của trẻ so với dãy chấm Ctrl."}[FEAT[f][0]]
        return f"{txt} <b>Cả phiên</b>: {name} — trẻ <b>{fmt(v, k)}</b>, Ctrl trung vị {fmt(m, k)} → <b>{rel}</b>."

    cards = []
    for sent, other in [(x, o_) for t, o_ in sents for x in re.split(r"(?<=\])\.?\s+(?=[A-Z])", t)]:
        ids = list(dict.fromkeys(i for i in re.findall(r"\[(E\d+)\]", sent) if i in ev and ev[i]["feature"] in FEAT))
        if not ids or CODE_SENT.match(sent.strip()):
            continue
        q = "“" + re.sub(r"\s*\[(E\d+)\]", r"”&nbsp;<span class='gz-e'>\1</span>", html.escape(sent.strip()).rstrip("."), count=1)
        q = re.sub(r"\s*\[(E\d+)\]", r"<span class='gz-e'>\1</span>", q)
        rows = []
        for i in ids:
            e = ev[i]
            f = e["feature"]
            mm = re.match(r"(higher|lower)", e.get("comparison", ""))
            want = (1 if mm.group(1) == "higher" else -1) if mm else int(np.sign(e.get("z") or 0))
            v, m, rel, ok = compare(f, want, abs(e.get("z") or 0) >= 1)
            panel = FEAT[f][0]
            to = f"{pre}_E_{f}" if panel == "E" else f"{pre}_{panel}" + ("s" if f.endswith("_skew") else "")
            rows.append(dict(id=i, c=GREEN if ok else RED, v="Khớp với đồ thị" if ok else "Không thấy", vi=vi_of(e),
                             see=see(f, v, m, rel), to=to, lab=f"{panel} · {FEAT[f][1]}"))
        worst = RED if any(r["c"] == RED for r in rows) else GREEN
        cards.append(dict(c=worst, q=q, other=other, rows=rows))
    for e in missed:   # bằng chứng đồng tử có trong gói nhưng báo cáo không nhắc
        f = e["feature"]
        mm = re.match(r"(higher|lower)", e.get("comparison", ""))
        v, m, rel, _ = compare(f, 1, False)
        panel = FEAT[f][0]
        cards.append(dict(c=AMBER, other=False, q=f'<span class="miss">Báo cáo không nhắc: {vi_of(e)}</span>',
                          rows=[dict(id=e["id"], c=AMBER, v="Báo cáo chưa nói", vi="", see=see(f, v, m, rel),
                                     to=f"{pre}_E_{f}" if panel == "E" else f"{pre}_{panel}", lab=f"{panel} · {FEAT[f][1]}")]))

    def row_html(r):
        return (f'<div class="gz-row"><div class="gz-h"><span class="gz-e">{r["id"]}</span>'
                f'<span class="gz-to" data-to="{r["to"]}" data-c="{r["c"]}" style="border-color:{r["c"]};color:{r["c"]}">◂ {r["lab"]}</span>'
                f'<b class="gz-v" style="background:{r["c"]}">{r["v"]}</b></div>'
                + (f'<div class="gz-vi">{r["vi"]}</div>' if r["vi"] else "") + f'<div class="gz-s">{r["see"]}</div></div>')
    html_cards = "".join(
        f'<div class="gz-card" style="border-left-color:{c["c"]}">'
        + ('<div class="gz-h"><span class="gz-oth">bổ sung · không dùng để kết luận</span></div>' if c["other"] else "")
        + f'<div class="gz-q">{c["q"]}</div>' + "".join(row_html(r) for r in c["rows"]) + "</div>" for c in cards)
    rows_all = [r for c in cards for r in c["rows"]]
    n_ok = sum(r["c"] == GREEN for r in rows_all)
    n_chk = sum(r["c"] in (GREEN, RED) for r in rows_all)
    n_miss = sum(r["c"] == AMBER for r in rows_all)
    bf = case["board_final"]
    truth = "ADHD" if case["label"] == 1 else "Ctrl"
    right = (bf["final_risk_level"] == "high_risk") == (case["label"] == 1)
    return f'''<!-- {marker}:BEGIN -->
<section class="slide">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Agent mô tả đồng tử của trẻ #{sid} thế nào — đối chiếu trên đồ thị đồng tử thật của phiên đo</span></p>
  <div class="vx gz"><svg class="links"></svg>
    <div class="gz-app">
      <div class="gz-bar">Sternberg · trẻ #{sid} ({truth}) · {ch["n"]} lượt có đồng tử hợp lệ · EyeLink 1 kHz, cỡ đồng tử tính bằng đơn vị máy đo,
        mỗi điểm vẽ = trung bình 50 ms · Ctrl = {len(ctrlT)} trẻ đối chứng (trừ chính trẻ)</div>
      <div class="gz-body">
        {svg}
        <div class="gz-leg"><span><i style="background:{KID}"></i>trẻ #{sid}</span>
          <span><i style="background:{CTL}"></i>Ctrl trung vị · dải xám = 50% Ctrl ở giữa</span>
          <span>◯ đậm = chỗ thẻ bên phải trỏ tới</span></div>
      </div>
    </div>
    <div class="gz-right">
      <div class="gz-sum">Hệ kết luận <b style="color:var(--warm)">{bf["final_risk_level"].replace("_", " ").upper()}</b>
        (nhãn thật {truth}{", đúng" if right else ", <b style='color:#C0392B'>sai</b>"}). Mỗi thẻ = một câu về <b>đồng tử</b> trong báo cáo
        (<b>nguyên văn</b>), đối chiếu trên đồ thị: <b style="color:{GREEN}">{n_ok}/{n_chk} bằng chứng khớp với dữ liệu</b>{f", thêm {n_miss} bằng chứng đồng tử báo cáo chưa nhắc (thẻ cam)" if n_miss else ""}.</div>
      {html_cards}
    </div>
    <script>document.currentScript.previousElementSibling.addEventListener("scroll",
      function(){{window.dispatchEvent(new Event("resize"))}})</script>
  </div>
  <div class="foot"><span>Dữ liệu gốc Rojas-Líbano et al. 2019 · scripts/build_case_pupil.py, slide_case_pupil.py · báo cáo: {run.name}/{report_name}</span><span>0 / 0</span></div>
</section>
<!-- {marker}:END -->'''


def main():
    deck = DECK.read_text()
    for index, marker, after in CHILDREN:
        block = build(index, marker)
        if f"<!-- {marker}:BEGIN -->" in deck:
            deck = re.sub(rf"<!-- {marker}:BEGIN -->.*?<!-- {marker}:END -->", lambda m: block, deck, flags=re.S)
        else:
            deck = deck.replace(f"<!-- {after}:END -->", f"<!-- {after}:END -->\n\n" + block, 1)
    DECK.write_text(renumber(deck))
    print("ok", DECK, deck.count('<section class="slide'), "slide")


if __name__ == "__main__":
    main()
