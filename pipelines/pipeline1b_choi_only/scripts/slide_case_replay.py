"""Sinh slide "Phát lại bài test của một trẻ — góc nhìn bác sĩ".

Trái: dựng lại màn hình nhiệm vụ Sternberg của từng trial theo đúng mốc Events, gaze thật chạy
trên đó, đồng tử (% so với baseline) đặt cạnh dải 22 Ctrl, hành vi (bấm nút, đúng/sai, RT) và dải
toàn phiên. Phải: lời giải thích cuối của Board (sau Critic), mỗi đặc trưng được nêu là một chip
dẫn về trial minh hoạ và về con số đối chiếu trên dữ liệu gốc.

Dữ liệu từ scripts/build_case_replay.py. Ghi giữa marker REPLAY:BEGIN / REPLAY:END, ngay sau
AUDIT:END (không chèn vào giữa khối AUDIT vì make_slides_audit.py sinh lại khối đó), rồi đánh lại số trang.

    .venv/bin/python scripts/build_case_replay.py --index 1
    .venv/bin/python scripts/slide_case_replay.py --index 1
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

DECK = Path("outputs/bao_cao_slide.html")
DATA = Path("outputs/case_replay")
TAG = "nemotron_fullev2_newagents_s42"   # hệ đã chốt: Gaze = Lévy + LR thuần

# mỗi nhóm bằng chứng: đặc trưng Board có thể nêu -> nhóm
GROUPS = {
    "E1": ["pupil_peak_probe_cv", "pupil_tepr_probe_cv", "pupil_slope_probe_cv", "pupil_peak_probe_skew",
           "pupil_tepr_probe_skew"],
    "E2": ["pupil_tepr_probe", "pupil_load_effect"],
    "E3": ["gaze_levy_alpha_pdf_x", "gaze_levy_alpha_pdf_y", "gaze_levy_alpha_pdf", "gaze_levy_gamma_msd",
           "gaze_levy_alpha_dfa"],
    "E4": ["behav_dprime", "behav_dprime_load_high", "behav_dprime_load_low", "behav_accuracy"],
    "E5": ["behav_rt_delta_sd", "behav_rt_cv", "behav_rt_prev_cv", "behav_lapse_rate", "behav_rt_prev_iqr",
           "behav_rt_prev_sd", "behav_correct_cv"],
    "E6": ["pupil_distractor_effect"],
}
FEAT2E = {f: e for e, fs in GROUPS.items() for f in fs}


def vn(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def pick(trials, cond, key, rev=False):
    c = [t for t in trials if cond(t)]
    return sorted(c, key=key, reverse=rev)[0]["k"] if c else None


def evidence(case, child, ctrl, beh):
    T = child["trials"]
    CT = ctrl["trial"]
    ok = [t for t in T if t["gaze_ok"] >= 0.8]
    easy = [t for t in ok if CT[t["k"]]["probe_ok"] and CT[t["k"]]["n_right"] >= .8 * max(CT[t["k"]]["n_ans"], 1)]
    spec = {}
    for r in case["specialist_reports"]:
        for e in r["top_evidence"]:
            spec[e["feature"]] = (r["agent_name"], e["contrast"], e["ctrl_rank"])
        for e in r["localized_findings"]:
            spec.setdefault(e["metric"], (r["agent_name"], e["contrast"], f"{e['n_trials']} trial"))

    peaks = np.array([t["peak"] for t in T if t["peak"] is not None])
    cq = ctrl["peak_q"]
    med = float(np.median(peaks))
    hi_peak = pick(ok, lambda t: t["peak"] is not None, lambda t: t["peak"], rev=True)
    lo_peak = pick(ok, lambda t: t["peak"] is not None, lambda t: t["peak"])
    blunt = pick(ok, lambda t: t["peak"] is not None and t["load"] == 2 and t["perf"] is not None,
                 lambda t: abs(t["peak"] - med))
    jumpy = pick(ok, lambda t: t["load"] == 1, lambda t: sum(j[5] > ctrl["jump_p90"] for j in t["jumps"]), rev=True)
    fa = pick(easy, lambda t: t["load"] == 2 and t["corr"] == 2 and t["press"] and t["press"][1] == 9,
              lambda t: -t["gaze_ok"])
    miss = pick(easy, lambda t: t["load"] == 2 and t["corr"] == 1 and t["press"] and t["press"][1] == 10,
                lambda t: -t["gaze_ok"])
    omit = pick(easy, lambda t: t["press"] is None, lambda t: -t["gaze_ok"])
    slow = pick(ok, lambda t: t["rt"] is not None, lambda t: t["rt"], rev=True)
    emo = pick(ok, lambda t: t["dist"] == 6 and t["peak"] is not None, lambda t: -t["gaze_ok"])

    n_long = sum(j[5] > ctrl["jump_p90"] for t in T if t["load"] == 1 for j in t["jumps"])
    n_all = sum(len(t["jumps"]) for t in T if t["load"] == 1)
    rts = np.array([t["rt"] for t in T if t["rt"] is not None])
    rq = ctrl["rt_q"]

    def claim(fs):
        out = []
        for f in fs:
            if f in spec:
                a, z, rank = spec[f]
                out.append(f"<code>{f}</code> z = {'+' if z > 0 else ''}{vn(z, 2)} ({html.escape(str(rank))})")
        return out

    cl = child["clinical"]
    ref = {k: np.array([c[k] for c in ctrl["clinical"]], float) for k, *_ in METRICS}
    side = {m[0]: m[3] for m in METRICS}

    def V(*keys):
        """Mức dữ liệu gốc ủng hộ: theo vùng của các chỉ số phần mềm tương ứng (xấu nhất trong các khoá)."""
        zs = [zone(cl[k], ref[k], side[k])[0] for k in keys]
        if "Bất thường" in zs or "Theo dõi" in zs:
            return ("ok", "Thấy rõ trên dữ liệu gốc")
        return ("weak", "Không thấy trên dữ liệu gốc")

    def rel(k):
        z, below, n = zone(cl[k], ref[k], side[k])
        return f"thấp hơn {n - below}/{n}" if side[k] == "low" else f"cao hơn {below}/{n}"

    iqr_ok = zone(cl["pupil_peak_iqr"], ref["pupil_peak_iqr"], "high")[0] != "Bình thường"  # noqa: E501
    E = {
        "E1": dict(
            title="Đồng tử phản ứng thất thường giữa các lượt trả lời", ch="Pupil",
            claim=claim(GROUPS["E1"]),
            see=(f"Đỉnh giãn đồng tử ở probe của từng trial (hàng dưới cùng của dải phiên): độ trải giữa các lượt (IQR) "
                 f"của trẻ {vn(cl['pupil_peak_iqr'])}%, trung vị Ctrl {vn(np.nanmedian(ref['pupil_peak_iqr']))}% "
                 f"({rel('pupil_peak_iqr')} Ctrl). "
                 + ("Độ trải lớn hơn thật." if iqr_ok else "Độ trải tuyệt đối <b>không</b> lớn hơn Ctrl: chỉ số "
                    "“thất thường” cao chủ yếu vì mức giãn trung bình thấp (mẫu số nhỏ).")),
            verdict=("ok", "Thấy rõ trên dữ liệu gốc") if iqr_ok else ("partial", "Đúng số, nhưng do mức giãn thấp"),
            trials=[[hi_peak, "đỉnh cao nhất"], [lo_peak, "đỉnh thấp nhất"]], focus="probe"),
        "E2": dict(
            title="Đồng tử giãn ít khi nhớ lại để trả lời", ch="Pupil",
            claim=claim(GROUPS["E2"]),
            see=(f"Đường cam (trẻ) so với dải xanh (22 Ctrl) trong pha probe. Trung vị đỉnh giãn: trẻ {vn(med)}% "
                 f"so với Ctrl {vn(cq[2])}% — {rel('pupil_peak')} Ctrl."),
            verdict=V("pupil_peak"),
            trials=[[blunt, "trial tải cao điển hình"]], focus="probe"),
        "E3": dict(
            title="Mắt hay nhảy xa đột ngột khi xem chấm", ch="Gaze",
            claim=claim(["gaze_levy_alpha_pdf_x", "gaze_levy_alpha_pdf_y", "gaze_levy_alpha_pdf", "gaze_levy_gamma_msd"]),
            see=(f"Vạch cam trên màn hình = bước nhảy giữa hai lần dừng mắt dài hơn ngưỡng 90% của Ctrl "
                 f"({vn(ctrl['jump_p90'], 0)} px). Tỉ lệ ở trẻ: {n_long}/{n_all} = {vn(100 * n_long / max(n_all, 1))}% "
                 f"— {rel('long_jump')} Ctrl. Chỉ số của mô hình đo trên đuôi phân bố bước mắt 1 ms, "
                 f"bác sĩ không kiểm được bằng mắt."),
            verdict=V("long_jump"),
            trials=[[jumpy, "trial nhiều bước dài nhất"]], focus="arrays"),
        "E4": dict(
            title="Phân biệt chấm đã thấy / chưa thấy kém", ch="Behavioral",
            claim=claim(GROUPS["E4"]),
            see=(f"Tỉ lệ đúng (trong các trial có bấm): bài dễ {vn(100 * beh['acc1'])}% · bài khó "
                 f"{vn(100 * beh['acc2'])}%, Ctrl {vn(100 * beh['c_acc1'])}% · {vn(100 * beh['c_acc2'])}%. "
                 f"Báo động giả {fmtv(cl['fa'], 'pct')} ({rel('fa')} Ctrl). Trial minh hoạ: đa số Ctrl trả lời đúng, trẻ thì sai."),
            verdict=V("dprime", "fa"),
            trials=[[fa, "báo động giả"], [miss, "bỏ lỡ"]], focus="probe"),
        "E5": dict(
            title="Bấm trả lời thất thường, lúc vội lúc bỏ trống", ch="Behavioral",
            claim=claim(GROUPS["E5"]),
            see=(f"RT dao động {fmtv(cl['rt_cv'], 'f2')} ({rel('rt_cv')} Ctrl); RT trung vị {fmtv(cl['rt_median'], 'ms')} "
                 f"({rel('rt_median')} Ctrl). Không bấm ở {beh['omit']}/{len(T)} trial "
                 f"({vn(100 * beh['omit'] / len(T))}%; Ctrl trung bình {vn(100 * beh['c_omit'])}%) — ô xám đậm ở dải phiên."),
            verdict=V("rt_cv", "omission", "rt_median"),
            trials=[[omit, "bỏ sót"], [slow, "chậm nhất"]], focus="probe"),
        "E6": dict(
            title="Phản ứng đồng tử với ảnh cảm xúc", ch="Pupil",
            claim=claim(GROUPS["E6"]),
            see="Ảnh cảm xúc xuất hiện sau delay, 500 ms. Chỉ số này không có chiều ADHD đáng tin, "
                "nên không dùng để kết luận.",
            verdict=("na", "Không dùng để kết luận"),
            trials=[[emo, "distractor ảnh cảm xúc"]], focus="dist"),
    }
    for e in E.values():
        e["trials"] = [t for t in e["trials"] if t[0] is not None]
    return E, spec


METRICS = [  # khoá, tên, định dạng, phía bất thường
    ("acc", "Trả lời đúng", "pct", "low"),
    ("acc_high", "Đúng ở tải cao (6 chấm)", "pct", "low"),
    ("dprime", "Độ nhạy trí nhớ d′", "f2", "low"),
    ("fa", "Báo động giả (bấm CÓ khi không có)", "pct", "high"),
    ("omission", "Bỏ sót (không bấm nút)", "pct", "high"),
    ("rt_cv", "Dao động thời gian phản hồi (CV)", "f2", "high"),
    ("rt_median", "Thời gian bấm trả lời trung vị (thấp = bấm vội)", "ms", "low"),
    ("pupil_peak", "Giãn đồng tử khi nhớ lại (probe)", "pp", "low"),
    ("pupil_peak_iqr", "Độ trải giãn đồng tử giữa các lượt", "pp", "high"),
    ("on_grid", "Mắt nằm trong lưới khi có kích thích", "pct", "low"),
    ("long_jump", "Bước nhảy mắt dài (> p90 Ctrl)", "pct", "high"),
    ("gaze_valid", "Chất lượng tín hiệu mắt", "pct", None),
]
DOMAINS = [  # miền lâm sàng, chỉ số phần mềm, đặc trưng agent tương ứng
    ("Trí nhớ làm việc", ["dprime", "acc_high"], ["behav_dprime", "behav_dprime_load_high"]),
    ("Báo động giả / xung động", ["fa"], []),
    ("Bỏ sót / chú ý duy trì", ["omission"], ["behav_lapse_rate"]),
    ("Ổn định phản hồi", ["rt_cv"], ["behav_rt_cv", "behav_rt_delta_sd"]),
    ("Đồng tử khi nhớ lại", ["pupil_peak"], ["pupil_tepr_probe", "pupil_load_effect"]),
    ("Bấm trả lời vội", ["rt_median"], []),
    ("Ánh nhìn bám nhiệm vụ", ["on_grid"], []),
    ("Bước nhảy mắt dài", ["long_jump"], ["gaze_levy_alpha_pdf_x", "gaze_levy_alpha_pdf", "gaze_levy_alpha_pdf_y"]),
]
ZONE_C = {"Bất thường": "#C0392B", "Theo dõi": "#D9822B", "Bình thường": "#2E9E5B", "—": "#8A949A"}


def fmtv(v, f):
    return {"pct": lambda: vn(100 * v) + "%", "f2": lambda: vn(v, 2), "ms": lambda: vn(v, 0) + " ms",
            "pp": lambda: vn(v) + "%"}[f]()


def zone(v, ref, side):
    ref = ref[np.isfinite(ref)]
    below = int((ref < v).sum())
    if side is None:
        return "—", below, len(ref)
    if side == "low":
        z = "Bất thường" if v < ref.min() else "Theo dõi" if below / len(ref) <= .1 else "Bình thường"
    else:
        z = "Bất thường" if v > ref.max() else "Theo dõi" if below / len(ref) >= .9 else "Bình thường"
    return z, below, len(ref)


def gauge(v, ref, color):
    ref = np.sort(ref[np.isfinite(ref)])
    lo, hi = min(ref[0], v), max(ref[-1], v)
    pad = (hi - lo) * .08 or 1
    lo, hi = lo - pad, hi + pad
    X = lambda x: 4 + (x - lo) / (hi - lo) * 152  # noqa: E731
    q1, md, q3 = np.percentile(ref, [25, 50, 75])
    dots = "".join(f'<circle cx="{X(r):.1f}" cy="11" r="1.6" fill="#2F6690" fill-opacity=".45"/>' for r in ref)
    return (f'<svg viewBox="0 0 160 22" style="width:160px;height:22px">'
            f'<line x1="{X(ref[0]):.1f}" x2="{X(ref[-1]):.1f}" y1="11" y2="11" stroke="#C9D3DA" stroke-width="2"/>'
            f'<rect x="{X(q1):.1f}" y="6" width="{max(X(q3) - X(q1), 1):.1f}" height="10" rx="2" fill="#2F6690" fill-opacity=".16"/>'
            f'{dots}<line x1="{X(md):.1f}" x2="{X(md):.1f}" y1="4" y2="18" stroke="#2F6690" stroke-width="1.4"/>'
            f'<path d="M{X(v):.1f} 2l5 8-5 8-5-8z" fill="{color}" stroke="#fff" stroke-width="1"/></svg>')


def report_features(crep):
    """Đặc trưng báo cáo cho bác sĩ đã dẫn: trong phần quan sát (ủng hộ) và phần ngược chiều."""
    ev = {e["id"]: e for e in crep["evidence"]}
    ids = lambda t: [ev[i] for i in re.findall(r"\[(E\d+)\]", t) if i in ev]  # noqa: E731
    sup = {e["feature"]: e for o in crep["observations"] for e in ids(o["text"])}
    con = {e["feature"]: e for t in crep["against"] for e in ids(t)}
    return sup, con


def clinical(child, ctrl, crep):
    ref = {k: np.array([c[k] for c in ctrl["clinical"]], float) for k, *_ in METRICS}
    rows, Z = [], {}
    for k, name, f, side in METRICS:
        v = child["clinical"][k]
        z, below, n = zone(v, ref[k], side)
        Z[k] = z
        rel = f"thấp hơn {n - below}/{n} Ctrl" if side == "low" else f"cao hơn {below}/{n} Ctrl" if side else f"Ctrl trung vị {fmtv(np.nanmedian(ref[k]), f)}"
        rows.append(f'<tr><td>{name}</td><td class="v">{fmtv(v, f)}</td><td>{gauge(v, ref[k], ZONE_C[z])}</td>'
                    f'<td><span class="rp-z" style="color:{ZONE_C[z]}">{z}</span><br><small>{rel}</small></td></tr>')
    sup, con = report_features(crep)
    comp, n_sw, n_match = [], 0, 0
    for dom, ks, feats in DOMAINS:
        sw = [Z[k] for k in ks]
        sw_bad = any(z in ("Bất thường", "Theo dõi") for z in sw)
        worst = "Bất thường" if "Bất thường" in sw else "Theo dõi" if "Theo dõi" in sw else "Bình thường"
        n_sw += sw_bad
        cited = [sup[f] for f in feats if f in sup]
        disc = [con[f] for f in feats if f in con and f not in sup]
        if cited:
            ag, ag_c = "; ".join(f'{e["finding"]} <span class="rp-eid">{e["id"]}</span>' for e in cited), "#B5673A"
        elif disc:
            ag, ag_c = "xếp vào điểm không ủng hộ · " + "; ".join(f'{e["finding"]} <span class="rp-eid">{e["id"]}</span>'
                                                               for e in disc), "#6B7378"
        else:
            ag, ag_c = "không nêu", "#8A949A"
        if sw_bad and cited:
            m, mc = "✓ Khớp", "#23784A"
            n_match += 1
        elif sw_bad and disc:
            m, mc = "✗ Báo cáo gạt đi", "#C0392B"
        elif sw_bad:
            m, mc = "– Báo cáo bỏ sót", "#B5541E"
        elif cited:
            m, mc = "✗ Không thấy trên dữ liệu gốc", "#C0392B"
        else:
            m, mc = "✓ Cùng bình thường", "#23784A"
            n_match += 1
        comp.append(f'<tr><td>{dom}</td><td style="color:{ZONE_C[worst]};font-weight:600">{worst}</td>'
                    f'<td style="color:{ag_c}">{ag}</td><td style="color:{mc};font-weight:600;white-space:nowrap">{m}</td></tr>')
    return "".join(rows), "".join(comp), n_sw, n_match


def report_html(crep):
    """Báo cáo cho bác sĩ; mỗi mã [E#] thành chip mở trial minh hoạ của nhóm bằng chứng tương ứng."""
    ev = {e["id"]: e for e in crep["evidence"]}

    def chips(t):
        def one(m):
            e = ev.get(m.group(1))
            g = FEAT2E.get(e["feature"]) if e else None
            attr = f' data-e="{g}"' if g else ""
            tip = f' title="{e["feature"]} · z {e["z"]} · {e["comparison"]}"' if e else ""
            return f'<span class="rp-chip"{attr}{tip}>{m.group(1)}</span>'
        return re.sub(r"\[(E\d+)\]", one, html.escape(t))
    obs = "".join(f'<li><b>{html.escape(o["domain"])}.</b> {chips(o["text"])}</li>' for o in crep["observations"])
    con = "".join(f"<li>{chips(t)}</li>" for t in crep["against"])
    return (f'<p><b>Tóm tắt.</b> {chips(crep["summary"])}</p><ul>{obs}</ul>'
            + (f'<p><b>Điểm không ủng hộ:</b></p><ul>{con}</ul>' if con else "")
            + f'<p><b>Gợi ý can thiệp:</b> {" · ".join(html.escape(i["focus_area"] + ": " + i["suggested_action"]) for i in crep.get("interventions", []))}</p>')


def rationale_html(text, spec):
    """Tách câu, bọc tên đặc trưng thành chip; kiểm z Board trích so với z Specialist đưa."""
    out = []
    for sent in re.split(r"(?<=[.])\s+(?=[A-Z])", text.strip()):
        s = html.escape(sent)

        def chip(m):
            f, zs = m.group(1), m.group(3)
            e = FEAT2E.get(f)
            if not e:
                return m.group(0)
            mark = ""
            if zs is not None and f in spec:
                ok = abs(float(zs) - spec[f][1]) < 0.011
                mark = '<i class="ok">✓</i>' if ok else '<i class="bad">✗</i>'
            z = f" (z={zs})" if zs is not None else ""
            return f'<span class="rp-chip" data-e="{e}">{f}{z}{mark}</span>'

        s = re.sub(r"\b((pupil|gaze|behav)_[a-z_]+)(?: \(z=([+\-]?\d+\.\d+)\))?", chip, s)
        out.append(f"<p>{s}</p>")
    return "".join(out)


def build(index):
    child = json.loads((DATA / f"session_{index:02d}.json").read_text())
    ctrl = json.loads((DATA / "ctrl_ref.json").read_text())
    case = json.loads((Path("outputs/exp_mas_trace_macdys") / TAG / "cases.json").read_text())[f"{child['subject']:02d}"]
    assert case["group_truth"] == child["group"]

    tr = pd.read_csv("data/processed/trials.csv")
    c = tr[tr.label == 0]
    om = c.groupby("subject").behav_omission.mean()
    T = child["trials"]
    ans = [t for t in T if t["perf"] is not None]
    beh = dict(
        acc1=np.mean([t["perf"] for t in ans if t["load"] == 1]), acc2=np.mean([t["perf"] for t in ans if t["load"] == 2]),
        c_acc1=c[c.cond_load == 1].behav_correct.mean(), c_acc2=c[c.cond_load == 2].behav_correct.mean(),
        omit=sum(t["press"] is None for t in T), c_omit=om.mean(), c_omit_max=om.max())
    E, spec = evidence(case, child, ctrl, beh)

    bf = case["board_final"]
    crep = json.loads((Path("outputs/exp_mas_trace_macdys") / TAG / "clinical_reports_nemotron.json").read_text())[f"{child['subject']:02d}"]
    clin_rows, comp_rows, n_sw, n_match = clinical(child, ctrl, crep)
    payload = dict(child=child, ctrl={k: v for k, v in ctrl.items() if k not in ("clinical", "seq")}, E=E)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    agents = "".join(
        f'<span class="rp-ag {"hi" if r["predicted_label"] == "high_risk" else "lo"}">{a} · {vn(r["risk_score"], 2)}</span>'
        for r, a in zip(case["specialist_reports"], ["Pupil", "Gaze", "Behavioral"]))
    crit = case["critic_report"]
    n_block = sum(i["severity"] == "blocking" for i in crit["issues"])
    cards = "".join(
        f'''<div class="rp-ev" data-e="{k}"><div class="rp-evh"><span class="rp-tag {e["verdict"][0]}">{e["verdict"][1]}</span>
  <span class="rp-evt">{e["title"]}</span></div>
  <div class="rp-evb"><div class="rp-claim"><span>Số liệu của agent (kiểm toán)</span>{" · ".join(e["claim"]) or "—"}</div>
  <div class="rp-see"><span>Trên bài test</span>{e["see"]}</div>
  <div class="rp-btns">{"".join(f'<button data-k="{t[0]}" data-e="{k}">▶ trial {t[0] + 1} · {t[1]}</button>' for t in e["trials"])}</div></div></div>'''
        for k, e in E.items())

    return f'''<!-- REPLAY:BEGIN -->
<section class="slide alt">
<style>
  .rp{{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:18px;align-items:start}}
  .rp-card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}}
  .rp-head{{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline;font-size:13px;color:var(--muted)}}
  .rp-head b{{color:var(--ink)}}
  .rp-pill{{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600}}
  .rp-pill.ok{{background:#DDF0E3;color:#23784A}} .rp-pill.bad{{background:#FBE3D6;color:#B5541E}}
  .rp-pill.om{{background:#E4E2DD;color:#4A4F52}}
  .rp svg{{display:block;width:100%;height:auto;font-family:inherit}}
  #rp-scr{{max-height:330px}}
  .rp-ctl{{display:flex;gap:8px;align-items:center;margin:6px 0 2px;font-size:12px;color:var(--muted)}}
  .rp-ctl button,.rp-btns button{{border:1px solid var(--line);background:#fff;border-radius:6px;padding:3px 9px;
    font:inherit;font-size:12px;cursor:pointer;color:var(--ink)}}
  .rp-ctl button.on{{background:var(--teal);color:#fff;border-color:var(--teal)}}
  .rp-btns button:hover,.rp-ctl button:hover{{background:var(--teal-soft)}}
  .rp-lg{{font-size:11.5px;color:var(--muted);display:flex;flex-wrap:wrap;gap:4px 12px;margin-top:3px}}
  .rp-lg i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}}
  .rp-right{{display:flex;flex-direction:column;gap:10px;position:sticky;top:0}}
  .rp-ag{{font-size:12px;padding:2px 8px;border-radius:10px;margin-right:4px}}
  .rp-ag.hi{{background:var(--warm-soft);color:var(--warm)}} .rp-ag.lo{{background:var(--teal-soft);color:var(--teal)}}
  .rp-rat p{{font-size:12.5px;line-height:1.55;margin:0 0 5px;color:var(--ink)}}
  .rp-rat ul{{margin:0 0 6px;padding-left:18px}} .rp-rat li{{font-size:12.5px!important;line-height:1.5!important;margin-bottom:3px}}
  .rp-eid{{font-size:10px;font-weight:700;color:var(--teal)}}
  .rp-chip{{background:#F1EEE6;border:1px solid #DDD6C8;border-radius:5px;padding:0 4px;cursor:pointer;
    font-family:ui-monospace,Menlo,monospace;font-size:11px;white-space:nowrap}}
  .rp-chip:hover,.rp-chip.on{{background:var(--warm-soft);border-color:var(--warm)}}
  .rp-chip i{{font-style:normal;margin-left:3px}} .rp-chip i.ok{{color:#23784A}} .rp-chip i.bad{{color:#C0392B}}
  .rp-ev{{border:1px solid var(--line);border-radius:8px;background:#fff}}
  .rp-ev.on{{border-color:var(--warm);box-shadow:0 0 0 2px var(--warm-soft)}}
  .rp-evh{{padding:6px 9px;cursor:pointer;font-size:12.5px;display:flex;flex-wrap:wrap;gap:4px 8px;align-items:center}}
  .rp-evt{{flex-basis:100%;color:var(--ink)}}
  .rp-evb{{display:none;padding:0 9px 8px;font-size:12px;line-height:1.5;color:var(--muted)}}
  .rp-ev.on .rp-evb{{display:block}}
  .rp-claim span,.rp-see span{{display:block;font-size:10.5px;font-weight:700;letter-spacing:.8px;text-transform:uppercase;
    color:var(--teal);margin-top:5px}}
  .rp-claim code{{font-size:11px}}
  .rp-tag{{font-size:11px;padding:0 7px;border-radius:9px}}
  .rp-tag.ok{{background:#DDF0E3;color:#23784A}} .rp-tag.partial{{background:#FFF1D6;color:#9A6A00}}
  .rp-tag.weak{{background:#FBE3D6;color:#B5541E}} .rp-tag.na{{background:#ECEAE5;color:#6B7378}}
  .rp-btns{{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}}
  .rp-sub{{font-size:11.5px;color:var(--muted);margin:0}}
  .rp-app{{background:#fff;border:1px solid #C9D3DA;border-radius:10px;overflow:hidden;box-shadow:0 4px 18px rgba(31,42,48,.08)}}
  .rp-bar{{background:#1F2A30;color:#C9D3DA;font-size:12px;padding:6px 10px;display:flex;gap:6px;align-items:center}}
  .rp-bar i{{width:9px;height:9px;border-radius:50%;background:#5B6A72;display:inline-block}}
  .rp-bar span{{margin-left:8px}} .rp-bar b{{color:#F6E7DD}}
  .rp-pat{{background:#EEF2F4;border-bottom:1px solid #D7DEE2;padding:6px 12px;font-size:12.5px;display:flex;flex-wrap:wrap;gap:4px 16px;color:#3E4C54}}
  .rp-body{{padding:8px 12px 10px}}
  .rp-h4{{font-size:13.5px;font-weight:700;margin:10px 0 4px;color:var(--ink)}}
  .rp-h4 small{{font-weight:400;color:var(--muted);font-size:11.5px;margin-left:8px}}
  table.rp-clin{{width:100%;border-collapse:collapse;font-size:12px}}
  table.rp-clin td{{padding:2px 6px;border-bottom:1px solid #EEF0F1;vertical-align:middle}}
  table.rp-clin td.v{{font-weight:700;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
  table.rp-clin small{{color:var(--muted);font-size:10.5px}}
  .rp-z{{font-weight:700;font-size:11.5px}}
  table.rp-cmp{{width:100%;border-collapse:collapse;font-size:11.5px}}
  table.rp-cmp th{{text-align:left;font-weight:600;color:var(--muted);border-bottom:1px solid var(--line);padding:3px 5px}}
  table.rp-cmp td{{padding:4px 5px;border-bottom:1px solid #F0EDE6;vertical-align:top}}
  table.rp-cmp code{{font-size:10.5px}}
</style>
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Một ca qua “phần mềm của bác sĩ” — dữ liệu gốc so với chuẩn Ctrl, đặt cạnh kết luận của agent</span></p>
  <div class="rp" id="rp">
    <div class="rp-app">
      <div class="rp-bar"><i></i><i></i><i></i><span>Đánh giá trí nhớ làm việc thị giác–không gian (Sternberg) · <b>bản mô phỏng</b> dựng lại từ dataset gốc</span></div>
      <div class="rp-pat"><b>Trẻ #{child["subject"]}</b><span>{child["age"]:.0f} tuổi</span><span>phiên không dùng thuốc</span>
        <span>{len(T)} trial · EyeLink 1000, 1 kHz</span><span>chuẩn so sánh: <b>22 trẻ Ctrl, cùng chuỗi trial</b></span></div>
      <div class="rp-body">
        <div class="rp-head" id="rp-th"></div>
        <svg id="rp-scr" viewBox="-300 -190 600 380"></svg>
        <div class="rp-ctl"><button id="rp-play">▶ Phát</button>
          <span>Tốc độ</span><button data-v=".25">¼×</button><button data-v=".5" class="on">½×</button><button data-v="1">1×</button>
          <button id="rp-layer" class="on" title="bật/tắt lớp Ctrl">Lớp chuẩn Ctrl</button>
          <span id="rp-t" style="margin-left:auto;font-variant-numeric:tabular-nums"></span></div>
        <svg id="rp-tl" viewBox="0 0 720 150"></svg>
        <div class="rp-lg">
          <span><i style="background:#2F6690;opacity:.35"></i><b>Chuẩn Ctrl</b>: nơi 22 trẻ nhìn · đồng tử ± 1 SD · lúc bấm (25–75%) — cùng trial</span>
          <span><i style="background:#1F2A30"></i>chấm suy ra từ mắt Ctrl</span>
          <span><i style="background:#2E6F6B"></i><b>Trẻ</b>: mắt + vệt 300 ms</span>
          <span><i style="background:#B5673A"></i><b>Trẻ</b>: đồng tử (% so với baseline)</span>
          <span><i style="background:#D9822B"></i>bước nhảy &gt; p90 Ctrl</span></div>
        <h4 class="rp-h4">Chỉ số lâm sàng của phiên · so với 22 trẻ Ctrl
          <small>◆ = trẻ · chấm xanh = từng trẻ Ctrl · hộp = 25–75% · vạch = trung vị</small></h4>
        <table class="rp-clin"><tbody>{clin_rows}</tbody></table>
        <p class="rp-sub" style="margin-top:8px"><b style="color:var(--ink)">Toàn phiên · {len(T)} trial</b> — bấm vào cột để mở trial.
          Hàng 1: kết quả (<span style="color:#2E9E5B">■ đúng</span> <span style="color:#D9822B">■ sai</span>
          <span style="color:#4A4F52">■ không bấm</span>) · Hàng 2: RT (dải = 5–95% Ctrl) · Hàng 3: đỉnh đồng tử ở probe (dải = 25–75% Ctrl)</p>
        <svg id="rp-ses" viewBox="0 0 720 118"></svg>
      </div>
    </div>
    <div class="rp-right">
      <div class="rp-card">
        <h4 class="rp-h4" style="margin-top:0">Hệ MAS (agent) kết luận: <span style="color:var(--warm)">{bf["final_risk_level"].replace("_", " ").upper()}</span>
          <small>độ tin cậy {vn(bf["overall_confidence"], 2)} · nhãn thật: {child["group"]}</small></h4>
        <div style="margin:4px 0 8px">{agents}</div>
        <table class="rp-cmp"><thead><tr><th>Miền</th><th>Phần mềm (dữ liệu gốc)</th><th>Báo cáo cho bác sĩ nói</th><th>Đối chiếu</th></tr></thead>
          <tbody>{comp_rows}</tbody></table>
        <p class="rp-sub" style="margin-top:6px">Phần mềm thấy bất thường/cần theo dõi ở <b>{n_sw}/{len(DOMAINS)}</b> miền → cùng hướng
          “nên đánh giá lâm sàng” với agent. Lý do khớp nhau ở <b>{n_match}/{len(DOMAINS)}</b> miền.</p>
      </div>
      <div class="rp-card">
        <p class="rp-sub" style="margin-bottom:4px">Báo cáo cuối cho bác sĩ (Nemotron) — bấm mã bằng chứng để mở trial minh hoạ
          (rê chuột lên mã: đặc trưng, z, xếp hạng):</p>
        <div class="rp-rat">{report_html(crep)}</div>
        <p class="rp-sub">Critic: <b>{crit["verdict"]}</b>, {len(crit["issues"])} vấn đề ({n_block} lỗi chặn).</p>
      </div>
      {cards}
    </div>
  </div>
  <div class="foot"><span>Mốc thời gian từ cột Events · gaze/đồng tử thô EyeLink 1 kHz · vị trí chấm không có trong dataset — suy ra từ mắt 22 Ctrl
    (63/67 phiên cùng chuỗi trial; ô probe ∈ ô encoding ở 67% trial có / 13% trial không) ·
    lời giải thích: outputs/exp_mas_trace_macdys/{TAG} · scripts/build_case_replay.py · scripts/slide_case_replay.py</span><span>0 / 0</span></div>
<script type="application/json" id="rp-data">{data}</script>
<script>
{JS}
</script>
</section>
<!-- REPLAY:END -->'''


JS = r"""
(function(){
  var D = JSON.parse(document.getElementById('rp-data').textContent);
  var T = D.child.trials, C = D.ctrl, E = D.E;
  var T0 = -500, T1 = 7000, GS = 20, PS = 40;
  var NS = 'http://www.w3.org/2000/svg';
  var scr = document.getElementById('rp-scr'), tl = document.getElementById('rp-tl'), ses = document.getElementById('rp-ses');
  var DIST = {3:'Ảnh trung tính', 4:'Lưới trống', 5:'Mảng chấm gây nhiễu', 6:'Ảnh cảm xúc'};
  var cur = 0, t = T0, playing = false, speed = .5, last = null, focusE = null, layer = true;

  function el(tag, a, txt){ var e = document.createElementNS(NS, tag); for (var k in a) e.setAttribute(k, a[k]);
    if (txt != null) e.textContent = txt; return e; }
  function fmt(x){ return String(x).replace('.', ','); }

  // ---------------- mốc pha của trial hiện tại (từ Events thật)
  function phases(tr){
    var arr = [], dist = null, probe = null, fb = null;
    tr.ev.forEach(function(e){ var c = e[1];
      if (c === 1 || c === 2) arr.push(e[0]);
      else if (c >= 3 && c <= 6 && dist === null) dist = e[0];
      else if (c === 7 && probe === null) probe = e[0];
      else if (c === 8 && fb === null) fb = e[0]; });
    if (arr.length < 3) arr = [0, 1300, 2600];
    if (dist === null) dist = 3900; if (probe === null) probe = 4950; if (fb === null) fb = 6450;
    var P = [['fix', T0, arr[0], '+']];
    for (var i = 0; i < 3; i++) { P.push(['arr' + i, arr[i], arr[i] + 750, 'Mảng ' + (i + 1)]);
      P.push(['gap', arr[i] + 750, i < 2 ? arr[i + 1] : dist, i < 2 ? '+' : 'delay']); }
    P.push(['dist', dist, dist + 500, 'Nhiễu']); P.push(['gap', dist + 500, probe, '']);
    P.push(['probe', probe, fb, 'Probe']); P.push(['fb', fb, T1, 'Phản hồi']);
    return P;
  }
  function phaseAt(P, x){ for (var i = 0; i < P.length; i++) if (x >= P[i][1] && x < P[i][2]) return P[i]; return P[P.length - 1]; }

  // ---------------- màn hình nhiệm vụ
  function grid(g, label){
    g.appendChild(el('rect', {x:-100, y:-100, width:200, height:200, fill:'#fff', stroke:'#9AA4AA', 'stroke-width':1.5}));
    for (var i = 1; i < 4; i++) {
      g.appendChild(el('line', {x1:-100 + 50 * i, x2:-100 + 50 * i, y1:-100, y2:100, stroke:'#C9CFD2'}));
      g.appendChild(el('line', {y1:-100 + 50 * i, y2:-100 + 50 * i, x1:-100, x2:100, stroke:'#C9CFD2'})); }
  }
  function badge(g, txt, sub, color){
    g.appendChild(el('text', {x:0, y:-160, 'text-anchor':'middle', 'font-size':19, 'font-weight':700, fill:color || '#1F2A30'}, txt));
    if (sub) g.appendChild(el('text', {x:0, y:-137, 'text-anchor':'middle', 'font-size':13, fill:'#5B6A72'}, sub));
  }
  function drawScreen(){
    var tr = T[cur], P = phases(tr), ph = phaseAt(P, t);
    while (scr.firstChild) scr.removeChild(scr.firstChild);
    scr.appendChild(el('rect', {x:-300, y:-190, width:600, height:380, rx:8, fill:'#E9ECEE'}));
    var g = el('g', {}); scr.appendChild(g);
    var id = ph[0];
    if (id === 'fix' || id === 'gap') {
      g.appendChild(el('path', {d:'M-12 0H12M0 -12V12', stroke:'#1F2A30', 'stroke-width':3}));
      if (ph[3] === 'delay') badge(g, 'Giữ trong trí nhớ', 'delay trước distractor');
    } else if (id.indexOf('arr') === 0) {
      grid(g); var k = +id.slice(3);
      ctrlHeat(g, k); dots(g, R().dots[k], R().conf[k], false);
      badge(g, 'Mảng chấm ' + (k + 1) + '/3 · ' + tr.load + ' chấm', R().probe_ok ? 'chấm = suy ra từ chỗ 22 trẻ Ctrl cùng nhìn ở trial này'
        : 'chấm suy ra từ Ctrl — trial này suy luận KHÔNG nhất quán với đáp án, chỉ tham khảo');
    } else if (id === 'dist') {
      var d = tr.dist;
      if (d === 4 || d === 5) { grid(g); }
      else { g.appendChild(el('rect', {x:-130, y:-95, width:260, height:190, rx:6, fill: d === 6 ? '#F6E7DD' : '#DCEAE7', stroke:'#9AA4AA'}));
        g.appendChild(el('text', {x:0, y:12, 'text-anchor':'middle', 'font-size':40}, d === 6 ? '☹' : '⛰')); }
      badge(g, 'Distractor: ' + (DIST[d] || d), d === 4 ? 'không có kích thích gây nhiễu' : '500 ms', d === 6 ? '#B5673A' : null);
    } else if (id === 'probe') {
      grid(g); ctrlHeat(g, 3); dots(g, [R().probe], null, true);
      badge(g, 'PROBE · chấm này đã xuất hiện chưa?', 'đáp án đúng: ' + (tr.corr === 1 ? 'CÓ' : 'KHÔNG') +
        ' · Ctrl cùng trial: ' + R().n_right + '/' + R().n_ans + ' trả lời đúng');
    } else if (id === 'fb') {
      badge(g, 'Màn phản hồi', null);
    }
    // bấm nút
    if (tr.press && t >= tr.press[0]) {
      var yes = tr.press[1] === 9, right = (yes ? 1 : 2) === tr.corr;
      var gb = el('g', {}); scr.appendChild(gb);
      gb.appendChild(el('rect', {x:-125, y:125, width:250, height:38, rx:19, fill: right ? '#DDF0E3' : '#FBE3D6'}));
      gb.appendChild(el('text', {x:0, y:150, 'text-anchor':'middle', 'font-size':16, 'font-weight':700, fill: right ? '#23784A' : '#B5541E'},
        'Trẻ bấm ' + (yes ? 'CÓ' : 'KHÔNG') + ' · ' + (right ? 'đúng' : 'sai') + ' · ' + tr.rt + ' ms'));
    } else if (!tr.press && t >= (P[P.length - 1][1])) {
      scr.appendChild(el('text', {x:0, y:150, 'text-anchor':'middle', 'font-size':16, 'font-weight':700, fill:'#4A4F52'}, 'Trẻ KHÔNG bấm nút (bỏ sót)'));
    }
    // bước nhảy dài (E3) hoặc khi bật
    if (focusE === 'E3') tr.jumps.forEach(function(j){ if (j[0] > t) return;
      var long = j[5] > C.jump_p90;
      scr.appendChild(el('line', {x1:j[1], y1:j[2], x2:j[3], y2:j[4], stroke: long ? '#D9822B' : '#9AA4AA',
        'stroke-width': long ? 3 : 1, 'stroke-opacity': long ? .9 : .5})); });
    // gaze
    var i = Math.round((t - T0) / GS), pts = [];
    for (var q = Math.max(0, i - 15); q <= i && q < tr.gx.length; q++) if (tr.gx[q] !== null) pts.push(clampX(tr.gx[q]) + ',' + clampY(tr.gy[q]));
    if (pts.length > 1) scr.appendChild(el('polyline', {points:pts.join(' '), fill:'none', stroke:'#2E6F6B', 'stroke-width':2.5, 'stroke-opacity':.55}));
    if (i < tr.gx.length && tr.gx[i] !== null) {
      var off = Math.abs(tr.gx[i]) > 100 || Math.abs(tr.gy[i]) > 100;
      scr.appendChild(el('circle', {cx:clampX(tr.gx[i]), cy:clampY(tr.gy[i]), r:9, fill:'#2E6F6B', 'fill-opacity':.8, stroke:'#fff', 'stroke-width':2}));
      if (off) scr.appendChild(el('text', {x:-290, y:180, 'text-anchor':'start', 'font-size':13, fill:'#B5673A'}, 'mắt đang ngoài lưới'));
    } else scr.appendChild(el('text', {x:-290, y:180, 'text-anchor':'start', 'font-size':13, fill:'#8A949A'}, 'mất tín hiệu mắt (chớp mắt / ngoài vùng đo)'));
    // mắt + đồng tử
    var pi = Math.round((t - T0) / PS), pv = tr.pup ? tr.pup[Math.min(pi, tr.pup.length - 1)] : null;
    var ge = el('g', {transform:'translate(-245,-145)'}); scr.appendChild(ge);
    ge.appendChild(el('ellipse', {cx:0, cy:0, rx:42, ry:24, fill:'#fff', stroke:'#5B6A72'}));
    ge.appendChild(el('circle', {cx:0, cy:0, r:19, fill:'#7C9AA8'}));
    var pr = pv === null ? 8 : Math.max(4, Math.min(17, 8 * (1 + pv / 40)));
    ge.appendChild(el('circle', {cx:0, cy:0, r:pr, fill:'#111'}));
    ge.appendChild(el('text', {x:0, y:42, 'text-anchor':'middle', 'font-size':12, fill:'#5B6A72'},
      pv === null ? 'đồng tử: —' : 'đồng tử ' + (pv > 0 ? '+' : '') + fmt(pv.toFixed(0)) + '%'));
    document.getElementById('rp-t').textContent = 't = ' + Math.round(t) + ' ms · ' + (ph[3] || '');
  }
  function clampX(x){ return Math.max(-292, Math.min(292, x)); }
  function clampY(y){ return Math.max(-182, Math.min(182, y)); }
  function R(){ return C.trial[cur]; }
  function cellXY(c){ return [-75 + 50 * (c % 4), -75 + 50 * Math.floor(c / 4)]; }
  function ctrlHeat(g, w){
    if (!layer) return; var h = R().heat[w], m = Math.max.apply(null, h) || 1;
    h.forEach(function(v, c){ var p = cellXY(c);
      g.appendChild(el('rect', {x:p[0] - 24, y:p[1] - 24, width:48, height:48, fill:'#2F6690', 'fill-opacity': .32 * v / m})); });
  }
  function dots(g, cs, conf, probe){
    cs.forEach(function(c, i){ var p = cellXY(c);
      g.appendChild(el('circle', {cx:p[0], cy:p[1], r:15, fill: probe ? '#1F2A30' : '#1F2A30',
        'fill-opacity': probe ? .85 : Math.min(.9, .35 + (conf ? conf[i] : .5)), stroke:'#fff', 'stroke-width':1.5})); });
  }

  // ---------------- dòng thời gian + đồng tử
  var X = function(x){ return 30 + (x - T0) / (T1 - T0) * 680; };
  var Y = function(v){ return 128 - (v + 20) / 65 * 100; };
  function drawTL(){
    var tr = T[cur], P = phases(tr);
    while (tl.firstChild) tl.removeChild(tl.firstChild);
    P.forEach(function(p){ if (p[0] === 'gap' || p[0] === 'fix') return;
      var hl = (focusE && E[focusE].focus === 'probe' && p[0] === 'probe') || (focusE === 'E6' && p[0] === 'dist') ||
               (focusE === 'E3' && p[0].indexOf('arr') === 0);
      tl.appendChild(el('rect', {x:X(p[1]), y:4, width:X(p[2]) - X(p[1]), height:146, fill: hl ? '#F6E7DD' : '#EEF2F2', 'fill-opacity': hl ? 1 : .8}));
      tl.appendChild(el('text', {x:(X(p[1]) + X(p[2])) / 2, y:16, 'text-anchor':'middle', 'font-size':11, fill:'#5B6A72'}, p[3])); });
    [-10, 0, 10, 20, 30, 40].forEach(function(v){
      tl.appendChild(el('line', {x1:30, x2:710, y1:Y(v), y2:Y(v), stroke: v === 0 ? '#9AA4AA' : '#E1DCD1', 'stroke-dasharray': v === 0 ? '' : '2 3'}));
      tl.appendChild(el('text', {x:26, y:Y(v) + 4, 'text-anchor':'end', 'font-size':10, fill:'#8A949A'}, v + '%')); });
    var ref = R().pm ? {mean:R().pm, sd:R().ps} : C.pupil[String(tr.load)], up = [], lo = [], mn = [];
    ref.mean.forEach(function(m, k){ var x = X(T0 + k * PS); up.push(x + ',' + Y(m + ref.sd[k])); lo.unshift(x + ',' + Y(m - ref.sd[k])); mn.push(x + ',' + Y(m)); });
    tl.appendChild(el('polygon', {points:up.concat(lo).join(' '), fill:'#2F6690', 'fill-opacity':.14}));
    tl.appendChild(el('polyline', {points:mn.join(' '), fill:'none', stroke:'#2F6690', 'stroke-width':1.5, 'stroke-dasharray':'4 3'}));
    if (tr.pup) { var seg = [], segs = [];
      tr.pup.forEach(function(v, k){ if (v === null) { if (seg.length) segs.push(seg); seg = []; } else seg.push(X(T0 + k * PS) + ',' + Y(Math.max(-20, Math.min(45, v)))); });
      if (seg.length) segs.push(seg);
      segs.forEach(function(s){ tl.appendChild(el('polyline', {points:s.join(' '), fill:'none', stroke:'#B5673A', 'stroke-width':2.2})); }); }
    var probeT = P.filter(function(p){ return p[0] === 'probe'; })[0][1];
    if (R().rt_q) { tl.appendChild(el('rect', {x:X(probeT + R().rt_q[0]), y:22, width:X(probeT + R().rt_q[2]) - X(probeT + R().rt_q[0]), height:128,
        fill:'#2F6690', 'fill-opacity':.13}));
      tl.appendChild(el('text', {x:X(probeT + R().rt_q[2]) + 3, y:146, 'font-size':10, fill:'#2F6690'}, 'Ctrl bấm (25–75%)')); }
    if (tr.press) { tl.appendChild(el('line', {x1:X(tr.press[0]), x2:X(tr.press[0]), y1:22, y2:150, stroke:'#1F2A30', 'stroke-width':1.5}));
      tl.appendChild(el('text', {x:X(tr.press[0]) + 3, y:32, 'font-size':10.5, fill:'#1F2A30'}, 'bấm ' + (tr.press[1] === 9 ? 'CÓ' : 'KHÔNG'))); }
    tl.appendChild(el('line', {id:'rp-ph', x1:X(t), x2:X(t), y1:4, y2:150, stroke:'#C0392B', 'stroke-width':2}));
  }
  tl.addEventListener('mousedown', seek); tl.addEventListener('mousemove', function(e){ if (e.buttons === 1) seek(e); });
  function seek(e){ var r = tl.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * 720;
    t = Math.max(T0, Math.min(T1 - 1, T0 + (x - 30) / 680 * (T1 - T0))); render(); }

  // ---------------- dải toàn phiên
  function drawSession(){
    while (ses.firstChild) ses.removeChild(ses.firstChild);
    var w = 674 / T.length, x0 = 42;
    [['Kết quả', 15], ['RT', 50], ['Đồng tử', 96]].forEach(function(l){ ses.appendChild(el('text', {x:38, y:l[1], 'text-anchor':'end', 'font-size':9.5, fill:'#8A949A'}, l[0])); });
    var rY = function(v){ return 68 - Math.min(v, 1600) / 1600 * 44; }, pY = function(v){ return 114 - (Math.max(-15, Math.min(40, v)) + 15) / 55 * 38; };
    ses.appendChild(el('rect', {x:x0, y:rY(C.rt_q[4]), width:674, height:rY(C.rt_q[0]) - rY(C.rt_q[4]), fill:'#2F6690', 'fill-opacity':.08}));
    ses.appendChild(el('rect', {x:x0, y:pY(C.peak_q[3]), width:674, height:pY(C.peak_q[1]) - pY(C.peak_q[3]), fill:'#2F6690', 'fill-opacity':.12}));
    var marked = {};
    if (focusE) E[focusE].trials.forEach(function(p){ marked[p[0]] = 1; });
    T.forEach(function(tr, k){
      var x = x0 + k * w, col = tr.press === null ? '#4A4F52' : (tr.perf === 1 ? '#2E9E5B' : '#D9822B');
      ses.appendChild(el('rect', {x:x + .3, y:4, width:w - .6, height:14, fill:col}));
      if (tr.rt !== null) ses.appendChild(el('rect', {x:x + .3, y:rY(tr.rt), width:w - .6, height:68 - rY(tr.rt), fill:'#7C8B93'}));
      if (tr.peak !== null) { var y0 = pY(0), y1 = pY(tr.peak);
        ses.appendChild(el('rect', {x:x + .3, y:Math.min(y0, y1), width:w - .6, height:Math.abs(y1 - y0), fill:'#B5673A'})); }
      if (marked[k]) ses.appendChild(el('path', {d:'M' + (x + w / 2) + ' 0l-3 -0 3 4 3 -4z', fill:'#C0392B'}));
      if (k === cur) ses.appendChild(el('rect', {x:x - .5, y:1, width:w + 1, height:116, fill:'none', stroke:'#C0392B', 'stroke-width':1.6}));
      var hit = el('rect', {x:x, y:0, width:w, height:118, fill:'transparent', style:'cursor:pointer'});
      hit.addEventListener('click', function(){ open(k, focusE); }); ses.appendChild(hit);
    });
  }

  function header(){
    var tr = T[cur], st = tr.press === null ? ['om', 'không bấm'] : (tr.perf === 1 ? ['ok', 'đúng'] : ['bad', 'sai']);
    document.getElementById('rp-th').innerHTML = '<b>Trial ' + (cur + 1) + '/' + T.length + '</b><span>tải ' + (tr.load === 2 ? 'cao · 2' : 'thấp · 1') +
      ' chấm/mảng</span><span>distractor: ' + (DIST[tr.dist] || tr.dist) + '</span><span>probe ' + (tr.corr === 1 ? 'CÓ' : 'KHÔNG') +
      ' trong các mảng trước</span><span class="rp-pill ' + st[0] + '">' + st[1] + (tr.rt ? ' · ' + tr.rt + ' ms' : '') + '</span>' +
      '<span>Ctrl cùng trial: <b>' + R().n_right + '/' + R().n_ans + '</b> đúng' + (R().n_resp - R().n_ans ? ', ' + (R().n_resp - R().n_ans) + ' không bấm' : '') +
      (R().rt_q ? ', RT trung vị ' + Math.round(R().rt_q[1]) + ' ms' : '') + '</span>' +
      '<span>gaze hợp lệ ' + Math.round(tr.gaze_ok * 100) + '%</span>';
  }
  function render(){ drawScreen(); var ph = document.getElementById('rp-ph');
    if (ph) { ph.setAttribute('x1', X(t)); ph.setAttribute('x2', X(t)); } }
  function open(k, e){ cur = k; focusE = e || null; t = T0; header(); drawTL(); drawSession(); render();
    document.querySelectorAll('#rp .rp-ev').forEach(function(c){ c.classList.toggle('on', c.dataset.e === focusE); });
    document.querySelectorAll('#rp .rp-chip').forEach(function(c){ c.classList.toggle('on', c.dataset.e === focusE); }); }

  function tick(ts){ if (!playing) return; if (last !== null) t += (ts - last) * speed; last = ts;
    if (t >= T1 - 1) { t = T1 - 1; playing = false; btn.textContent = '▶ Phát'; }
    render(); if (playing) requestAnimationFrame(tick); }
  var btn = document.getElementById('rp-play');
  btn.addEventListener('click', function(e){ e.stopPropagation(); playing = !playing; last = null;
    if (playing && t >= T1 - 1) t = T0; btn.textContent = playing ? '❚❚ Dừng' : '▶ Phát'; if (playing) requestAnimationFrame(tick); });
  var lb = document.getElementById('rp-layer');
  lb.addEventListener('click', function(){ layer = !layer; lb.classList.toggle('on', layer); render(); });
  document.querySelectorAll('#rp .rp-ctl [data-v]').forEach(function(b){ b.addEventListener('click', function(){
    speed = +b.dataset.v; document.querySelectorAll('#rp .rp-ctl [data-v]').forEach(function(o){ o.classList.toggle('on', o === b); }); }); });
  document.querySelectorAll('#rp .rp-btns button').forEach(function(b){ b.addEventListener('click', function(){
    open(+b.dataset.k, b.dataset.e); playing = true; last = null; btn.textContent = '❚❚ Dừng'; requestAnimationFrame(tick); }); });
  document.querySelectorAll('#rp .rp-evh').forEach(function(h){ h.addEventListener('click', function(){
    var e = h.parentNode.dataset.e; open(E[e].trials.length ? E[e].trials[0][0] : cur, e); }); });
  document.querySelectorAll('#rp .rp-chip').forEach(function(c){ c.addEventListener('click', function(){
    var e = c.dataset.e; open(E[e].trials.length ? E[e].trials[0][0] : cur, e);
    var card = document.querySelector('#rp .rp-ev[data-e="' + e + '"]'); if (card) card.scrollIntoView({block:'nearest', behavior:'smooth'}); }); });

  var first = E.E2.trials.length ? E.E2.trials[0][0] : 0;
  open(first, 'E2');
})();
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=1)
    args = ap.parse_args()
    block = build(args.index)
    deck = DECK.read_text()
    if "<!-- REPLAY:BEGIN -->" in deck:
        deck = re.sub(r"<!-- REPLAY:BEGIN -->.*?<!-- REPLAY:END -->", lambda m: block, deck, flags=re.S)
    else:
        deck = deck.replace("<!-- AUDIT:END -->", "<!-- AUDIT:END -->\n\n" + block, 1)
    DECK.write_text(renumber(deck))
    print("ok", DECK, f"{len(block) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
