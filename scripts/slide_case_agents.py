"""Sinh slide "product tĩnh ↔ giải thích của 3 Specialist agent" cho một trẻ.

Cùng product với slide_case_static.py (cùng trẻ, cùng trial, cùng chuẩn 22 Ctrl), nhưng vế phải không phải
báo cáo cho bác sĩ mà là giải thích gốc của từng Specialist: top bằng chứng SHAP và localized findings.
Mỗi dòng là một khẳng định của agent (bất thường / bình thường so với Ctrl); đem đối chiếu với chỉ số
phần mềm đo trực tiếp trên product:
  xanh = khớp (agent nói bất thường và product thấy bất thường, hoặc cả hai đều bình thường)
  đỏ   = lệch (agent nói bất thường mà product bình thường, hoặc ngược lại)
  xám  = đặc trưng không có chỗ tương ứng trên product (chỉ kiểm được bằng thống kê)

Ghi giữa marker AGENTX:BEGIN / AGENTX:END, ngay sau STATIC:END. Id neo trên product đổi tiền tố
st_ → sa_ để không trùng với slide product kia (đường nối tra theo document.getElementById).

    .venv/bin/python scripts/slide_case_agents.py --index 2 --trial 47 [--run outputs/exp_mas_trace/nemotron35_choi_shape]
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.make_slides_audit import renumber  # noqa: E402
from scripts.slide_case_replay import METRICS, fmtv, vn, zone  # noqa: E402
from scripts.slide_case_static import (AMBER, DATA, DECK, DIST, GREEN, GREY, RED, gauges,  # noqa: E402
                                       product_svg)

AGENT_VN = {"Pupillometry": "Đồng tử", "Oculomotor": "Ánh nhìn (Lévy)", "Behavioral": "Hành vi"}
# đặc trưng / metric của agent -> (neo trên product, chỉ số phần mềm để kiểm, nhãn chỗ nối); khớp theo tiền tố, thứ tự quan trọng
ANCHOR = [
    (("behav_dprime_load_high", "behav_accuracy_load_high"), ("sa_probe", ("acc_high", "dprime"), "khung Probe")),
    (("behav_dprime", "behav_accuracy"), ("sa_probe", ("dprime", "fa"), "khung Probe")),
    (("behav_rt", "behav_correct"), ("sa_rtrow", ("rt_cv",), "hàng RT")),
    (("behav_lapse_rate", "behav_omission"), ("sa_omit", ("omission",), "cụm bỏ sót")),
    (("pupil_tepr_probe_cv", "pupil_peak_probe_cv", "pupil_slope_probe_cv", "pupil_peak_probe_skew",
      "pupil_tepr_probe_skew"), ("sa_peakrow", ("pupil_peak_iqr",), "hàng đồng tử")),
    (("pupil_tepr_probe", "pupil_tepr_peak"), ("sa_pupil_probe", ("pupil_peak",), "đồng tử pha probe")),
    (("gaze_levy_alpha_pdf",), ("sa_arr2", ("long_jump",), "khung mảng chấm")),
]
COND_VN = {"overall": "toàn phiên", "load_high": "tải cao", "load_low": "tải thấp",
           "distractor_emotional": "nhiễu cảm xúc", "distractor_neutral": "nhiễu trung tính"}
PHASE_VN = {"probe": "pha probe", "encoding": "pha ghi nhớ", "distractor": "pha nhiễu", "whole_trial": "cả trial",
            "feedback": "pha phản hồi", "maintenance": "pha duy trì"}
SHAPE_VN = {"rise": "độ dốc giãn", "wiggle": "độ gợn sóng", "peak": "đỉnh giãn", "latency": "độ trễ đỉnh"}
RUN = "outputs/exp_mas_trace/nemotron35_choi_shape"   # baseline hiện tại: Gaze = Lévy + tuổi, Pupil = đặc trưng + mạng chuỗi


def anchor_of(feature):
    return next((m for prefixes, m in ANCHOR if feature.startswith(prefixes)), None)


def claim_vn(e):
    d = e.get("data_deviation")
    return {"higher": "CAO hơn Ctrl", "lower": "THẤP hơn Ctrl"}.get(d, "trong khoảng Ctrl")


def rows(case, child, ctrl):
    cl = child["clinical"]
    ref = {k: np.array([c[k] for c in ctrl["clinical"]], float) for k, *_ in METRICS}
    side = {m[0]: m[3] for m in METRICS}
    names = {m[0]: (m[1], m[2]) for m in METRICS}

    def fact(k):
        z, below, n = zone(cl[k], ref[k], side[k])
        rel = f"thấp hơn {n - below}/{n}" if side[k] == "low" else f"cao hơn {below}/{n}"
        return z in ("Bất thường", "Theo dõi"), f"{names[k][0].lower()} {fmtv(cl[k], names[k][1])} ({rel} Ctrl)"

    blocks, tally = [], {GREEN: 0, AMBER: 0, RED: 0, GREY: 0}
    for r in case["specialist_reports"]:
        # gộp theo đặc trưng: cùng một đặc trưng vừa ở top SHAP vừa ở localized findings -> một dòng
        items = {}
        for e in r["top_evidence"]:
            items.setdefault(e["feature"], {"e": e, "kinds": []})["kinds"].append(f"SHAP {e['shap_value']:+.3f}")
        for e in r["localized_findings"]:
            it = items.setdefault(e["metric"], {"e": e, "kinds": []})
            it["kinds"].append(f"khu trú: {COND_VN.get(e['condition'], e['condition'])}, {PHASE_VN.get(e['phase'], e['phase'])}")
            if e.get("note"):
                it["e"] = {**it["e"], "note": e["note"]}   # câu khu trú mô tả rõ hơn tên đặc trưng
        out = []
        for feat, it in items.items():
            e = it["e"]
            says_bad = e.get("data_deviation") in ("higher", "lower")
            m = anchor_of(feat)
            if not m:
                col, v, see, tag = GREY, "Không có trên product", "", ""
            else:
                anchor, keys, lab = m
                fs = [fact(k) for k in keys]
                seen = any(b for b, _ in fs)
                col = GREEN if seen == says_bad else RED
                v = ("Khớp" if seen == says_bad else "Lệch") + (" · thấy bất thường" if seen else " · product bình thường")
                see = f'<div class="ax-s">Product: {"; ".join(t for _, t in fs)}.</div>'
                tag = f'<span class="ax-to" data-to="{anchor}" data-c="{col}" style="border-color:{col};color:{col}">◂ {lab}</span>'
            tally[col] += 1
            note = e.get("note") or feat
            note = "" if note == feat else f" — {html.escape(note)}"
            rank = re.sub(r"higher than (\d+)/(\d+) control children", r"cao hơn \1/\2 Ctrl", e.get("ctrl_rank", ""))
            out.append(f'<div class="ax-row" style="border-left-color:{col}"><div class="ax-h">{tag}'
                       f'<code>{html.escape(feat)}</code><span class="ax-m">{html.escape(" · ".join(it["kinds"]))}</span>'
                       f'<b class="ax-v" style="background:{col}">{v}</b></div>'
                       f'<div class="ax-q">Agent: {claim_vn(e)} ({html.escape(rank)}){note}</div>{see}</div>')
        lvl = r["predicted_label"].replace("_", " ")
        blocks.append(f'<div class="ax-ag"><div class="ax-agh"><b>{AGENT_VN.get(r["agent_name"], r["agent_name"])}</b>'
                      f'<span>{r["agent_name"]} · {lvl} · điểm {vn(r["risk_score"], 2)} · bách phân vị {vn(100 * r["cohort_percentile"], 0)}</span></div>'
                      + "".join(out) + seq_rows(r, tally) + "</div>")
    return "".join(blocks), tally


def seq_rows(r, tally):
    """Pha mà mạng chuỗi đồng tử (Choi) dựa vào nhiều nhất, kèm hình dạng sóng giải thích pha đó."""
    out = []
    for ph in r.get("seq_net_phases") or []:
        col = GREY
        tally[col] += 1
        shape = SHAPE_VN.get(ph["shape_feature"], ph["shape_feature"])
        rank = re.sub(r"higher than (\d+) of (\d+) control children", r"cao hơn \1/\2 Ctrl", ph.get("shape_rank", ""))
        out.append(f'<div class="ax-row" style="border-left-color:{col}"><div class="ax-h">'
                   f'<code>mạng chuỗi · {PHASE_VN.get(ph["phase"], ph["phase"])}</code>'
                   f'<span class="ax-m">đóng góp {vn(100 * ph["share"], 0)}% · {"đẩy rủi ro lên" if ph["raises_risk"] else "kéo rủi ro xuống"}</span>'
                   f'<b class="ax-v" style="background:{col}">Không có trên product</b></div>'
                   f'<div class="ax-q">Agent: sóng đồng tử ở {PHASE_VN.get(ph["phase"], ph["phase"])} có {shape} '
                   f'{"CAO" if ph["shape_higher"] else "THẤP"} hơn Ctrl ({html.escape(rank)})</div></div>')
    return "".join(out)


def build(index, trial_no, run):
    child = json.loads((DATA / f"session_{index:02d}.json").read_text())
    ctrl = json.loads((DATA / "ctrl_ref.json").read_text())
    case = json.loads((Path(run) / "cases.json").read_text())[f"{child['subject']:02d}"]
    sm = json.loads((Path(run) / "summary.json").read_text())
    import pandas as pd
    from sklearn.metrics import f1_score, roc_auc_score
    d = pd.read_csv(Path(run) / "summary.csv")
    perf = (f"seed {sm['seed']}: acc {vn(sm['accuracy'], 2)} · "
            f"F1 {vn(f1_score(d.label, d.pred), 2)} · AUC {vn(roc_auc_score(d.label, d.weighted_risk), 2)}")
    tr = child["trials"][trial_no - 1]
    R = ctrl["trial"][tr["k"]]
    svg, _, _ = product_svg(tr, R, ctrl, child)
    svg = svg.replace('id="st_', 'id="sa_')
    gz = gauges(child, ctrl).replace('id="st_', 'id="sa_')
    body, n = rows(case, child, ctrl)
    bf = case["board_final"]
    return f'''<!-- AGENTX:BEGIN -->
<section class="slide">
<style>
  .ax{{display:grid;grid-template-columns:minmax(0,1.32fr) minmax(0,1fr);gap:46px;align-items:start}}
  .ax-right{{display:flex;flex-direction:column;gap:4px}}
  .ax-ag{{background:#fff;border:1px solid var(--line);border-radius:8px;padding:3px 8px;display:flex;flex-direction:column;gap:1px}}
  .ax-agh{{display:flex;gap:8px;align-items:baseline;font-size:12.5px}} .ax-agh span{{color:var(--muted);font-size:11px}}
  .ax-row{{border-left:3px solid;padding:0 0 1px 7px}}
  .ax-h{{display:flex;flex-wrap:wrap;gap:3px 6px;align-items:center;font-size:10.5px}}
  .ax-h code{{font-size:10.5px;color:var(--ink)}}
  .ax-k{{background:#EEF2F4;color:#3E4C54;border-radius:8px;padding:0 5px;font-size:10px}}
  .ax-to{{font-size:10px;border:1px solid;border-radius:9px;padding:0 6px;background:#fff;white-space:nowrap}}
  .ax-v{{margin-left:auto;color:#fff;font-size:10px;padding:1px 7px;border-radius:9px;font-weight:600}}
  .ax-q{{font-size:10.5px;line-height:1.2;color:var(--ink)}} .ax-m{{color:var(--muted);font-size:10px}}
  .ax-s{{font-size:10px;color:var(--muted);line-height:1.2}}
  .ax-sum{{font-size:12px;color:var(--muted);line-height:1.4}} .ax-sum b{{color:var(--ink)}}
  /* khung product dùng chung với slide_case_static.py — slide này phải tự mang CSS (slide kia không còn trong deck) */
  .sx-app{{background:#fff;border:1px solid #C9D3DA;border-radius:10px;overflow:hidden;box-shadow:0 4px 18px rgba(31,42,48,.08)}}
  .sx-bar{{background:#1F2A30;color:#C9D3DA;font-size:12px;padding:6px 10px}} .sx-bar b{{color:#F6E7DD}}
  .sx-pat{{background:#EEF2F4;border-bottom:1px solid #D7DEE2;padding:5px 12px;font-size:12px;display:flex;flex-wrap:wrap;gap:3px 14px;color:#3E4C54}}
  .sx-body{{padding:8px 12px 10px}}
  .sx-gs{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px 10px;margin-top:6px}}
  .sx-g{{font-size:11px;line-height:1.25}} .sx-gn{{color:var(--muted)}} .sx-gv{{font-weight:700;font-size:13px}}
  .sx-g svg{{width:100%!important;height:auto!important;max-width:160px}} .sx-gz{{font-weight:700;font-size:10.5px}}
  .sx-gz small{{font-weight:400;color:var(--muted)}}
</style>
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Giải thích của từng Specialist agent đối chiếu với product dựng lại từ dữ liệu gốc</span></p>
  <div class="vx ax"><svg class="links"></svg>
    <div class="sx-app">
      <div class="sx-bar">Đánh giá trí nhớ làm việc thị giác–không gian (Sternberg) · <b>bản mô phỏng tĩnh</b> dựng từ dataset gốc</div>
      <div class="sx-pat"><b>Trẻ #{child["subject"]}</b><span>{child["age"]:.0f} tuổi · phiên không dùng thuốc</span>
        <span>trial {trial_no}/{len(child["trials"])} · {"bài khó (6 chấm)" if tr["load"] == 2 else "bài dễ (3 chấm)"} · nhiễu: {DIST[tr["dist"]]}</span>
        <span>nền xanh = <b>chỗ 22 trẻ Ctrl nhìn, cùng trial</b> · <b style="color:#2E6F6B">● mắt trẻ</b>: vòng = 1 lần dừng mắt, số = thứ tự</span></div>
      <div class="sx-body">
        {svg}
        <div class="sx-gs">{gz}</div>
      </div>
    </div>
    <div class="ax-right">
      <div class="ax-sum">Hệ kết luận <b style="color:var(--warm)">{bf["final_risk_level"].replace("_", " ").upper()}</b>
        (nhãn thật {child["group"]}; hệ baseline {perf}). Mỗi dòng = một khẳng định gốc của Specialist, so với chỉ số đo trên product: <b style="color:{GREEN}">{n[GREEN]} khớp</b> ·
        <b style="color:{RED}">{n[RED]} lệch</b> · <b style="color:{GREY}">{n[GREY]} không có trên product</b>.</div>
      {body}
    </div>
  </div>
  <div class="foot"><span>Product: dữ liệu gốc EyeLink 1 kHz, chuẩn 22 Ctrl · “bất thường” = vùng Bất thường/Theo dõi ·
    {run}/cases.json · scripts/slide_case_agents.py</span><span>0 / 0</span></div>
</section>
<!-- AGENTX:END -->'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=2)
    ap.add_argument("--trial", type=int, default=47)
    ap.add_argument("--run", default=RUN, help="thư mục lượt chạy MAS có cases.json + summary.json")
    args = ap.parse_args()
    block = build(args.index, args.trial, args.run)
    deck = DECK.read_text()
    if "<!-- AGENTX:BEGIN -->" in deck:
        deck = re.sub(r"<!-- AGENTX:BEGIN -->.*?<!-- AGENTX:END -->", lambda m: block, deck, flags=re.S)
    else:
        assert "<!-- STATIC:END -->" in deck, "chưa có slide product (chạy slide_case_static.py trước)"
        deck = deck.replace("<!-- STATIC:END -->", "<!-- STATIC:END -->\n\n" + block, 1)
    DECK.write_text(renumber(deck))
    print("ok", DECK, f"{len(block) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
