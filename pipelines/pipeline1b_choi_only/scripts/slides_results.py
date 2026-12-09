"""
Bốn slide kết quả theo định dạng slide 14-17 của bài MacDys (Duc Duy Le, Final Project):

  14 -> slide_results_seed   bảng ID / Phương pháp / Kênh / Accuracy / F1 / AUC, một seed
  15 -> slide_results_cv     cùng bảng, trung bình ± SD qua nhiều seed (cross-validation)
  16 -> slide_compare        toàn văn hai báo cáo đặt cạnh nhau, dấu ✓ / ✗ theo nhãn thật
  17 -> slide_viz_vs_text    visualize dữ liệu gốc bên trái, báo cáo bên phải, đường nối
                             từ vị trí của trẻ trên biểu đồ tới đúng cụm từ trong báo cáo;
                             màu đường theo kết quả đối chiếu (khớp / sai)

Được gọi từ scripts/make_slides_audit.py. Số liệu bảng: scripts/results_table.py.
"""

from __future__ import annotations

import html as H
import json
import os
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from agents.specialist import FEATURE_NOTES, Z_NORM, z_of
from scripts.viz_agent_vs_data import FEAT_RE, STATUS_COLOR

RESULTS = Path("outputs/exp_mas_trace_macdys/results_table.json")
RISK = {"high_risk": "nguy cơ cao", "low_risk": "nguy cơ thấp"}
MODEL_ROWS = [("MAS + Nemotron-3-Super-120B-A12B", "MAS + Nemotron 3 Super 120B A12B"),
              ("MAS + gpt-oss-120b", "MAS + gpt-oss-120b"),
              ("MAS + GLM-5.3", "MAS + GLM 5.3")]

# Baseline từ các bài dùng TRỰC TIẾP cùng bộ dữ liệu figshare (Rojas-Líbano et al. 2019, doi:10.6084/m9.figshare.7218725)
# — TRÍCH, KHÔNG chạy lại. None = bài không báo cáo. Mỗi bài một giao thức / n khác nhau (xem PAPER_NOTE):
#  * Das, W. & Khanna, S. (2021) Sci Rep 11:16370, doi:10.1038/s41598-021-95673-5 — Bảng kết quả (mean ± std);
#    50 trẻ, chỉ kênh pupil, nested 10-fold CV lặp 30–50 lần, không báo cáo F1.
#  * Vimalajeewa, D. et al. (2022) Sci Rep 12:21928, doi:10.1038/s41598-022-26077-2 — Table 1 (SVM, self-similarity
#    wavelet): acc 84,30%, sens 0,97, spec 0,72; 50 trẻ, chia ngẫu nhiên 67/33 (1 lần), ngưỡng Youden, không báo AUC/F1.
#  * Choi, S., Jang, Y. & Kim, H. (2023) Int J Artif Intell Tools 32(6):2350020, doi:10.1142/S0218213023500203 —
#    abstract: AUC 0,863; 50 trẻ, MỖI TRIAL là một mẫu độc lập (cấp trial, không phải cấp trẻ), không rõ acc/F1 ở abstract.
#  * Sharma, S. et al. (2025) Comput Biol Med 196:110878, doi:10.1016/j.compbiomed.2025.110878 — abstract:
#    pupil 84,4% / AUROC 88,6%; pupil + task + RT 88,9% / AUROC 90,8% (sens 97,8%, spec 82,2%); 49 trẻ.
# Mỗi bài MỘT dòng = kết quả nổi bật bài tự nêu (abstract / bảng chính).
PAPER_BASELINE = [
    ("Das &amp; Khanna (2021) — SVM", "Pupillometry", 0.762, None, 0.856),
    ("Vimalajeewa et al. (2022) — SVM wavelet", "Pupillometry", 0.843, None, None),
    ("Choi et al. (2023) — DL impute + dự đoán", "Pupillometry", None, None, 0.863),
    ("Sharma et al. (2025) — pupil + task + RT", "Pupil + Behavioral", 0.889, None, 0.908),
]
PAPER_CITE = ("Das &amp; Khanna 2021 (Sci Rep 11:16370) · Vimalajeewa et al. 2022 (Sci Rep 12:21928) · "
              "Choi et al. 2023 (IJAIT 32(6)) · Sharma et al. 2025 (CBM 196:110878)")
PAPER_NOTE = ("Dòng xám: số trích từ các bài dùng trực tiếp cùng bộ dữ liệu figshare, không chạy lại, mỗi bài một giao thức "
              "nên chỉ để tham khảo, không so tuyệt đối · Das &amp; Khanna: 50 trẻ, nested 10-fold CV lặp 30–50 lần · "
              "Vimalajeewa: 50 trẻ, một lần chia ngẫu nhiên 67/33 · Choi: đánh giá cấp trial (mỗi trial một mẫu), không phải cấp trẻ · "
              "Sharma: 49 trẻ (21 Ctrl / 28 ADHD), số lấy từ abstract · — = bài không báo cáo.")



# file đặc trưng của lượt đang trình bày (hệ Lévy: data/processed/features_v2.csv + MASADHD_GAZE=levy)
FEATURES = os.environ.get("MASADHD_FEATURES", "data/processed/features.csv")
SEED = os.environ.get("MASADHD_SLIDE_SEED", "40")

def _nv(x) -> str:
    return "—" if x is None else n4(x)


def _paper_rows(note: str = "") -> str:
    return "".join(
        f'<tr class="pend" style="font-style:normal"><td class="id">—</td><td>{name}{note}</td><td>{ch}</td>'
        f'<td class="n">{_nv(acc)}</td><td class="n">{_nv(f1)}</td><td class="n">{_nv(auc)}</td></tr>'
        for name, ch, acc, f1, auc in PAPER_BASELINE)


CHANNEL_ROWS = [("RF · Pupillometry", "Pupillometry"), ("RF · Oculomotor", "Oculomotor"),
                ("RF · Behavioral", "Behavioral"), ("RF · 3 kênh (sum rule)", "3 kênh")]

CSS = """
  /* ---------- slide kết quả kiểu MacDys (slide 14-17) ---------- */
  .sub-h{font-size:clamp(17px,1.8vw,22px);font-weight:700;color:var(--teal);margin:0}
  .sub-h span{font-weight:400;color:var(--ink);font-size:.8em}
  table.acad{border-collapse:collapse;width:100%;font-family:Georgia,"Times New Roman",serif;
    font-size:clamp(14px,1.3vw,18px);background:var(--card)}
  table.acad th,table.acad td{border:1px solid #5B6A72;padding:7px 12px;text-align:left}
  table.acad th{font-weight:700;background:var(--card)}
  table.acad td.n,table.acad th.n{text-align:right;font-variant-numeric:tabular-nums}
  table.acad td.id,table.acad th.id{text-align:center;width:44px}
  table.acad tr.pend td{color:#8A949A;font-style:italic}
  table.acad td b{font-weight:700}
  .cap{text-align:center;font-weight:700;font-size:clamp(12px,1.05vw,15px);margin:2px 0 0}
  .cols{display:grid;grid-template-columns:1fr 1px 1fr;gap:18px;align-items:start}
  .cols>.sep{background:#1F2A30;align-self:stretch}
  .rep h3{text-align:center;margin:0 0 6px;display:flex;justify-content:center;gap:8px;align-items:center}
  .rep p{font-size:clamp(11.5px,.95vw,13.5px);line-height:1.42;color:var(--ink);margin:0 0 3px}
  .rep p b{font-weight:700}
  .ico{display:inline-block;width:22px;height:22px;flex:0 0 22px}
  .crit{font-size:clamp(11px,.9vw,13px);color:var(--muted);border:1px dashed var(--line);border-radius:8px;padding:6px 10px}
  .vx{position:relative}
  .vx svg.links{position:absolute;left:0;top:0;pointer-events:none;overflow:visible;z-index:3}
  .vx .chart{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 8px;margin:0 0 8px}
  .vx .chart .t{font-size:12px;margin:0 0 2px}.vx .chart .t span{color:var(--muted)}
  table.claims{border-collapse:collapse;width:100%;font-size:clamp(12px,1vw,14px);background:var(--card)}
  table.claims th,table.claims td{border:1px solid #CFC9BC;padding:6px 9px;vertical-align:top;text-align:left}
  table.claims th{background:#EDEAE2}
  table.claims td.cq{width:36%;color:var(--ink);line-height:1.45}
  table.claims td.ce{width:44%} table.claims td.cv{width:20%;text-align:center}
  table.claims .vi{font-size:26px;line-height:1.1}
  table.claims .cl{font-size:11.5px;color:var(--ink);margin:0 0 1px}
  .mut{color:var(--muted)}
  .vx .zrow{display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:12px;margin:2px 0 0}
  .vx .zc{border:1.5px solid var(--line);border-radius:6px;padding:0 7px;background:var(--bg)}
  .vx .zq{background:#FFF3C4;padding:0 2px;border-radius:3px}
  svg.stripx .zt{font-size:9.5px;fill:#6E8FA8} svg.stripx .ctl{font-size:10px;fill:#2F6690;font-weight:700} svg.stripx .kidt{font-size:11px;fill:#1F2A30;font-weight:700}
  .vx .hl{border-bottom:2px solid;font-family:ui-monospace,Menlo,monospace;font-size:.92em}
  svg.stripx{width:100%;display:block} svg.stripx text{font-size:10px;fill:#5B6A72}
  svg.stripx .c{fill:#6E8FA8} svg.stripx .a{fill:#C0562F} svg.stripx .box{fill-opacity:.16}
  svg.stripx .dot{fill-opacity:.75} svg.stripx .med{stroke:#1F2A30;stroke-width:1.3}
  svg.stripx .kid{stroke:#1F2A30;stroke-width:2.2} svg.stripx .ax{stroke:#CFC9BC}
"""

# vẽ lại đường nối khi đổi slide / đổi kích thước (vị trí phụ thuộc bố cục thật)
JS = """
<script>
(function(){
  function draw(){
    document.querySelectorAll('.vx').forEach(function(box){
      var svg = box.querySelector('svg.links'); if (!svg) return;
      var R = box.getBoundingClientRect(), out = '';
      svg.setAttribute('width', R.width); svg.setAttribute('height', R.height);
      box.querySelectorAll('[data-to]').forEach(function(sp){
        var a = document.getElementById(sp.dataset.to); if (!a) return;
        var ra = a.getBoundingClientRect(), rs = sp.getBoundingClientRect();
        if (!rs.width) return;
        var x1 = ra.left + ra.width / 2 - R.left, y1 = ra.top + ra.height / 2 - R.top;
        var x2 = rs.left - R.left - 2, y2 = rs.top + rs.height / 2 - R.top;
        out += '<line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '" stroke="' + sp.dataset.c +
               '" stroke-width="1.3" stroke-opacity=".85"/>';
      });
      svg.innerHTML = out;
    });
  }
  window.addEventListener('load', draw); window.addEventListener('resize', draw);
  document.addEventListener('click', function(){ setTimeout(draw, 450); });
  document.addEventListener('keydown', function(){ setTimeout(draw, 450); });
  var tr = document.getElementById('track'); if (tr) tr.addEventListener('transitionend', draw);
  document.querySelectorAll('.slide').forEach(function(s){ s.addEventListener('scroll', draw, {passive:true}); });
  setTimeout(draw, 300);
})();
</script>
"""

OK_ICON = ('<svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10.5" fill="none" stroke="#2E9E5B" '
           'stroke-width="2"/><path d="M7 12.5l3.2 3.2L17.5 8.5" fill="none" stroke="#2E9E5B" stroke-width="2.4" '
           'stroke-linecap="round"/></svg>')
BAD_ICON = ('<svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="12" r="11" fill="#E03C31"/><path d="M8 8l8 8M16 8'
            'l-8 8" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/></svg>')
n4 = lambda x: f"{x:.4f}".replace(".", ",")  # noqa: E731


def _load_results():
    return json.loads(RESULTS.read_text())


def _foot(text):
    return f'<div class="foot"><span>{text}</span><span>0 / 0</span></div>'


def slide_results_seed(seed: int = 40) -> str:
    R = _load_results()["per_seed"][str(seed)]
    rows, i = [], 0
    for key, task in CHANNEL_ROWS:
        i += 1
        m = R[key]
        rows.append(f'<tr><td class="id">{i}</td><td>RandomForest</td><td>{task}</td>'
                    f'<td class="n">{n4(m["acc"])}</td><td class="n">{n4(m["f1"])}</td><td class="n">{n4(m["auc"])}</td></tr>')
    notes = []
    for key, name in MODEL_ROWS:
        i += 1
        if key in R:
            m = R[key]
            rows.append(f'<tr><td class="id">{i}</td><td>{name}</td><td>3 kênh</td>'
                        f'<td class="n">{n4(m["acc"])}</td><td class="n">{n4(m["f1"])}</td><td class="n">{n4(m["auc"])}</td></tr>')
            if m.get("fallback"):
                notes.append(f"{name}: {m['fallback']} ca LLM không trả lời, tính bằng báo cáo thuần luật")
        else:
            rows.append(f'<tr class="pend"><td class="id">{i}</td><td>{name}</td><td>3 kênh</td>'
                        f'<td class="n" colspan="3">đang chạy lại theo workflow hiện tại</td></tr>')
    return f"""
<section class="slide">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả</p>
  <style>.acad.tight td,.acad.tight th{{padding:4px 10px;font-size:clamp(13px,1.15vw,16px)}}.tight-notes p.sub{{font-size:13px;line-height:1.38;margin:4px 0}}.tight-notes p.cap{{margin:6px 0 4px}}</style>
  <table class="acad tight">
    <thead><tr><th class="id">ID</th><th>Phương pháp</th><th>Kênh</th><th class="n">Accuracy</th>
      <th class="n">F1-Score</th><th class="n">AUC</th></tr></thead>
    <tbody>{_paper_rows()}{"".join(rows)}</tbody>
  </table>
  <div class="tight-notes">
  <p class="cap">Kết quả seed {seed} · 5-fold cross-validation theo Subject · 50 trẻ</p>
  <p class="sub">{PAPER_NOTE} AUC SVM của Das &amp; Khanna (0,856) cao hơn RF Pupillometry của hệ ({n4(R["RF · Pupillometry"]["auc"])})
     và nhỉnh hơn RF 3 kênh ({n4(R["RF · 3 kênh (sum rule)"]["auc"])}); accuracy RF 3 kênh ({n4(R["RF · 3 kênh (sum rule)"]["acc"])})
     cao hơn Das &amp; Khanna (0,762); Vimalajeewa và Sharma báo cáo accuracy 0,843 và 0,889 nhưng với giao thức khác
     (một lần chia 67/33; 49 trẻ, thêm task + RT), và Choi đánh giá cấp trial nên AUC 0,863 không cùng thang cấp trẻ.</p>
  <p class="sub">MAS (workflow hiện tại): Board-LLM chốt nhãn, Critic review và phản hồi có thể đổi kết luận (cách giao tiếp của
     MacDys) · evidence có chiều ADHD (fold train) · Critic kiểm chiều suy luận · phần giải thích nêu đủ bằng chứng mạnh (khoá nhãn).
     AUC của dòng MAS tính trên điểm hợp nhất của luật — LLM chỉ chốt nhãn, không sinh điểm liên tục.
     {"· ".join(notes)}</p>
  </div>
  {_foot("scripts/results_table.py · outputs/exp_mas_trace_macdys/results_table.json · baseline: " + PAPER_CITE)}
</section>"""


def slide_results_cv() -> str:
    D = _load_results()
    M, seeds = D["mean"], D["seeds"]
    cell = lambda m, k: f'{n4(m[k]["mean"])} <span style="color:var(--muted);font-size:.8em">± {n4(m[k]["sd"])}</span>'  # noqa: E731
    rows, i = [], 0
    for key, task in CHANNEL_ROWS:
        i += 1
        rows.append(f'<tr><td class="id">{i}</td><td>RandomForest</td><td>{task}</td>'
                    + "".join(f'<td class="n">{cell(M[key], k)}</td>' for k in ("acc", "f1", "auc")) + '</tr>')
    fb = []
    partial = False
    for key, name in MODEL_ROWS:
        i += 1
        have = [sd for sd in seeds if key in D["per_seed"][str(sd)]]
        if not have:
            rows.append(f'<tr class="pend"><td class="id">{i}</td><td>{name}</td><td>3 kênh</td>'
                        f'<td class="n" colspan="3">chưa có seed nào</td></tr>')
            continue
        vals = {k: [D["per_seed"][str(sd)][key][k] for sd in have] for k in ("acc", "f1", "auc")}
        def c(k):
            v = vals[k]
            sd_txt = n4(float(np.std(v, ddof=1))) if len(v) > 1 else "—"
            return f'{n4(float(np.mean(v)))} <span style="color:var(--muted);font-size:.8em">± {sd_txt}</span>'
        note = "" if len(have) == len(seeds) else "<sup>*</sup>"
        partial |= len(have) < len(seeds)
        rows.append(f'<tr><td class="id">{i}</td><td>{name}{note}</td><td>3 kênh</td>'
                    + "".join(f'<td class="n">{c(k)}</td>' for k in ("acc", "f1", "auc")) + '</tr>')
        if key == MODEL_ROWS[0][0]:
            fb = [D["per_seed"][str(sd)][key].get("fallback", 0) for sd in have]
    per = " · ".join(f"seed {s}: MAS {n4(D['per_seed'][str(s)][MODEL_ROWS[0][0]]['acc'])} / luật "
                     f"{n4(D['per_seed'][str(s)]['RF · 3 kênh (sum rule)']['acc'])}"
                     for s in seeds if MODEL_ROWS[0][0] in D["per_seed"][str(s)])
    return f"""
<section class="slide alt">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả</p>
  <table class="acad">
    <thead><tr><th class="id">ID</th><th>Phương pháp</th><th>Kênh</th><th class="n">Accuracy</th>
      <th class="n">F1-Score</th><th class="n">AUC</th></tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
  <p class="cap">Kết quả Cross-validation · trung bình ± SD qua {len(seeds)} seed ({seeds[0]}–{seeds[-1]}) × 5 fold theo Subject</p>
  {'<p class="sub"><sup>*</sup> Tạm thời: mới có seed ' + ", ".join(sorted({str(x) for k, _ in MODEL_ROWS for x in seeds if k in D["per_seed"][str(x)] and len([y for y in seeds if k in D["per_seed"][str(y)]]) < len(seeds)})) + ' — đang chạy các seed còn lại (giới hạn API của Groq / NVIDIA).</p>' if partial else ''}
  <p class="sub">Từng seed — {per}. Ca LLM không trả lời theo seed: {", ".join(map(str, fb)) or "—"} (tính bằng báo cáo
     thuần luật). Mỗi seed là một cách xáo 50 trẻ vào 5 bucket, không phải dữ liệu khác.</p>
  {_foot("scripts/results_table.py · MAS: outputs/exp_mas_trace_macdys/nemotron{,_s41,_s42}")}
</section>"""


def slide_results_holdout() -> str:
    Hd = _load_results()["holdout"]
    R = Hd["methods"]
    rows, i = [], 0
    for key, task in CHANNEL_ROWS:
        i += 1
        m = R[key]
        rows.append(f'<tr><td class="id">{i}</td><td>RandomForest</td><td>{task}</td>'
                    f'<td class="n">{n4(m["acc"])}</td><td class="n">{n4(m["f1"])}</td><td class="n">{n4(m["auc"])}</td></tr>')
    for key, name in MODEL_ROWS:
        i += 1
        if key in R:
            m = R[key]
            rows.append(f'<tr><td class="id">{i}</td><td>{name}</td><td>3 kênh</td>'
                        f'<td class="n">{n4(m["acc"])}</td><td class="n">{n4(m["f1"])}</td><td class="n">{n4(m["auc"])}</td></tr>')
        else:
            rows.append(f'<tr class="pend"><td class="id">{i}</td><td>{name}</td><td>3 kênh</td>'
                        f'<td class="n" colspan="3">đang chạy lại theo workflow hiện tại</td></tr>')
    n_te, n_adhd = Hd["n_test"], Hd["test_adhd"]
    # kết luận rút thẳng từ số liệu
    rule = R["RF · 3 kênh (sum rule)"]
    mas = [(name, R[key]) for key, name in MODEL_ROWS if key in R and "không Critic" not in key]
    best_ch = max(CHANNEL_ROWS[:3], key=lambda kt: (R[kt[0]]["acc"], R[kt[0]]["auc"]))
    n_ok = lambda acc: round(acc * n_te)  # noqa: E731
    mas_txt = ", ".join(f"{name.replace('MAS + ', '')} {n_ok(m['acc'])}/{n_te}" for name, m in mas)
    fb = sum(m.get("fallback", 0) for _, m in mas)
    gap = {name.replace("MAS + ", ""): n_ok(rule["acc"]) - n_ok(m["acc"]) for name, m in mas}
    gap_txt = "; ".join(f"{'bằng luật' if d == 0 else f'kém luật {d} trẻ' if d > 0 else f'hơn luật {-d} trẻ'}: "
                        + ", ".join(n for n, x in gap.items() if x == d) for d in sorted(set(gap.values())))
    d_ch = n_ok(rule["acc"]) - n_ok(R[best_ch[0]]["acc"])
    ch_txt = ("hơn" if d_ch > 0 else "bằng" if d_ch == 0 else "kém")
    auc_txt = f"AUC {n4(rule['auc'])} so với {n4(R[best_ch[0]]['auc'])}"
    ch_why = ("kết hợp đa kênh có ích" if d_ch > 0 else
              f"luật hợp nhất chưa hơn kênh đơn ở lần chia này ({auc_txt})" if d_ch == 0
              else "kết hợp chưa giúp ở lần chia này")
    concl = (f"Hợp nhất 3 kênh đúng {n_ok(rule['acc'])}/{n_te} trẻ, {ch_txt} kênh đơn tốt nhất "
             f"({best_ch[1]} {n_ok(R[best_ch[0]]['acc'])}/{n_te}) → {ch_why}. "
             f"MAS: {mas_txt} — {gap_txt}; AUC không đổi vì LLM chỉ chốt nhãn trên cùng điểm hợp nhất. "
             f"Test chỉ {n_te} trẻ, mỗi trẻ ≈ {f'{1 / n_te:.3f}'.replace('.', ',')} accuracy: chênh vài trẻ chưa đủ để nói LLM "
             f"tốt hay kém hơn luật.")
    return f"""
<section class="slide alt">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Holdout validation</span></p>
  <style>.acad.tight td,.acad.tight th{{padding:4px 10px;font-size:clamp(13px,1.15vw,16px)}}.tight-notes p.sub{{font-size:13px;line-height:1.38;margin:4px 0}}.tight-notes p.cap{{margin:6px 0 4px}}</style>
  <table class="acad tight">
    <thead><tr><th class="id">ID</th><th>Phương pháp</th><th>Kênh</th><th class="n">Accuracy</th>
      <th class="n">F1-Score</th><th class="n">AUC</th></tr></thead>
    <tbody>{_paper_rows("<sup>†</sup>")}{"".join(rows)}</tbody>
  </table>
  <div class="tight-notes">
  <p class="cap">Holdout validation · seed {Hd["seed"]} · train {Hd["n_train"]} trẻ / test {n_te} trẻ
     ({n_te - n_adhd} Ctrl, {n_adhd} ADHD) · chia theo Subject</p>
  <p class="sub"><b>Kết luận:</b> {concl}</p>
  <p class="sub">Một lần chia {round((1 - Hd["test_size"]) * 100)}/{round(Hd["test_size"] * 100)} phân tầng theo nhãn,
     seed {Hd["seed"]}, cố định trước khi chạy (không chọn theo kết quả); 3 model chấm cùng {n_te} trẻ test ·
     ca LLM không trả lời: {fb}.</p>
  <p class="sub"><sup>†</sup> Tham chiếu từ giao thức riêng của từng bài (CV / chia 67/33 / cấp trial), KHÔNG phải holdout 15 trẻ này;
     chỉ để định vị mức hiệu năng.</p>
  </div>
  {_foot("scripts/results_table.py · results_table.json[holdout] · MAS: outputs/exp_mas_trace_macdys/*_holdout · † " + PAPER_CITE)}
</section>"""


# ------------------------------------------------------------------ slide 16: hai báo cáo cạnh nhau

def pick_case(cases: list, claims: pd.DataFrame) -> dict:
    """Ca minh hoạ: Critic đổi nhãn nháp -> cuối (ưu tiên đổi thành đúng), báo cáo cuối nêu
    nhiều đặc trưng, có cả câu khớp lẫn câu sai dữ liệu."""
    c = claims[~claims.meta]
    best, key = None, None
    for case in cases:
        sid = int(case["subject_id"])
        g = c[c.subject == sid]
        good = (g.status == "ỦNG HỘ").sum()
        bad = g.status.isin(["NGƯỢC CHIỀU", "KHÔNG ỦNG HỘ"]).sum()
        d_hi = case["board_draft"]["final_risk_level"] == "high_risk"
        f_hi = case["board_final"]["final_risk_level"] == "high_risk"
        truth = case["label"] == 1
        k = (d_hi != f_hi, f_hi == truth, min(good, 1) + min(bad, 1), g.feature.nunique())
        if key is None or k > key:
            best, key = case, k
    return best


def _report_block(b: dict, title: str, correct: bool, hl=None) -> str:
    m = hl or (lambda t: H.escape(t))
    iv = " ".join(f'{m(x["focus_area"])}: {m(x["suggested_action"])}' for x in b["intervention_suggestions"])
    return (f'<div class="rep"><h3>{H.escape(title)} {OK_ICON if correct else BAD_ICON}</h3>'
            f'<p><b>Final risk level:</b> {b["final_risk_level"]}, confidence: {b["overall_confidence"]:.2f}, '
            f'agreement: {b["agreement_level"]}</p>'
            f'<p><b>Integrated rationale:</b> {m(b["integrated_rationale"])}</p>'
            f'<p><b>Converging evidence:</b> {" ".join(m(x) for x in b["converging_evidence"]) or "—"}</p>'
            f'<p><b>Conflicting evidence:</b> {" ".join(m(x) for x in b["conflicting_evidence"]) or "—"}</p>'
            f'<p><b>Intervention suggestions:</b> {iv or "—"}</p>'
            f'<p><b>Recommendation:</b> {m(b["recommendation"])}</p></div>')


def slide_compare(case_by_model: dict, labels: dict, sid: int, sub: str = None) -> str:
    """Có >= 2 model cho cùng trẻ -> so hai model (đúng slide 16). Chỉ 1 model -> so bản nháp
    với bản cuối sau khi Critic can thiệp (cùng khung, cho thấy tác động của Critic)."""
    tags = [t for t in case_by_model if case_by_model[t]]
    truth = case_by_model[tags[0]]["label"] == 1
    ok = lambda b: (b["final_risk_level"] == "high_risk") == truth  # noqa: E731
    if len(tags) >= 2:
        a, b = case_by_model[tags[0]], case_by_model[tags[1]]
        left = _report_block(a["board_final"], labels[tags[0]], ok(a["board_final"]))
        right = _report_block(b["board_final"], labels[tags[1]], ok(b["board_final"]))
        sub, crit = sub or "So sánh báo cáo giữa các model LLM", ""
    else:
        c = case_by_model[tags[0]]
        left = _report_block(c["board_draft"], f'{labels[tags[0]]} · bản nháp', ok(c["board_draft"]))
        right = _report_block(c["board_final"], f'{labels[tags[0]]} · sau Critic', ok(c["board_final"]))
        sub = "So sánh báo cáo trước và sau khi Critic can thiệp"
        iss = [i for i in c["critic_report"]["issues"] if i["severity"] in ("major", "blocking")][:3]
        crit = ('<div class="crit"><b>Critic yêu cầu sửa:</b> '
                + " · ".join(f'[{i["severity"]}] {H.escape(i["message"])}' for i in iss) + '</div>') if iss else ""
    return f"""
<section class="slide">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>{sub} → báo cáo diễn giải được, hướng tới chuyên gia, không chẩn đoán ·
     trẻ {sid}, nhóm thật {"ADHD" if truth else "Ctrl"}</span></p>
  {crit}
  <div class="cols">{left}<div class="sep"></div>{right}</div>
  {_foot(f"Nguyên văn báo cáo Board (seed {SEED}) · ✓ / ✗ = kết luận đúng / sai so với nhãn thật · outputs/agent_vs_data.html")}
</section>"""


# ------------------------------------------------------------------ slide 17: visualize ↔ văn bản

ORANGE = "#D9822B"


def specialist_z(case: dict) -> dict:
    """z mà Specialist đã đưa cho Board, theo đặc trưng: `localized_findings.contrast` và
    `top_evidence.contrast` (cả hai đều là z so với Ctrl fold train)."""
    z = {}
    for r in case["specialist_reports"]:
        for e in r["top_evidence"]:
            if e.get("contrast") is not None:
                z[e["feature"]] = e["contrast"]
        for x in r["localized_findings"]:
            z[x["metric"]] = x["contrast"]
    return z


def train_ctrl_norms(case: dict) -> "pd.DataFrame":
    """Nhóm Ctrl mà Specialist đã dùng để tính z cho trẻ này: Ctrl của fold TRAIN
    (StratifiedGroupKFold cùng seed / bucket như lượt chạy). z Board trích = z theo nhóm này."""
    from sklearn.model_selection import StratifiedGroupKFold
    from scripts._bench import load_features
    df, y, g = load_features(FEATURES)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=case["seed"]).split(df.index.to_numpy(), y, g))
    tr = df.iloc[folds[case["bucket"] - 1][0]]
    return tr[tr.group == "Ctrl"]


def _strip_z(ctrl_in, ctrl_out, adhd, kid_z, kid_raw, z_all, aid: str, zmin: int, zmax: int, sid: int) -> str:
    """Một trục DUY NHẤT tính bằng z theo thang Specialist (Ctrl của fold train) — đúng số Board
    trích bên phải. Mọi biểu đồ dùng chung [zmin, zmax] nên so sánh được với nhau.
      gạch đen liền = z Board (thang Specialist) · gạch xanh đứt = z của CÙNG trẻ so với cả 22 Ctrl
      chấm xanh đặc = Ctrl trong fold train (nhóm chuẩn Specialist dùng)
      chấm xanh rỗng = Ctrl bị bỏ ra khỏi fold (bucket test), chấm cam = ADHD"""
    W, L, Rr = 420, 46, 14
    X = lambda z: L + (np.clip(z, zmin, zmax) - zmin) / (zmax - zmin) * (W - L - Rr)  # noqa: E731
    s = [f'<svg class="stripx" viewBox="0 0 {W} 122">']
    s.append(f'<rect x="{X(-2):.1f}" y="10" width="{X(2) - X(-2):.1f}" height="60" fill="#6E8FA8" fill-opacity=".07"/>')
    s.append(f'<rect x="{X(-1):.1f}" y="10" width="{X(1) - X(-1):.1f}" height="60" fill="#6E8FA8" fill-opacity=".12"/>')
    for zz in range(zmin, zmax + 1):
        x = X(zz)
        dash = ' stroke-dasharray="3 2"' if zz == 0 else ""
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="10" y2="74" stroke="{"#6E8FA8" if zz == 0 else "#E6E1D6"}"{dash}/>'
                 f'<text x="{x:.1f}" y="86" text-anchor="middle" class="zt">{"0" if zz == 0 else f"{zz:+d}"}</text>')
    s.append(f'<text x="{W - Rr}" y="96" text-anchor="end" class="zt">z →</text>')
    clipped = 0
    for k, (y, is_ctrl, lab) in enumerate(((28, True, "Ctrl"), (56, False, "ADHD"))):
        s.append(f'<text x="0" y="{y+4}">{lab}</text>')
        groups = [(ctrl_in, "c", True), (ctrl_out, "c", False)] if is_ctrl else [(adhd, "a", True)]
        for vals, c, filled in groups:
            for j, z in enumerate(vals):
                if not np.isfinite(z):
                    continue
                clipped += int(z < zmin or z > zmax)
                cy = y + ((j * 7919 + k * 31 + (0 if filled else 3)) % 11 - 5)
                s.append(f'<circle class="dot {c}" cx="{X(z):.1f}" cy="{cy}" r="2.4"/>' if filled else
                         f'<circle cx="{X(z):.1f}" cy="{cy}" r="2.6" fill="none" stroke="#6E8FA8" stroke-width="1.2"/>')
    if clipped:
        s.append(f'<text x="{W - Rr}" y="8" text-anchor="end" class="zt">{clipped} trẻ ngoài khung, dồn ở mép</text>')
    marks = []
    if np.isfinite(kid_z):
        x = X(kid_z)
        s.append(f'<line class="kid" x1="{x:.1f}" x2="{x:.1f}" y1="10" y2="74"/>')
        s.append(f'<ellipse id="{aid}" cx="{x:.1f}" cy="42" rx="11" ry="30" fill="none" stroke="#E03C31" stroke-width="1.8"/>')
        marks.append((x, f"z Board {kid_z:+.2f}", "kidt"))
    if np.isfinite(z_all):
        xa = X(z_all)
        s.append(f'<line x1="{xa:.1f}" x2="{xa:.1f}" y1="10" y2="74" stroke="#2F6690" stroke-width="2.2" stroke-dasharray="4 3"/>')
        marks.append((xa, f"z 22 Ctrl {z_all:+.2f}", "ctl"))
    # hai nhãn ở hai hàng riêng; nhãn nào không đủ chỗ bên phải thì lật sang trái
    for xx, txt, cls in marks:
        txt = txt.replace(".", ",")
        fits_right = xx + 3 + len(txt) * 6.2 <= W
        s.append(f'<text x="{xx + (3 if fits_right else -3):.1f}" y="{104 if cls == "kidt" else 117}" '
                 f'text-anchor="{"start" if fits_right else "end"}" class="{cls}">{txt}</text>')
    s.append("</svg>")
    return "".join(s)


def slide_viz_vs_text(case: dict, label: str, claims: pd.DataFrame, stats: dict, row: pd.Series, max_feats=8) -> str:
    return _viz_vs_text(case, label, claims, stats, row, max_feats)


def _viz_vs_text(case: dict, label: str, claims: pd.DataFrame, stats: dict, row: pd.Series, max_feats=8,
                 extra: str = "") -> str:
    sid = int(case["subject_id"])
    # gồm cả claim nhắc SHAP (meta): Board có chiều ADHD thì phần lớn claim viết kèm SHAP
    c = claims[(claims.subject == sid) & claims.feature.isin(list(stats))]
    # đặc trưng để vẽ: MỌI đặc trưng báo cáo nêu (tối đa max_feats), theo thứ tự xuất hiện trong báo cáo —
    # để mỗi tên đặc trưng bên phải đều có biểu đồ và đường nối tương ứng
    b0 = case["board_final"]
    text_order = " ".join([b0["integrated_rationale"], *b0["converging_evidence"], *b0["conflicting_evidence"],
                           *[x["reason"] for x in b0["intervention_suggestions"]], b0["uncertainty_note"],
                           b0["recommendation"]])
    mentioned = set(c.feature)
    picked = [f for f in dict.fromkeys(FEAT_RE.findall(text_order)) if f in mentioned][:max_feats]
    worst = {}
    for f in picked:
        st_list = c[c.feature == f].status.tolist()
        worst[f] = next((s for s in ["TÊN KHÔNG CÓ", "SỐ SAI", "NGƯỢC CHIỀU", "KHÔNG ỦNG HỘ", "NÓI QUÁ"]
                         if s in st_list), "ỦNG HỘ")
    color = lambda f: "#2E9E5B" if worst[f] == "ỦNG HỘ" else STATUS_COLOR.get(worst[f], "#E03C31")  # noqa: E731
    count = {f: 0 for f in picked}

    def hl(text):
        def sub(m):
            f = m.group(1)
            if f not in count or count[f] >= 2:
                return H.escape(f)
            count[f] += 1
            return (f'<span class="hl" data-to="a{sid}_{f}" data-c="{color(f)}" style="border-color:{color(f)}" '
                    f'title="{worst[f]}">{H.escape(f)}</span>')
        parts, last = [], 0
        for m in FEAT_RE.finditer(text):
            parts.append(H.escape(text[last:m.start()]))
            parts.append(sub(m))
            last = m.end()
        parts.append(H.escape(text[last:]))
        return re.sub(r"(z\s*=\s*[+\-−]?\d+[.,]\d+)", r'<b class="zq">\1</b>', "".join(parts))

    # z mà Specialist đã đưa cho Board (so với Ctrl của fold train) — chính là số Board trích bên phải
    z_given = specialist_z(case)
    raw_given = {e["feature"]: e["value"] for r in case["specialist_reports"] for e in r["top_evidence"]}
    zf = lambda z: f"{z:+.2f}".replace(".", ",")  # noqa: E731
    def why(f):
        """Một dòng giải thích vì sao biểu đồ bị gắn cờ, đọc cùng câu văn bên phải."""
        bad = c[(c.feature == f) & (c.status == worst[f])]
        if worst[f] == "ỦNG HỘ" or bad.empty:
            if vk.get(f) == "warn":
                return (f'<p class="why" style="font-size:12px;margin:2px 0 0;color:{color(f)}">'
                        f'{verdict_of(worst[f], zs[f]["kid"], zs[f]["all"])[1]}.</p>')
            return ""
        r0 = bad.iloc[0]
        zz = z_given.get(f, r0.z)
        said = {1: "cao / tăng", -1: "thấp / giảm"}.get(int(r0.polarity), "")
        side = "cao hơn" if zz > 0 else "thấp hơn"
        if worst[f] == "NGƯỢC CHIỀU":
            txt = f"Board nói «{said}», nhưng trẻ {side} nhóm chứng (z {zf(zz)}) — ngược chiều."
        elif worst[f] == "KHÔNG ỦNG HỘ":
            txt = f"Trẻ gần như bình thường (z {zf(zz)}), nhưng bị nêu như dấu hiệu bất thường."
        else:
            txt = worst[f]
        return f'<p class="why" style="font-size:12px;margin:2px 0 0;color:{color(f)}">{txt}</p>'

    # Mọi biểu đồ vẽ trên CÙNG một thang: z so với Ctrl của fold train (thang Specialist đưa Board)
    from scripts._bench import load_features
    df_all = load_features(FEATURES)[0]
    ctr = train_ctrl_norms(case)
    ctrl_all = df_all[df_all.group == "Ctrl"]
    ctrl_out = ctrl_all[~ctrl_all.index.isin(ctr.index)]
    adhd_all = df_all[df_all.label == 1]
    zs = {}
    for f in picked:
        m_tr, sd_tr = float(ctr[f].mean()), float(ctr[f].std())
        ref_tr = ctr[f].to_numpy()
        zt = lambda v, ref_tr=ref_tr: np.array([z_of(x, ref_tr) for x in np.atleast_1d(np.asarray(v, float))])  # noqa: E731
        v = row.get(f, np.nan)
        zs[f] = dict(ctrl_in=zt(ctr[f]), ctrl_out=zt(ctrl_out[f]), adhd=zt(adhd_all[f]), kid=float(zt(v)[0]), raw=v,
                     all=z_of(v, stats[f]["ctrl"]))
    vk = {f: verdict_of(worst[f], zs[f]["kid"], zs[f]["all"])[0] for f in picked}
    color = lambda f: VERDICT[vk[f]][1]  # noqa: E731,F811 — gán lại: hl() và why() đọc màu theo kết luận
    kid_max = max([abs(z["kid"]) for z in zs.values() if np.isfinite(z["kid"])] + [2])
    zmin, zmax = -3, int(min(max(3, np.ceil(kid_max) + 1), 10))
    charts = []
    for f in picked:
        z = zs[f]
        given = (f'<span class="zc" style="border-color:{ORANGE};color:{ORANGE}">z Board trích: <b>{zf(z_given[f])}</b>'
                 f' = vị trí vạch đen</span>' if f in z_given else
                 f'<span class="zc">Board chỉ nhận giá trị thô {raw_given.get(f, "—")} — vạch đen tính theo cùng thang</span>')
        charts.append(f'<div class="chart"><p class="t"><code>{f}</code> <span>— {H.escape(FEATURE_NOTES.get(f, ""))}</span></p>'
                      f'<div class="zrow"><b style="color:{color(f)};font-size:15px">{VERDICT[vk[f]][0]} {VERDICT[vk[f]][2]}</b>'
                      f'{given}<span class="zc" style="color:var(--muted)">giá trị thô '
                      f'{f"{z['raw']:.3g}".replace(".", ",")} · nếu so với cả 22 Ctrl: z {zf(z["all"])}</span>'
                      f'</div>{why(f)}'
                      f'{_strip_z(z["ctrl_in"], z["ctrl_out"], z["adhd"], z["kid"], z["raw"], z["all"], f"a{sid}_{f}", zmin, zmax, sid)}</div>')
    truth = case["label"] == 1
    b = case["board_final"]
    report = _report_block(b, label, (b["final_risk_level"] == "high_risk") == truth, hl=hl)
    # cân đối hai cột: cột trái giữ ~60% biểu đồ đầu (bằng chứng hội tụ), phần còn lại đặt dưới lời giải thích
    n_left = len(charts) if len(charts) <= 4 else math.ceil(len(charts) * 0.6)
    n_tr = len(ctr)
    return f"""
<section class="slide alt">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>So sánh báo cáo LLM với visualization dữ liệu gốc · trẻ {sid}</span></p>
  <div class="vx"><svg class="links"></svg>
    <div class="cols">
      <div><h3 style="text-align:center;margin:0 0 2px">Dữ liệu gốc · 22 Ctrl (xanh) / 28 ADHD (cam) · vạch đen = trẻ {sid}</h3>
        <p class="sub" style="margin:0 0 6px;text-align:center"><b>z Board</b> (gạch đen): so với
          {len(train_ctrl_norms(case))} Ctrl của fold train · <b style="color:#2F6690">z 22 Ctrl</b> (gạch xanh đứt): so với
          cả 22 trẻ Ctrl</p>
        {"".join(charts[:n_left])}</div>
      <div class="sep"></div>
      <div>{report}{('<div style="margin-top:10px">' + "".join(charts[n_left:]) + '</div>') if charts[n_left:] else ""}</div>
    </div>
  </div>
  <p class="sub">Đường nối theo kết luận: <b style="color:#2E9E5B">✓ đúng dữ liệu</b> ·
     <b style="color:#D64541">❌ sai chiều / sai số</b> · <b style="color:#D9822B">⚠ phóng đại</b>.</p>
  {extra}
  <div class="row">
    <div class="note" style="flex:1">
      <h3 style="margin-bottom:4px">Hai gạch z trên biểu đồ</h3>
      <ul style="margin:0">
        <li><b>Gạch đen, z Board:</b> so với {n_tr} Ctrl của fold train. Đây là con số Specialist đưa cho Board, nên dùng
          nó để kiểm xem Board có nói đúng số và đúng chiều với cái nó được đưa không.</li>
        <li><b style="color:#2F6690">Gạch xanh đứt, z 22 Ctrl:</b> so với toàn bộ 22 trẻ Ctrl. Dùng nó để kiểm xem phát hiện
          đó có thật và mạnh cỡ nào trong dữ liệu gốc. Gạch xanh cách gạch đen càng xa thì con số Specialist đưa cho Board
          càng bị phóng đại.</li>
      </ul>
    </div>
    <div class="note warm" style="flex:1">
      <h3 style="margin-bottom:4px">Vì sao chỉ có {n_tr} trẻ</h3>
      <ul style="margin:0">
        <li>Hệ đánh giá bằng 5-fold cross-validation theo trẻ.</li>
        <li>Bucket test chứa trẻ {sid} có {22 - n_tr} trẻ Ctrl, tính cả chính trẻ {sid}.</li>
        <li>{22 - n_tr} trẻ này phải bị loại khỏi nhóm tham chiếu để chống rò rỉ dữ liệu: trẻ đang được chấm không được nằm
          trong nhóm chuẩn của chính nó. Vì vậy còn lại 22 − {22 - n_tr} = {n_tr} Ctrl.</li>
      </ul>
    </div>
  </div>
  {_foot("Biểu đồ vẽ từ features.csv (50 trẻ) · báo cáo cuối của Board sau Critic · toàn bộ 50 ca: outputs/agent_vs_data.html")}
</section>"""


# ------------------------------------------------------------------ bảng đối chiếu từng claim

# ✓ khớp dữ liệu · ❌ sai (chiều / số / tên) · ⚠ phóng đại
VERDICT = {"ok": ("✓", "#2E9E5B", "Đúng dữ liệu"), "bad": ("❌", "#D64541", "Sai"),
           "warn": ("⚠", "#D9822B", "Phóng đại")}


def verdict_of(status: str, zg: float, zall: float):
    """Chuyển nhãn đối chiếu + độ chênh hai thang z thành ✓ / ❌ / ⚠ kèm lý do ngắn."""
    if status in ("NGƯỢC CHIỀU", "SỐ SAI", "TÊN KHÔNG CÓ"):
        why = {"NGƯỢC CHIỀU": "câu văn nói ngược phía với vị trí của trẻ",
               "SỐ SAI": "con số trích không khớp số Specialist đưa",
               "TÊN KHÔNG CÓ": "đặc trưng không tồn tại / không được đưa cho Board"}[status]
        return "bad", why
    if status in ("KHÔNG ỦNG HỘ", "NÓI QUÁ"):
        return "warn", ("trẻ gần như bình thường nhưng bị nêu là bất thường" if status == "KHÔNG ỦNG HỘ"
                        else "dùng từ mạnh trong khi độ lệch nhỏ")
    if np.isfinite(zg) and np.isfinite(zall) and abs(zg) - abs(zall) >= 1 and abs(zg) >= 1.5 * abs(zall):
        return "warn", f"đúng chiều, nhưng z Board {zg:+.2f} gấp {abs(zg) / max(abs(zall), 1e-9):.1f} lần z 22 Ctrl {zall:+.2f}".replace(".", ",")
    return "ok", "đúng chiều, độ lệch khớp dữ liệu gốc"


def _z_ruler(zg: float, zall: float, zmin: int, zmax: int) -> str:
    """Thước z gọn: dải ±1/±2 SD, gạch đen = z Board, gạch xanh đứt = z 22 Ctrl."""
    W, L, Rr = 300, 8, 8
    X = lambda z: L + (np.clip(z, zmin, zmax) - zmin) / (zmax - zmin) * (W - L - Rr)  # noqa: E731
    s = [f'<svg class="stripx" viewBox="0 0 {W} 50">',
         f'<rect x="{X(-2):.1f}" y="4" width="{X(2) - X(-2):.1f}" height="22" fill="#6E8FA8" fill-opacity=".07"/>',
         f'<rect x="{X(-1):.1f}" y="4" width="{X(1) - X(-1):.1f}" height="22" fill="#6E8FA8" fill-opacity=".13"/>',
         f'<line x1="{L}" x2="{W - Rr}" y1="26" y2="26" stroke="#CFC9BC"/>']
    for zz in range(zmin, zmax + 1):
        x = X(zz)
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="24" y2="28" stroke="#8A949A"/>'
                 f'<text x="{x:.1f}" y="37" text-anchor="middle" class="zt">{"0" if zz == 0 else f"{zz:+d}"}</text>')
    if np.isfinite(zall):
        s.append(f'<line x1="{X(zall):.1f}" x2="{X(zall):.1f}" y1="2" y2="26" stroke="#2F6690" stroke-width="2.4" stroke-dasharray="4 3"/>')
    if np.isfinite(zg):
        s.append(f'<line x1="{X(zg):.1f}" x2="{X(zg):.1f}" y1="2" y2="26" stroke="#1F2A30" stroke-width="2.6"/>')
    s.append(f'<text x="{W - Rr}" y="48" text-anchor="end" class="zt">z →</text></svg>')
    return "".join(s)


def _strip_raw(ctrl_in, ctrl_out, adhd, kid: float, sid: int) -> str:
    """Raw data: phân bố GIÁ TRỊ THÔ của 50 trẻ, vạch đen = trẻ đang xét. Trục riêng, không trộn với z."""
    allv = np.concatenate([np.asarray(v, float) for v in (ctrl_in, ctrl_out, adhd)])
    lo, hi = np.nanpercentile(allv, 1), np.nanpercentile(allv, 99)
    if np.isfinite(kid):
        lo, hi = min(lo, kid), max(hi, kid)
    if hi <= lo:
        hi = lo + 1
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad
    W, L, Rr = 300, 34, 8
    X = lambda v: L + (np.clip(v, lo, hi) - lo) / (hi - lo) * (W - L - Rr)  # noqa: E731
    s = [f'<svg class="stripx" viewBox="0 0 {W} 70">']
    for k, (y, groups, lab) in enumerate(((12, [(ctrl_in, True), (ctrl_out, False)], "Ctrl"), (32, [(adhd, True)], "ADHD"))):
        s.append(f'<text x="0" y="{y + 3}">{lab}</text>')
        for vals, filled in groups:
            for j, v in enumerate(vals):
                if not np.isfinite(v):
                    continue
                cy = y + ((j * 7919 + k * 31 + (0 if filled else 3)) % 9 - 4)
                cls = "c" if lab == "Ctrl" else "a"
                s.append(f'<circle class="dot {cls}" cx="{X(v):.1f}" cy="{cy}" r="2.1"/>' if filled else
                         f'<circle cx="{X(v):.1f}" cy="{cy}" r="2.3" fill="none" stroke="#6E8FA8" stroke-width="1.1"/>')
    s.append(f'<line x1="{L}" x2="{W - Rr}" y1="44" y2="44" stroke="#CFC9BC"/>')
    for t in range(4):
        v = lo + (hi - lo) * t / 3
        s.append(f'<text x="{X(v):.1f}" y="55" text-anchor="middle">{f"{v:.3g}".replace(".", ",")}</text>')
    if np.isfinite(kid):
        x = X(kid)
        s.append(f'<line class="kid" x1="{x:.1f}" x2="{x:.1f}" y1="2" y2="44"/>')
        lab = f"trẻ {sid} = {kid:.3g}".replace(".", ",")
        fits = x + 3 + len(lab) * 5.8 <= W
        s.append(f'<text x="{x + (3 if fits else -3):.1f}" y="67" text-anchor="{"start" if fits else "end"}" class="kidt">{lab}</text>')
    s.append("</svg>")
    return "".join(s)


def claim_table_block(case: dict, label: str, claims: pd.DataFrame, stats: dict, row: pd.Series, max_rows: int = 5) -> str:
    """Bảng: mỗi hàng = một câu claim của agent — Câu agent | Evidence (z Board / z 22 Ctrl) + Raw data | ✓ ❌ ⚠.
    Nhúng vào slide 10, ngay dưới phần visualize ↔ báo cáo."""
    from scripts._bench import load_features
    sid = int(case["subject_id"])
    c = claims[(claims.subject == sid) & (~claims.meta) & claims.feature.isin(list(stats))].copy()
    z_given = specialist_z(case)
    df_all = load_features(FEATURES)[0]
    ctr = train_ctrl_norms(case)
    ctrl_all = df_all[df_all.group == "Ctrl"]
    ctrl_out = ctrl_all[~ctrl_all.index.isin(ctr.index)]
    adhd_all = df_all[df_all.label == 1]

    # mỗi đặc trưng một claim; ưu tiên claim bị gắn cờ, rồi claim có trích z
    c["bad"] = c.status != "ỦNG HỘ"
    c = c.sort_values(["bad"], ascending=False).drop_duplicates("feature")
    rows_ = []
    for r in c.itertuples():
        f = r.feature
        v = row.get(f, np.nan)
        m_tr, sd_tr = float(ctr[f].mean()), float(ctr[f].std())
        zg = float(z_given.get(f, z_of(v, ctr[f])))
        zall = float(z_of(v, stats[f]["ctrl"]))
        kind, why = verdict_of(r.status, zg, zall)
        rows_.append((kind, f, r.text, zg, zall, why, f in z_given, v))
    order = {"bad": 0, "warn": 1, "ok": 2}
    rows_.sort(key=lambda x: order[x[0]])
    rows_ = rows_[:max_rows]
    kid_max = max([abs(x[3]) for x in rows_] + [2])
    zmin, zmax = -3, int(min(max(3, np.ceil(kid_max) + 1), 10))

    def quote(text, f):
        t = H.escape(text)
        t = t.replace(H.escape(f), f'<code style="background:#FFF3C4">{H.escape(f)}</code>')
        return re.sub(r"(z\s*=\s*[+\-−]?\d+[.,]\d+)", r'<b class="zq">\1</b>', t)

    tr = []
    for kind, f, text, zg, zall, why, has_zg, v in rows_:
        icon, col, name = VERDICT[kind]
        zf = lambda z: f"{z:+.2f}".replace(".", ",")  # noqa: E731
        ev_lab = (f'<b>z Board {zf(zg)}</b>' if has_zg else f'<b>z Board {zf(zg)}</b> <span class="mut">(tính lại — '
                  f'Board chỉ nhận giá trị thô)</span>')
        tr.append(f'<tr><td class="cq">«{quote(text, f)}»<div class="mut" style="margin-top:3px">'
                  f'<code>{f}</code> — {H.escape(FEATURE_NOTES.get(f, ""))}</div></td>'
                  f'<td class="ce"><div class="cl">Evidence agent dùng: {ev_lab} · '
                  f'<b style="color:#2F6690">z 22 Ctrl {zf(zall)}</b></div>{_z_ruler(zg, zall, zmin, zmax)}'
                  f'<div class="cl">Raw data</div>'
                  f'{_strip_raw(ctr[f].to_numpy(), ctrl_out[f].to_numpy(), adhd_all[f].to_numpy(), v, sid)}</td>'
                  f'<td class="cv" style="color:{col}"><div class="vi">{icon}</div><b>{name}</b>'
                  f'<div class="mut" style="font-size:11.5px;margin-top:2px">{H.escape(why)}</div></td></tr>')
    return f"""
  <h3 style="margin:10px 0 4px">Đối chiếu từng claim của agent</h3>
  <table class="claims">
    <thead><tr><th>Câu agent</th><th>Evidence agent dùng (z) · Raw data</th><th>Kết luận</th></tr></thead>
    <tbody>{"".join(tr)}</tbody>
  </table>
  <div class="rot">
    <div><div class="lab">Raw data</div><div class="s">chứng minh dữ liệu thực tế của trẻ so với 50 trẻ</div></div>
    <div><div class="lab">z đen / xanh</div><div class="s">z Board = so với {len(ctr)} Ctrl fold train (số agent nhận) ·
      z 22 Ctrl = so với cả 22 Ctrl</div></div>
    <div><div class="lab">Câu agent</div><div class="s">agent diễn giải evidence như thế nào</div></div>
    <div><div class="lab">✓ / ❌ / ⚠</div><div class="s">đúng dữ liệu · sai chiều hoặc sai số · phóng đại</div></div>
  </div>"""


CLAIM_CSS = """<style>
  .ccsum{display:flex;gap:10px;margin:0 0 6px}
  .ccsum div{flex:1;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:5px 12px;font-size:13px}
  .ccsum b.big{font-size:18px}
  .ccg{display:grid;grid-template-columns:repeat(3,1fr);gap:10px 12px}
  .ccard{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 10px}
  .ccard h4{margin:0;font-size:13px}
  .ccard .step{font-size:10.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;margin:5px 0 0;
    display:flex;justify-content:space-between;gap:6px}
  .ccard .step .v{text-transform:none;letter-spacing:0;font-size:12px}
  .ccard .q{font-size:12.5px;line-height:1.4;margin:0;background:#FBF8F0;border-left:3px solid #D9C98A;padding:2px 6px}
  .ccard .ln{font-size:12px;margin:0;line-height:1.4;font-variant-numeric:tabular-nums}
  .ccard .mut{color:var(--muted);font-size:11px;margin:0}
  .ccard .box{border-left:4px solid var(--cc);padding:1px 0 1px 7px;margin:2px 0 0}
  svg.rawx{width:100%;display:block} svg.rawx text{font-size:10px;fill:#5B6A72}
  svg.rawx .c{fill:#6E8FA8} svg.rawx .a{fill:#C0562F} svg.rawx .k{font-size:11px;fill:#1F2A30;font-weight:700}
</style>"""


def _strip_raw_wide(ctrl_in, ctrl_out, adhd, kid: float, sid: int) -> str:
    """Raw data của 50 trẻ trên trục giá trị thô: gạch màu = trung vị từng nhóm, mũi tên ↑ = trẻ đang xét.
    SVG rộng, chữ nhỏ — không phình to khi thẻ rộng như _strip_raw."""
    ctrl = np.concatenate([np.asarray(ctrl_in, float), np.asarray(ctrl_out, float)])
    adhd = np.asarray(adhd, float)
    allv = np.concatenate([ctrl, adhd])
    allv = allv[np.isfinite(allv)]
    lo, hi = float(allv.min()), float(allv.max())
    if np.isfinite(kid):
        lo, hi = min(lo, kid), max(hi, kid)
    pad = (hi - lo) * 0.04 or 1
    lo, hi = lo - pad, hi + pad
    W, L, R = 420, 34, 6
    X = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)  # noqa: E731
    s = [f'<svg class="rawx" viewBox="0 0 {W} 84">']
    for k, (y, groups, lab, cls, col, med) in enumerate((
            (12, [(ctrl_in, True), (ctrl_out, False)], "Ctrl", "c", "#2F6690", np.nanmedian(ctrl)),
            (32, [(adhd, True)], "ADHD", "a", "#A8431F", np.nanmedian(adhd)))):
        s.append(f'<text x="0" y="{y + 3}">{lab}</text>')
        s.append(f'<line x1="{X(med):.1f}" x2="{X(med):.1f}" y1="{y - 8}" y2="{y + 8}" stroke="{col}" '
                 f'stroke-width="3" stroke-opacity=".55"/>')
        for vals, filled in groups:
            for j, v in enumerate(vals):
                if not np.isfinite(v):
                    continue
                cy = y + ((j * 7919 + k * 31 + (0 if filled else 3)) % 9 - 4)
                s.append(f'<circle class="{cls}" cx="{X(v):.1f}" cy="{cy}" r="2.6"/>' if filled else
                         f'<circle cx="{X(v):.1f}" cy="{cy}" r="2.7" fill="none" stroke="#6E8FA8" stroke-width="1.2"/>')
    s.append(f'<line x1="{L}" x2="{W - R}" y1="44" y2="44" stroke="#CFC9BC"/>')
    for t in range(5):
        v = lo + (hi - lo) * t / 4
        anchor = "start" if t == 0 else "end" if t == 4 else "middle"
        s.append(f'<text x="{X(v):.1f}" y="55" text-anchor="{anchor}">{f"{v:.3g}".replace(".", ",")}</text>')
    if np.isfinite(kid):
        x = X(kid)
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="2" y2="44" stroke="#1F2A30" stroke-width="2"/>')
        lab = f"↑ trẻ {sid} · x = {kid:.4g}".replace(".", ",")
        fits = x - 4 + len(lab) * 6.2 <= W
        s.append(f'<text x="{x - 4 if fits else x + 4:.1f}" y="70" text-anchor="{"start" if fits else "end"}" '
                 f'class="k">{lab if fits else lab.replace("↑ ", "") + " ↑"}</text>')
    s.append("</svg>")
    return "".join(s)


def claim_clause(text: str, f: str) -> str:
    """Đúng mệnh đề trong câu agent nói về đặc trưng `f` (cụm mô tả + phần ngoặc chứa `f`)."""
    i = text.find(f)
    if i < 0:
        return text
    op = text.rfind("(", 0, i)
    if op >= 0 and text.rfind(")", op, i) < 0:          # đặc trưng nằm trong ngoặc
        cl = text.find(")", i)
        cl = len(text) if cl < 0 else cl
        inner = text[op + 1:cl]
        items = re.split(r"[;,]\s*(?=[a-z]+_[a-z_]+)", inner)
        item = next((x for x in items if f in x), inner).strip()
        head = text[:op]
        cut = max(head.rfind(")"), head.rfind("; "), head.rfind(". "), head.rfind(": "))
        head = head[cut + 1:].strip() if cut >= 0 else head.strip()
        head = re.sub(r"^(and|but|while|whereas|,)\s+", "", head.lstrip(" ,;"))
        return f"{head} ({item})".strip()
    # không trong ngoặc: mệnh đề giữa hai dấu ; hoặc . chứa đặc trưng (kèm ngoặc z ngay sau nếu có)
    st = max(text.rfind("; ", 0, i), text.rfind(". ", 0, i))
    st = 0 if st < 0 else st + 2
    ends = [e for e in (text.find("; ", i), text.find(". ", i)) if e >= 0]
    en = min(ends) if ends else len(text)
    return text[st:en].strip().rstrip(".")


def agent_risk_dir(part: str, clause: str, final_level: str):
    """Agent suy ra đặc trưng này làm nguy cơ ↑ (+1) hay ↓ (−1) — cùng cách đọc với luật Critic và
    scripts/exp_reasoning_direction.py (agents/reasoning.py). None = không nêu."""
    from agents.reasoning import risk_dir
    return risk_dir(part, clause, final_level)


def rf_view(case: dict) -> dict:
    """Fit lại đúng RF của fold chứa trẻ (cùng seed / bucket / inner fold như lượt chạy) để lấy SHAP của
    MỌI đặc trưng — Board chỉ được đưa SHAP của top 3. Kèm AUC ADHD vs Ctrl trên fold train
    (xu hướng nhóm trong dữ liệu thật, không dùng trẻ đang xét)."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from agents.specialist import AGENTS, _shap_contributions, fit_agent
    from scripts._bench import load_features
    df, y, g = load_features(FEATURES)
    tr = list(StratifiedGroupKFold(5, shuffle=True, random_state=case["seed"]).split(
        df.index.to_numpy(), y, g))[case["bucket"] - 1][0]
    df_tr, y_tr = df.iloc[tr], y[tr]
    inner = [i for i, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
    row = df[df.subject == int(case["subject_id"])].iloc[0]
    out = {}
    for n in AGENTS:
        a = fit_agent(df_tr, y_tr, n, inner)
        sh = _shap_contributions(a.model, row[a.columns].to_numpy(float).reshape(1, -1))[0]
        rank = np.argsort(np.argsort(-np.abs(sh)))
        for j, col in enumerate(a.columns):
            sub = df_tr[[col, "label"]].dropna()
            out[col] = {"shap": float(sh[j]), "rank": int(rank[j]) + 1, "n": len(a.columns),
                        "stab": float(a.stability(j)),
                        "auc": float(roc_auc_score(sub.label, sub[col])) if sub.label.nunique() == 2 else 0.5}
    stored = {e["feature"]: e["shap_value"] for r in case["specialist_reports"] for e in r["top_evidence"]}
    assert all(abs(out[f]["shap"] - v) < 1e-3 for f, v in stored.items()), "fit lại không ra đúng RF của lượt chạy"
    return out


def _overall_banner(o: dict) -> str:
    """Câu 2 trên CẢ 50 trẻ, trước và sau khi thêm chiều ADHD (scripts/exp_reasoning_direction.py)."""
    if not o:
        return ""
    b, a = o["before"], o["after"]
    pc = lambda x: f"{x * 100:.1f}".replace(".", ",") + "%"  # noqa: E731
    return (f'<p class="sub" style="margin:0 0 6px;background:var(--card);border:1px solid var(--line);'
            f'border-radius:8px;padding:5px 12px"><b>Cả 50 trẻ (Nemotron, seed 40) — suy luận khớp dữ liệu:</b> '
            f'workflow cũ (không có chiều ADHD) {b["match"]}/{b["match"] + b["mismatch"]} = '
            f'<b>{pc(b["match_rate_decidable"])}</b> → hiện tại {a["match"]}/{a["match"] + a["mismatch"]} = '
            f'<b style="color:#2E9E5B">'
            f'{pc(a["match_rate_decidable"])}</b> · claim suy luận ngược {b["mismatch"]} → <b>{a["mismatch"]}</b> · '
            f'ca có claim ngược {b["cases_with_mismatch"]} → <b>{a["cases_with_mismatch"]}</b>/50 · accuracy '
            f'{f"{b['accuracy']:.2f}".replace(".", ",")} → <b>{f"{a['accuracy']:.2f}".replace(".", ",")}</b></p>')


def slide_claim_check(case: dict, label: str, claims: pd.DataFrame, stats: dict, row: pd.Series,
                      max_rows: int = 6, overall: dict = None) -> str:
    """Đi theo từng claim của agent, trả lời hai câu:
      1. Agent có BỊA không?  câu agent ↔ raw data (chiều, con số, mức độ so với Ctrl)
      2. Agent SUY LUẬN có đúng so với tự xem dữ liệu thật không?  agent suy ra nguy cơ ↑/↓ ↔ xu hướng
         ADHD vs Ctrl trong dữ liệu (AUC fold train) và ↔ hướng SHAP của RF."""
    from scripts._bench import load_features
    sid = int(case["subject_id"])
    final_level = case["board_final"]["final_risk_level"]
    # gồm cả claim nhắc SHAP / stability ("meta"): chúng vẫn khẳng định chiều nguy cơ — đúng thứ câu 2 đo
    c = claims[(claims.subject == sid) & claims.feature.isin(list(stats))].copy()
    z_given = specialist_z(case)
    df_all = load_features(FEATURES)[0]
    ctr = train_ctrl_norms(case)
    ctrl_all = df_all[df_all.group == "Ctrl"]
    ctrl_out = ctrl_all[~ctrl_all.index.isin(ctr.index)]
    adhd_all = df_all[df_all.label == 1]
    rf = rf_view(case)
    # một claim mỗi đặc trưng: ưu tiên phần có suy luận rủi ro (converging / conflicting), rồi claim bị gắn cờ
    c["pri"] = (~c.part.isin(["converging", "conflicting"])).astype(int) * 2 + (c.status == "ỦNG HỘ").astype(int)
    c = c.sort_values("pri", kind="stable").drop_duplicates("feature")
    num = lambda x, d=3: f"{x:.{d}g}".replace(".", ",")  # noqa: E731
    zf = lambda z: f"{z:+.2f}".replace(".", ",")  # noqa: E731
    arrow = {1: "nguy cơ ↑", -1: "nguy cơ ↓", None: "không nêu"}
    OK, BAD, WARN, NA = "#2E9E5B", "#D64541", "#D9822B", "#8A949A"
    cards, n_fab, n_ok, n_rs = [], 0, 0, 0
    for r in c.itertuples():
        if len(cards) >= max_rows:
            break
        f = r.feature
        v = float(row.get(f, np.nan))
        ref = ctr[f].dropna().to_numpy()
        z_kid = z_of(v, ref)
        zg = float(z_given.get(f, r.z_given if pd.notna(r.z_given) else z_kid))
        clause = claim_clause(r.text, f)
        from agents.reasoning import clause_of
        q = H.escape(clause).replace(H.escape(f), f'<code style="background:#FFF3C4">{H.escape(f)}</code>')
        q = re.sub(r"(z\s*=\s*[+\-−]?\d+[.,]\d+)", r'<b class="zq">\1</b>', q)

        # 1. có bịa không — audit tự chấm claim "meta" là ỦNG HỘ, nên tự kiểm chiều câu nói với vị trí trẻ
        status = r.status
        if r.meta and r.polarity and np.isfinite(z_kid) and abs(z_kid) >= 0.5 and np.sign(r.polarity) != np.sign(z_kid):
            status = "NGƯỢC CHIỀU"
        kind, why = verdict_of(status, zg, z_of(v, stats[f]["ctrl"]))
        n_fab += kind == "bad"
        c1 = {"ok": OK, "bad": BAD, "warn": WARN}[kind]
        t1 = {"ok": "✓ không bịa", "bad": "❌ sai dữ liệu", "warn": "⚠ phóng đại"}[kind]
        below, ties = int((ref < v).sum()), int((ref == v).sum())
        pos = (f"cao hơn {below}/{ref.size} Ctrl" if z_kid > 0 else f"thấp hơn {ref.size - below - ties}/{ref.size} Ctrl")

        # 2. suy luận
        a_dir = agent_risk_dir(r.part, clause_of(r.text, f), final_level)
        R = rf[f]
        side = 1 if z_kid > 0 else -1
        data_dir = side * (1 if R["auc"] > 0.5 else -1)
        weak = abs(R["auc"] - 0.5) < 0.1 or abs(z_kid) < 0.5
        shap_dir = 1 if R["shap"] > 0 else -1
        grp = ("ADHD thường CAO hơn Ctrl" if R["auc"] > 0.5 else "ADHD thường THẤP hơn Ctrl")
        if a_dir is None:
            c2, t2 = NA, "— không suy luận"
        elif weak:
            c2, t2 = WARN, "⚠ dữ liệu không đủ để kết luận"
            n_rs += 1
        elif a_dir == data_dir:
            c2, t2 = OK, "✓ suy luận khớp dữ liệu"
            n_ok += 1
            n_rs += 1
        else:
            c2, t2 = BAD, "❌ suy luận ngược dữ liệu"
            n_rs += 1
        rf_txt = (f'RF: SHAP {R["shap"]:+.3f}'.replace(".", ",") + f' → {arrow[shap_dir]} '
                  f'<span class="mut">(hạng {R["rank"]}/{R["n"]}, ổn định {num(R["stab"], 2)}'
                  f'{"" if f in {e["feature"] for x in case["specialist_reports"] for e in x["top_evidence"]} else " · Board không được xem SHAP này"})</span>')
        cards.append(f"""
    <div class="ccard">
      <h4><code>{f}</code>{f' <span class="mut">· {H.escape(FEATURE_NOTES[f])}</span>' if FEATURE_NOTES.get(f) else ""}</h4>
      <p class="step">agent nói <span class="v">{"bằng chứng hội tụ" if r.part == "converging" else "bằng chứng ngược" if r.part == "conflicting" else r.part}</span></p>
      <p class="q">«{q}»</p>
      {_strip_raw_wide(ref, ctrl_out[f].to_numpy(), adhd_all[f].to_numpy(), v, sid)}
      <p class="step">1 · có bịa không? <span class="v" style="color:{c1}">{t1}</span></p>
      <div class="box" style="--cc:{c1}"><p class="ln">Agent: z = {zf(zg)} · dữ liệu: trẻ {pos}</p>
        <p class="mut">{H.escape(why)}</p></div>
      <p class="step">2 · suy luận có đúng? <span class="v" style="color:{c2}">{t2}</span></p>
      <div class="box" style="--cc:{c2}"><p class="ln">Agent suy ra: <b>{arrow[a_dir]}</b></p>
        <p class="ln">Dữ liệu: {grp} (AUC {num(R["auc"], 2)}) → trẻ {"cao" if side > 0 else "thấp"} thì
          <b>{arrow[data_dir]}</b>{" · yếu" if weak else ""}</p>
        <p class="ln">{rf_txt}</p></div>
    </div>""")
    return f"""
<section class="slide">
  {CLAIM_CSS}
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Theo từng claim của agent · trẻ {sid} ({"ADHD" if case["label"] == 1 else "Ctrl"}) ·
     {H.escape(label)} · kết luận cuối: {RISK.get(final_level, final_level)}</span></p>
  <div class="ccsum">
    <div><b>1 · Agent có bịa không?</b> So câu agent với raw data của trẻ.<br>
      <b class="big" style="color:{OK if n_fab == 0 else BAD}">{len(cards) - n_fab}/{len(cards)}</b> claim đúng dữ liệu</div>
    <div><b>2 · Suy luận có đúng so với tự xem dữ liệu?</b> Agent suy ra nguy cơ ↑/↓, so với xu hướng ADHD vs Ctrl
      trong dữ liệu train và hướng SHAP của RF.<br>
      <b class="big" style="color:{OK if n_ok == n_rs else BAD}">{n_ok}/{n_rs}</b> suy luận khớp dữ liệu</div>
  </div>
  {_overall_banner(overall)}
  <div class="ccg">{"".join(cards)}</div>
  <p class="sub" style="margin-top:4px">xanh đặc / rỗng = Ctrl fold train / bucket test · cam = ADHD · gạch màu = trung vị ·
     AUC trên fold train (không có trẻ {sid}), |AUC − 0,5| &lt; 0,1 = không đủ kết luận · agent suy ra ↑/↓ theo câu, hoặc theo
     mục hội tụ / ngược của báo cáo</p>
  {_foot("features.csv · claims_audit.csv · RF: agents/specialist.py fit_agent (cùng seed / bucket) · SHAP TreeExplainer")}
</section>"""


# ------------------------------------------------------------------ các bước giảm phóng đại

STAGES = Path("outputs/exp_mas_trace_macdys/audit_stages.json")
STAGE_DESC = {
    "z TB/SD": "Specialist tính z bằng TB/SD trên ~18 Ctrl fold train",
    "z rank": "z theo vị trí trong nhóm chuẩn (rank) — chặn z thổi phồng ở đuôi",
    "①②": "tách data_deviation / shap_direction · câu định vị sinh theo z",
    "③": "quy tắc diễn đạt theo |z| cho Board · Critic thấy z và kiểm claim bằng luật",
    "③ + vòng sửa": "sau Board-final, kiểm claim lại; còn sai thì sửa câu chữ tối đa 2 vòng (khoá nhãn)",
    "Bản cuối (EN)": "toàn bộ đầu vào / đầu ra LLM bằng tiếng Anh · kiểm ngôn ngữ và nhóm so sánh trong vòng sửa",
}


MODELS = Path("outputs/exp_mas_trace_macdys/audit_models.json")


def _models_table() -> str:
    """So độ trung thực của lời giải thích giữa các model, cùng bản cuối, cùng seed."""
    if not MODELS.exists():
        return ""
    D = json.loads(MODELS.read_text())
    pct = lambda x: f"{x:.0%}"  # noqa: E731
    rows = "".join(
        f'<tr><td>{H.escape(m["name"])}</td><td class="n">{m["n"]}</td><td class="n">{pct(m["ok"])}</td>'
        f'<td class="n">{pct(m["bad"])}</td><td class="n">{pct(m["warn"])}</td>'
        f'<td class="n">{m["strong"]} ({pct(m["strong_weak"])})</td>'
        f'<td class="n">{format(m.get("foreign", 0), ".1%").replace(".", ",")}</td>'
        f'<td class="n">{n4(float(np.mean(m["acc"])))}</td></tr>' for m in D["models"])
    return (f'<table class="acad" style="margin-top:6px"><thead><tr><th>Bản cuối · seed {D["seed"]}</th><th class="n">Mệnh đề</th>'
            f'<th class="n">✓</th><th class="n">❌</th><th class="n">⚠</th><th class="n">Câu cường điệu (khi |z|&lt;1)</th>'
            f'<th class="n">Câu ngoại ngữ</th><th class="n">Accuracy</th></tr></thead><tbody>{rows}</tbody></table>'
            f'<p class="cap">Cùng bản cuối, cùng 50 trẻ — so giữa các model LLM</p>')


def slide_fix_stages() -> str:
    """Cấu hình cuối để giảm phóng đại trong lời giải thích: gồm gì, và kết quả ra sao."""
    if not STAGES.exists():
        return ""
    D = json.loads(STAGES.read_text())
    first, st = D["stages"][0], D["stages"][-1]
    err0 = round((1 - first["ok"]) * first["n"]); err1 = round((1 - st["ok"]) * st["n"])
    pct = lambda x: f"{x:.0%}"  # noqa: E731
    return f"""
<section class="slide">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Cấu hình cuối — giảm phóng đại trong lời giải thích của agent</span></p>
  <div class="row">
    <div class="note" style="flex:1.1">
      <h3 style="margin-bottom:6px">Cấu hình cuối gồm</h3>
      <ul style="margin:0">
        <li><b>Specialist tính z theo vị trí</b> trong nhóm Ctrl tham chiếu (rank) — không thổi phồng z ở đuôi phân bố.</li>
        <li><b>Tách hai loại thông tin</b> đưa cho Board: giá trị của trẻ so với nhóm chứng (cao / thấp / bình thường, z,
          "cao hơn k/n trẻ Ctrl") và tác động lên điểm nguy cơ (SHAP) — không còn trường <code>direction</code> dễ đọc nhầm.</li>
        <li><b>Câu mô tả sinh theo z</b>, đúng chiều; |z| &lt; 0,5 ghi "trong dải bình thường".</li>
        <li><b>Board có quy tắc diễn đạt theo |z|</b>: chỉ |z| ≥ 1,5 mới được dùng từ mạnh; không gộp đặc trưng khác chiều;
          không thêm cơ chế sinh lý ngoài bằng chứng.</li>
        <li><b>Critic thấy z và kiểm từng câu bằng luật</b>: sai chiều, nêu bất thường khi bình thường, từ quá mạnh,
          sai nhóm so sánh, lẫn ngôn ngữ.</li>
        <li><b>Vòng sửa có kiểm tra</b>: câu còn lệch được đưa lại cho Board viết lại, tối đa 2 vòng, khoá nhãn.</li>
        <li><b>Toàn bộ đầu vào / đầu ra LLM bằng tiếng Anh.</b></li>
      </ul>
    </div>
    <div style="flex:1;display:flex;flex-direction:column;gap:10px">
      <table class="acad">
        <thead><tr><th>MAS + Nemotron · {len(D["tags"])} seed × 50 trẻ</th><th class="n">Cấu hình cuối</th></tr></thead>
        <tbody>
          <tr><td>Câu khớp dữ liệu gốc (✓)</td><td class="n"><b>{pct(st["ok"])}</b></td></tr>
          <tr><td>Câu nói ngược chiều / sai số (❌)</td><td class="n"><b>{pct(st["bad"])}</b></td></tr>
          <tr><td>Câu phóng đại (⚠)</td><td class="n"><b>{pct(st["warn"])}</b></td></tr>
          <tr><td>Từ cường điệu khi |z| &lt; 1</td><td class="n"><b>{pct(st["strong_weak"])}</b></td></tr>
          <tr><td>Câu lẫn ngôn ngữ khác</td><td class="n"><b>{format(st.get("foreign", 0), ".0%")}</b></td></tr>
          <tr><td>Gọi sai nhóm so sánh</td><td class="n"><b>{st.get("wrongref", 0)}</b></td></tr>
          <tr><td>Accuracy</td><td class="n"><b>{n4(float(np.mean(st["acc"])))}</b></td></tr>
        </tbody>
      </table>
      <p class="sub">So với ban đầu: câu sai / phóng đại <b>{err0} → {err1}</b> ({1 - first["ok"]:.0%} → {1 - st["ok"]:.0%} số mệnh đề);
        accuracy gần như không đổi ({n4(float(np.mean(first["acc"])))} → {n4(float(np.mean(st["acc"])))}).</p>
    </div>
  </div>
  {_models_table()}
  {_foot("scripts/exp_audit_compare.py · mọi mệnh đề chấm bằng bộ đối chiếu với dữ liệu gốc · outputs/KET_QUA_MAS_MACDYS.md")}
</section>"""


# ------------------------------------------------------------------ slide 11: agent chọn / bỏ đặc trưng nào

SEL_CSS = """<style>
  table.sel{border-collapse:collapse;width:100%;font-size:11.5px;background:var(--card);font-variant-numeric:tabular-nums}
  table.sel th,table.sel td{border-bottom:1px solid #E3DED3;padding:2px 6px;vertical-align:middle;text-align:left}
  table.sel th{background:#EDEAE2;font-size:11px}
  table.sel tr.ch td{background:#F4F1EA;font-weight:700;font-size:11.5px;padding:3px 6px}
  table.sel td.v{white-space:nowrap;font-weight:700}
  table.sel td.q{color:var(--ink);width:40%;line-height:1.22;font-size:10.8px}
  table.sel td.why{width:22%;font-size:10.5px;line-height:1.22;color:var(--ink)}
  table.sel td.why .v{font-weight:700;font-size:11px}
  table.sel td,table.sel th{padding:1px 5px}
  table.sel td.q div.mut{font-size:10.5px;margin-top:1px}
  table.sel .mut{color:var(--muted)}
  table.sel code{font-size:11px}
  svg.mini{display:block;width:150px;height:22px}
  .selsum{display:flex;gap:10px;margin:0 0 4px}
  .selsum div{flex:1;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:4px 10px;font-size:12.5px}
  .selsum b.big{font-size:17px}
</style>"""

SEL_VERDICT = {"used_ok": ("✓", "#2E9E5B", "dùng đúng chiều"), "used_wrong": ("❌", "#D64541", "dùng ngược chiều"),
               "used_unclear": ("⚠", "#D9822B", "dùng khi dữ liệu không đủ"),
               "used_nodir": ("·", "#5B6A72", "có nhắc, không suy ra chiều"),
               "omit_strong": ("○", "#B5651D", "BỎ bằng chứng mạnh"), "omit_weak": ("·", "#8A949A", "bỏ, bằng chứng yếu")}


def _mini_strip(ctrl, adhd, kid) -> str:
    """Raw data thu nhỏ: Ctrl (xanh) / ADHD (cam), vạch đen = trẻ."""
    c, a = np.asarray(ctrl, float), np.asarray(adhd, float)
    allv = np.concatenate([c, a, [kid]])
    allv = allv[np.isfinite(allv)]
    lo, hi = float(allv.min()), float(allv.max())
    hi = hi if hi > lo else lo + 1
    X = lambda v: 3 + (v - lo) / (hi - lo) * 164  # noqa: E731
    s = ['<svg class="mini" viewBox="0 0 170 26">']
    for y, vals, col in ((7, c, "#6E8FA8"), (19, a, "#C0562F")):
        s += [f'<circle cx="{X(v):.1f}" cy="{y + (j * 7 % 5) - 2}" r="1.7" fill="{col}"/>'
              for j, v in enumerate(vals) if np.isfinite(v)]
    if np.isfinite(kid):
        s.append(f'<line x1="{X(kid):.1f}" x2="{X(kid):.1f}" y1="0" y2="26" stroke="#1F2A30" stroke-width="2"/>')
    s.append("</svg>")
    return "".join(s)


_FEAT_ITEM = re.compile(r"\b(?:pupil|gaze|behav)_[a-z0-9_]+(?![a-z0-9_])(?:\s*\([^()]*\))?")


def compact_quote(clause: str, f: str) -> str:
    """Trích NGUYÊN VĂN mệnh đề của agent về `f`; câu gộp nhiều đặc trưng thì chỉ lược các đặc trưng khác bằng
    «…», giữ phần mở đầu (agent nói gì) và phần kết (chiều / hệ quả). Không diễn giải lại."""
    items = list(_FEAT_ITEM.finditer(clause))
    mine = next((m for m in items if re.match(re.escape(f) + r"(?![a-z0-9_])", m.group(0))), None)
    if mine is None or len(items) <= 1:
        return clause
    head = clause[:items[0].start()].rstrip()
    tail = clause[items[-1].end():].lstrip(" ,;")
    head = re.sub(r"(?:\(\s*(?:e\.g\.,?\s*)?|,)\s*$", "", head).rstrip()
    tail = re.sub(r"^\)\s*", "", tail)
    parts = [head, "…", mine.group(0), "…" if tail else "", tail]
    return " ".join(x for x in parts if x).replace(" … …", " …")


def _hl(text: str, f: str) -> str:
    t = H.escape(text)
    t = re.sub(re.escape(H.escape(f)) + r"(?![a-z0-9_])", f'<b style="background:#FFF3C4">{H.escape(f)}</b>', t)
    return re.sub(r"(z\s*=\s*[+\-−]?\d+[.,]\d+)", r"<b>\1</b>", t)


def _why_sel(r: dict, v: float, ref) -> str:
    """Một câu: raw data của trẻ + xu hướng ADHD ở fold train => dữ liệu chỉ ↑/↓; agent nói gì => kết luận."""
    arrow = {1: "↑", -1: "↓"}
    auc = r["auc"]
    n = len(ref)
    if n and np.isfinite(v):
        below, ties = int((ref < v).sum()), int((ref == v).sum())
        raw = (f"cao hơn {below}/{n} Ctrl" if r["z"] is not None and r["z"] > 0
               else f"thấp hơn {n - below - ties}/{n} Ctrl")
    else:
        raw = "không có dữ liệu so sánh"
    if auc is None:
        trend = "không tính được chiều ADHD"
    elif abs(auc - 0.5) < 0.1:
        trend = "ADHD ≈ Ctrl"
    else:
        trend = f"ADHD thường {'CAO' if auc > 0.5 else 'THẤP'} hơn"
    truth = r["truth"]
    data = (f"⇒ dữ liệu <b>{arrow[truth]}</b>" if truth else
            "⇒ không chỉ chiều" + (" (|z| < 0,5)" if r["points_to"] == "unclear" and auc is not None
                                   and abs(auc - 0.5) >= 0.1 else ""))
    dirs = [d for *_, d, _ in [(m[0], m[1], m[2], m[3]) for m in r["mentions"]] if d is not None]
    said = ("agent không nhắc" if not r["mentions"] else
            f"agent <b>{arrow[dirs[0]]}</b>" if dirs else "agent không nói chiều")
    end = {"used_ok": "khớp", "used_wrong": "NGƯỢC", "used_unclear": "dùng khi dữ liệu không đủ",
           "used_nodir": "không so được", "omit_strong": "bỏ sót bằng chứng mạnh",
           "omit_weak": "bỏ là hợp lý" if truth is None else "bỏ là hợp lý (|z| < 1)"}[r["verdict"]]
    return f"trẻ {raw}; {trend} {data} · {said} → <b>{end}</b>"


def slide_evidence_selection(case: dict, truth_case: dict, label: str, row: pd.Series, overall: dict = None) -> str:
    """16 ứng viên của 3 kênh: agent chọn cái nào, bỏ cái nào, lựa chọn có hợp với dữ liệu không."""
    from scripts._bench import load_features
    from scripts.evidence_selection import PART_VI, case_usage, summarize
    sid = int(case["subject_id"])
    level = case["board_final"]["final_risk_level"]
    rows = case_usage(case, truth_case)
    df_all = load_features(FEATURES)[0]
    ctrl, adhd = df_all[df_all.label == 0], df_all[df_all.label == 1]
    rf = rf_view(case)
    ref_ctrl = train_ctrl_norms(case)   # Ctrl fold train — nhóm mà z của Specialist so với
    zf = lambda z: "—" if z is None or not np.isfinite(z) else f"{z:+.2f}".replace(".", ",")  # noqa: E731
    arrow = {1: "↑", -1: "↓"}
    body, ch = [], None
    for r in rows:
        if r["channel"] != ch:
            ch = r["channel"]
            body.append(f'<tr class="ch"><td colspan="6">{ch}</td></tr>')
        f = r["feature"]
        v = float(row.get(f, np.nan))
        icon, col, name = SEL_VERDICT[r["verdict"]]
        side = ""
        if r["verdict"] == "omit_strong":
            side = " · ủng hộ kết luận" if r["supports"] else " · <b>chống kết luận</b>"
        pt = {"higher_risk": "ADHD-like ↑", "lower_risk": "không ADHD-like ↓", "unclear": "không rõ chiều"}.get(
            r["points_to"], "—")
        auc = "" if r["auc"] is None else f" · AUC {r['auc']:.2f}".replace(".", ",")
        sh = rf.get(f, {}).get("shap", np.nan)
        src = {"top": f"SHAP #{r['shap_rank']}", "loc": "localized", "top+loc": f"SHAP #{r['shap_rank']} + loc"}[r["src"]]
        if r["mentions"]:
            # phần GIẢI THÍCH trước, rồi danh sách hội tụ / ngược; mỗi mục một lần, tối đa 2
            order = {"rationale": 0, "converging": 1, "conflicting": 1}
            ms = sorted(r["mentions"], key=lambda m: order.get(m[0], 2))
            seen, lines = set(), []
            for part, cl, d, whole in ms:
                if part in seen or len(lines) == 1:
                    continue
                seen.add(part)
                lines.append(f'<div class="{"" if not lines else "mut"}"><b>{PART_VI.get(part, part)}</b>'
                             f'{" " + arrow[d] if d else ""}: «{_hl(compact_quote(whole.rstrip("."), f), f)}»</div>')
            said = "".join(lines)
        else:
            said = '<span class="mut">không nhắc</span>'
        body.append(
            f'<tr><td><code>{f}</code><br><span class="mut">{src}</span></td>'
            f'<td>{_mini_strip(ctrl[f].to_numpy(), adhd[f].to_numpy(), v)}</td>'
            f'<td style="white-space:nowrap">z {zf(r["z"])}{auc}<br><span class="mut">{pt}</span></td>'
            f'<td style="white-space:nowrap">{"—" if not np.isfinite(sh) else f"{sh:+.3f}".replace(".", ",") + " " + arrow[1 if sh > 0 else -1]}</td>'
            f'<td class="q">{said}</td>'
            f'<td class="why"><span class="v" style="color:{col}">{icon} {name}{side}</span><br>'
            f'{_why_sel(r, v, ref_ctrl[f].dropna().to_numpy() if f in ref_ctrl else np.array([]))}</td></tr>')
    s = summarize(pd.DataFrame(rows))

    def agg(o):
        if not o:
            return ""
        b, a = o["before"], o["after"]
        pc = lambda x, n: f"{x / n * 100:.0f}%" if n else "—"  # noqa: E731
        return (f'<div><b>Cả 50 trẻ</b> (workflow cũ → hiện tại): mỗi trẻ ~{a["candidates"] / 50:.0f} ứng viên · '
                f'dùng {b["used"] / 50:.1f} → {a["used"] / 50:.1f} · dùng <b>ngược chiều</b> {b["used_wrong"]} → '
                f'<b>{a["used_wrong"]}</b> · dùng đúng {pc(b["used_ok"], b["used"])} → <b>{pc(a["used_ok"], a["used"])}</b>'
                f' số lần dùng · bỏ bằng chứng mạnh {pc(b["omit_strong"], b["strong"])} → {pc(a["omit_strong"], a["strong"])}'
                f' (chống kết luận {b["omit_strong_against"]} → {a["omit_strong_against"]})</div>')
    return f"""
<section class="slide">
  {SEL_CSS}
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>{s["candidates"]} đặc trưng ứng viên của 3 kênh — agent chọn gì, bỏ gì, có hợp với dữ liệu
     không? · trẻ {sid} ({"ADHD" if case["label"] == 1 else "Ctrl"}) · {H.escape(label)} · kết luận: {RISK.get(level, level)}</span></p>
  <div class="selsum">
    <div><b>Trẻ {sid}:</b> dùng <b class="big">{s["used"]}/{s["candidates"]}</b> · đúng chiều {s["used_ok"]} · ngược
      {s["used_wrong"]} · dùng khi không đủ dữ liệu {s["used_unclear"]} · <b style="color:#B5651D">bỏ {s["omit_strong"]}/{s["strong"]}
      bằng chứng mạnh</b> ({s["omit_strong_support"]} ủng hộ, {s["omit_strong_against"]} chống kết luận)</div>
    {agg(overall)}
  </div>
  <table class="sel">
    <thead><tr><th>Đặc trưng · nguồn</th><th>Raw data (xanh Ctrl / cam ADHD / vạch = trẻ)</th><th>z · chiều ADHD (fold train)</th>
      <th>SHAP RF</th><th>Agent nói gì (nguyên văn)</th><th>Đánh giá · vì sao</th></tr></thead>
    <tbody>{"".join(body)}</tbody>
  </table>
  <p class="sub" style="margin-top:4px">Ứng viên = mọi đặc trưng Specialist đưa Board (3 top SHAP + 3 localized mỗi kênh) · mạnh =
     chiều ADHD đáng tin và |z| ≥ 1 · "nhắc" = báo cáo cuối viết đúng tên đặc trưng (diễn đạt bằng lời không tính).</p>
  {_foot(f"scripts/evidence_selection.py · {Path(FEATURES).name} · RF fit lại cùng seed / bucket · báo cáo cuối của Board sau Critic")}
</section>"""
