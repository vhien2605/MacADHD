"""Sinh slide 29 (benchmark phương pháp từ tài liệu) từ outputs/exp_lit_bench/summary.csv."""
from pathlib import Path
import re
import pandas as pd

DECK = Path("outputs/bao_cao_slide.html")
S = pd.read_csv("outputs/exp_lit_bench/summary.csv").set_index("config")
CONF = pd.read_csv("outputs/exp_lit_confirm6079/summary.csv").set_index("config")


def f(v, nd=3):
    return f"{v:.{nd}f}".replace(".", ",")


def sd(r, k):
    return f"{f(r[k])} <span class=sdv>± {f(r[k + '_sd'])}</span>"


def pv(p):
    return "&lt;0,001" if p < 0.001 else f(p, 3)


def delta(r, k):
    if pd.isna(r.get(f"d_{k}")):
        return "—"
    d, p = r[f"d_{k}"], r[f"p_{k}"]
    cls = " class=up" if d > 0 and p < 0.05 else (" class=down" if d < 0 and p < 0.05 else "")
    return f"<span{cls}>{'+' if d >= 0 else '−'}{f(abs(d))}</span>"


def row(name, labels, hi=False):
    r = S.loc[name]
    labels = [labels] if isinstance(labels, str) else labels
    cells = [sd(r, "acc"), sd(r, "f1"), sd(r, "auc"), delta(r, "acc"), delta(r, "f1"), delta(r, "auc"),
             "—" if pd.isna(r.get("p_auc")) else pv(r["p_auc"]),
             "—" if pd.isna(r.get("wins_auc")) else r["wins_auc"]]
    cls = ' class="hi"' if hi else ""
    return f"<tr{cls}>" + "".join(f"<td>{l}</td>" for l in labels) + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


NUM = ("<th>Accuracy</th><th>F1</th><th>AUC</th><th>ΔAcc</th><th>ΔF1</th><th>ΔAUC</th>"
       "<th>p (AUC)</th><th>Thắng</th>")
HEAD1 = "<thead><tr><th>Agent (nguồn đặc trưng) · model</th>" + NUM + "</tr></thead>"
HEAD2 = "<thead><tr><th>MAS = Pupil + Gaze + Behavioral</th>" + NUM + "</tr></thead>"
SEC = '<tr class="sec"><td colspan="9">{}</td></tr>'

DK, WV, LV = "Das &amp; Khanna 2021", "Vimalajeewa 2022", "Papanikolaou 2024"
pn = {"P0": "Pupil (cũ)",
      "P1": f"Pupil (cũ + {DK})",
      "P2": f"Pupil (cũ + {WV})",
      "P3": f"Pupil (cũ + {DK} + {WV})",
      "P4": f"Pupil (chỉ {DK})",
      "P5": f"Pupil (chỉ {WV})"}
gn = {"G0": "Gaze (cũ)",
      "G1": f"Gaze (cũ + {LV})",
      "G2": f"Gaze (cũ + {LV}) · LR",
      "G3": f"Gaze (chỉ {LV}) · LR",
      "G4": f"Gaze (chỉ {LV})"}
# model của từng biến thể khi khác RF (RF là model hiện tại nên không ghi)
pm = {"P4": " · SVM", "P5": " · SVM"}
# Chỉ so "cũ" với "chỉ paper" (đúng phương pháp và model của bài) — không mix đặc trưng
pupil = [(k, f"<b>{pn[c]}</b>{pm.get(c, '')}", c == "P0") for c, k in
         [("P0", "P0 Pupil hiện tại"), ("P4", "P4 Pupil = Das&Khanna · SVM"), ("P5", "P5 Pupil = Wavelet · SVM")]]
gaze = [(k, f"<b>{gn[c]}</b>", c == "G0") for c, k in
        [("G0", "G0 Gaze hiện tại"), ("G3", "G3 Gaze = Lévy · LR")]]


def mrow(pk, gk, hi=False):
    lab = f"{pn[pk]}{pm.get(pk, '')} + {gn[gk]} + Behavioral (cũ)"
    for src in (DK, WV, LV):
        lab = lab.replace(src, f"<b>{src}</b>")
    return row(f"S {pk}×{gk}", lab, hi)


mas = [SEC.format("Hệ cũ"), mrow("P0", "G0", True),
       SEC.format("Chỉ đổi Pupil agent"), mrow("P4", "G0"), mrow("P5", "G0"),
       SEC.format("Chỉ đổi Gaze agent"), mrow("P0", "G3"),
       SEC.format("Đổi cả hai"), mrow("P4", "G3"), mrow("P5", "G3")]

c0, c6 = CONF.loc["S0 MAS hiện tại"], CONF.loc["S6 Gaze = Lévy · LR"]
confirm = (f"Kiểm lại trên 20 seed chưa dùng (60–79), Pupil (cũ) + Gaze (chỉ Papanikolaou 2024) · LR + Behavioral (cũ): Acc {f(c0.acc)} → {f(c6.acc)} · "
           f"F1 {f(c0.f1)} → {f(c6.f1)} · AUC {f(c0.auc)} → {f(c6.auc)}, thắng {c6.wins}.")
best = S.loc["S P0×G3"]

# (4) WISC vào Behavioral agent — outputs/exp_wisc_behav/summary.csv (scripts/exp_wisc_behav.py)
WB = pd.read_csv("outputs/exp_wisc_behav/summary.csv")


def wrow(level, cfg_, label, hi=False):
    r = WB[(WB.level == level) & (WB.config == cfg_)].iloc[0]
    cells = [sd(r, "acc"), sd(r, "f1"), sd(r, "auc"), delta(r, "acc"), delta(r, "f1"), delta(r, "auc"),
             "—" if pd.isna(r.get("p_auc")) else pv(r["p_auc"]),
             "—" if pd.isna(r.get("wins_auc")) else r["wins_auc"]]
    cls = ' class="hi"' if hi else ""
    return f"<tr{cls}><td>{label}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


wisc_rows = "".join([
    SEC.format("Behavioral agent riêng"),
    wrow("agent", "B0", "<b>Behavioral (cũ)</b> · 34 đặc trưng hành vi từ task", True),
    wrow("agent", "B1", "<b>Behavioral (cũ + WISC)</b> · + 22 chỉ số WISC-III"),
    SEC.format("MAS — chỉ Behavioral thay đổi"),
    wrow("mas", "B0", "Pupil (cũ) + Gaze (cũ) + Behavioral (cũ)", True),
    wrow("mas", "B1", "Pupil (cũ) + Gaze (cũ) + <b>Behavioral (cũ + WISC)</b>"),
])
wa = WB[(WB.level == "agent") & (WB.config == "B1")].iloc[0]
wm = WB[(WB.level == "mas") & (WB.config == "B1")].iloc[0]

html = f'''<!-- LIT:BEGIN -->
<section class="slide alt">
  <style>
    .lit table.mini td,.lit table.mini th{{padding:3px 7px}}
    .lit .sdv{{color:#8A949A;font-size:.85em}} .lit i{{color:var(--muted);font-style:normal}}
    .lit .up{{color:#2E6F6B;font-weight:700}} .lit .down{{color:#C0562F}}
    .lit tr.sec td{{background:#EDEAE2;font-weight:600;text-align:left;font-size:.92em}}
  </style>
  <div class="lit" style="display:flex;flex-direction:column;gap:12px">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <h2>Benchmark phương pháp từ các bài cùng dataset: Pupil, Gaze và MAS</h2>
  <div class="row" style="gap:10px">
    <div class="note" style="flex:1;padding:10px 14px"><p style="font-size:13px;line-height:1.45">
      <b>Nguồn đặc trưng</b><br>
      <b>cũ</b> = đặc trưng hiện có của agent (Pupil 37 · Gaze 50 · Behavioral 34), model RandomForest<br>
      <b>chỉ paper</b> = bỏ hẳn đặc trưng cũ, dùng đúng đặc trưng và model của bài (không trộn với đặc trưng cũ)<br>
      <b>Das &amp; Khanna 2021</b> → Pupil: 804 đặc trưng thống kê đường cong đồng tử (tốc độ giãn, entropy, Fourier…), giữ 9 tốt nhất (ANOVA)<br>
      <b>Vimalajeewa 2022</b> → Pupil: độ dốc phổ wavelet (độ "đều" của tín hiệu) trên từng đoạn 1 s, giữ 6 đoạn tốt nhất (Fisher)<br>
      <b>Papanikolaou 2024</b> → Gaze: 5 đặc trưng số mũ Lévy α của bước nhảy ánh nhìn (α thấp = mắt hay nhảy xa)</p></div>
    <div class="note" style="flex:1;padding:10px 14px"><p style="font-size:13px;line-height:1.45">
      <b>Cách đọc bảng</b><br>
      <b>RF / SVM / LR</b> = RandomForest (model hiện tại) / Support Vector Machine / Logistic Regression<br>
      <b>Δ</b> = chênh so với dòng "hiện tại" (xanh: tốt hơn có ý nghĩa, cam: kém hơn có ý nghĩa) · <b>p</b>: Wilcoxon theo cặp seed ·
      <b>Thắng</b>: số seed có AUC cao hơn hiện tại<br>
      5-fold theo Subject × 20 seed (40–59), TB ± SD; chọn đặc trưng chạy lại trong mọi fold</p></div>
  </div>

  <h3>(1) Pupil agent riêng</h3>
  <table class="mini">{HEAD1}<tbody>{"".join(row(k, v, h) for k, v, h in pupil)}</tbody></table>

  <h3>(2) Gaze agent riêng</h3>
  <table class="mini">{HEAD1}<tbody>{"".join(row(k, v, h) for k, v, h in gaze)}</tbody></table>

  <h3>(3) MAS — gộp 3 agent (median–MAD + sum rule + Youden), Behavioral giữ nguyên</h3>
  <table class="mini">{HEAD2}<tbody>{"".join(mas)}</tbody></table>

  <h3>(4) Đưa WISC vào Behavioral agent</h3>
  <table class="mini"><thead><tr><th>Cấu hình</th>{NUM}</tr></thead><tbody>{wisc_rows}</tbody></table>
  <p class="sub">WISC-III: 22 chỉ số (13 subtest, 2 điểm thô, 3 IQ, 4 chỉ số nhóm) từ một bài test thần kinh – tâm lý riêng, không phải tín hiệu eye-tracking.
    Behavioral agent: AUC +{f(wa.d_auc)} (p = {pv(wa.p_auc)}, {wa.wins_auc}); Acc +{f(wa.d_acc)} (p = {pv(wa.p_acc)}) và F1 +{f(wa.d_f1)} (p = {pv(wa.p_f1)}) — không có ý nghĩa.
    MAS: AUC +{f(wm.d_auc)} (p = {pv(wm.p_auc)}), Acc +{f(wm.d_acc)} (p = {pv(wm.p_acc)}).
    → WISC chỉ nhích nhẹ AUC, không cải thiện được nhãn cuối; lợi ích quá nhỏ so với chi phí làm thêm một bài test thần kinh – tâm lý.</p>

  <div class="row">
    <div class="note warm" style="flex:1"><p><b>Pupil theo bài không giúp.</b> Pupil (chỉ Das &amp; Khanna 2021) AUC {f(S.loc["P4 Pupil = Das&Khanna · SVM"].auc)},
      Pupil (chỉ Vimalajeewa 2022) {f(S.loc["P5 Pupil = Wavelet · SVM"].auc)} ≈ ngẫu nhiên — đều thấp hơn Pupil (cũ) {f(S.loc["P0 Pupil hiện tại"].auc)} (p &lt; 0,001)
      và kéo MAS xuống. Số của hai bài (AUROC 0,856; acc 84,3%) không tái hiện được khi chọn đặc trưng trong fold.</p></div>
    <div class="note" style="flex:1"><p><b>Gaze mới giúp, khi dùng đúng như bài</b> — Gaze (chỉ Papanikolaou 2024) · LR: Gaze agent AUC
      {f(S.loc["G0 Gaze hiện tại"].auc)} → {f(S.loc["G3 Gaze = Lévy · LR"].auc)}; MAS Acc {f(S.loc["S P0×G0"].acc)} → {f(best.acc)},
      F1 {f(S.loc["S P0×G0"].f1)} → {f(best.f1)}, AUC {f(S.loc["S P0×G0"].auc)} → {f(best.auc)} ({best.wins_auc}).
      Đổi cả hai thì kém hơn chỉ đổi Gaze. {confirm}</p></div>
  </div>
  <div class="foot"><span>core/lit_features.py · scripts/exp_lit_methods.py · scripts/slide_lit_bench.py · outputs/exp_lit_bench/summary.csv</span><span>29 / 29</span></div>
  </div>
</section>
<!-- LIT:END -->'''

deck = DECK.read_text()
deck = re.sub(r"<!-- LIT:BEGIN -->.*?<!-- LIT:END -->", lambda m: html, deck, flags=re.S)
DECK.write_text(deck)
print("ok", len(mas))
