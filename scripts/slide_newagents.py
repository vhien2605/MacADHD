"""Sinh slide 30 — hệ MAS mới đưa vào code thật, chạy MAS có LLM (Nemotron, seed 40).

  Hệ cũ : Pupil (cũ) + Gaze (cũ) + Behavioral (cũ)                         tag nemotron_fullev2_samecode
  Hệ mới: Pupil (cũ) + Gaze (chỉ Papanikolaou 2024) · LR + Behavioral (cũ + WISC)   tag nemotron_fullev2_newagents
          (MASADHD_GAZE=levy, data/processed/features_v2.csv)
Cả hai cùng cờ fullev2 (MASADHD_FULL_EVIDENCE=1 MASADHD_ADHD_DIRECTION=1 MASADHD_BOARD_MODE=macdys).
Kèm bảng tầng luật 20 seed (scripts/exp_newagents_rule.py). Ghi giữa marker NEWSYS:BEGIN / NEWSYS:END,
ngay sau slide 29 (LIT:END), rồi đánh lại số trang.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.make_slides_audit import renumber  # noqa: E402

DECK = Path("outputs/bao_cao_slide.html")
RUNS = Path("outputs/exp_mas_trace_macdys")
OLD, NEW = "nemotron_fullev2_samecode", "nemotron_fullev2_newagents"
AGENT_VI = {"Pupillometry": "Pupil", "Oculomotor": "Gaze", "Behavioral": "Behavioral"}


def f(v, nd=3):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}".replace(".", ",")


def sgn(v):
    return f"{'+' if v >= 0 else '−'}{f(abs(v))}"


def load(tag):
    cs = json.loads((RUNS / tag / "cases.json").read_text())
    summ = json.loads((RUNS / tag / "summary.json").read_text())
    y = np.array([int(c["label"]) for c in cs.values()])
    hi = lambda lv: int(lv == "high_risk")
    wr = np.array([c["board_final"]["weighted_risk"] for c in cs.values()])
    res = {}
    for ag in AGENT_VI:
        reps = [next(r for r in c["specialist_reports"] if r["agent_name"] == ag) for c in cs.values()]
        lab = np.array([hi(r["predicted_label"]) for r in reps]); sc = np.array([r["risk_score"] for r in reps])
        res[ag] = (accuracy_score(y, lab), f1_score(y, lab), roc_auc_score(y, sc))
    for key, field in (("rule", "rule_risk_level"), ("draft", None), ("final", None)):
        if key == "rule":
            lab = np.array([hi(c["rule_risk_level"]) for c in cs.values()])
        else:
            lab = np.array([hi(c[f"board_{key}"]["final_risk_level"]) for c in cs.values()])
        res[key] = (accuracy_score(y, lab), f1_score(y, lab), roc_auc_score(y, wr))
    res["final_labels"] = {k: hi(c["board_final"]["final_risk_level"]) for k, c in cs.items()}
    res["y"] = {k: int(c["label"]) for k, c in cs.items()}
    res["fallback"] = sum(c.get("board_draft_source") != "llm" or c.get("critic_source") != "llm" for c in cs.values())
    res["summ"], res["n"] = summ, len(cs)
    return res


O, N = load(OLD), load(NEW)
assert O["n"] == N["n"] == 50, (O["n"], N["n"])
both = O["final_labels"].keys()
fixed = sum(O["final_labels"][k] != O["y"][k] and N["final_labels"][k] == N["y"][k] for k in both)
broke = sum(O["final_labels"][k] == O["y"][k] and N["final_labels"][k] != N["y"][k] for k in both)

# hợp nhất ĐÚNG như hệ thật (phân vị + ngưỡng 0,5) — scripts/exp_newagents_rule_sys.py; seed 40 khớp hệ thật
R = pd.read_csv("outputs/exp_newagents/rule_sys_summary.csv").set_index("config")
RB = pd.read_csv("outputs/exp_newagents/rule_summary.csv").set_index("config")   # khung benchmark slide 29


def tr(label, o, n, hi=False):
    cells = "".join(f"<td>{f(a)} → <b>{f(b)}</b> <span class=dl>({sgn(b - a)})</span></td>" for a, b in zip(o, n))
    return f'<tr{" class=hi" if hi else ""}><td>{label}</td>{cells}</tr>'


agent_rows = "".join(tr(f"{AGENT_VI[a]} agent" + (" <i>(cũ → chỉ Papanikolaou 2024 · LR)</i>" if a == "Oculomotor"
                        else " <i>(cũ → cũ + WISC)</i>" if a == "Behavioral" else " <i>(không đổi)</i>"), O[a], N[a])
                     for a in AGENT_VI)
mas_rows = (tr("MAS tầng luật <i>(sum rule, không LLM)</i>", O["rule"], N["rule"])
            + tr("MAS · Board nháp (LLM)", O["draft"], N["draft"])
            + tr("<b>MAS · báo cáo cuối</b> <i>(Board + Critic, LLM)</i>", O["final"], N["final"], hi=True))
so, sn = O["summ"], N["summ"]
beh = [("Board-LLM lật nhãn của luật", "llm_flipped_rule"), ("Critic đổi nhãn (nháp → cuối)", "critic_changed_label"),
       ("Critic yêu cầu sửa", "verdict_revise")]
beh_rows = "".join(f"<tr><td>{lab}</td><td>{so[k]}/50</td><td>{sn[k]}/50</td></tr>" for lab, k in beh)
beh_rows += f"<tr><td>Ca rơi về luật (LLM lỗi)</td><td>{O['fallback']}/50</td><td>{N['fallback']}/50</td></tr>"


def rr(cfg, label, hi=False):
    r = R.loc[cfg]
    pa = lambda p: "&lt;0,001" if p < 0.001 else f(p)
    d = "" if pd.isna(r.get("d_acc")) else (f"<td>{sgn(r.d_acc)} (p {pa(r.p_acc)})</td><td>{sgn(r.d_auc)} (p "
                                            f"{pa(r.p_auc)})</td><td>{r.wins_acc} · {r.wins_auc}</td>")
    d = d or "<td>—</td><td>—</td><td>—</td>"
    return (f'<tr{" class=hi" if hi else ""}><td>{label}</td><td>{f(r.acc)} ± {f(r.acc_sd)}</td>'
            f"<td>{f(r.f1)} ± {f(r.f1_sd)}</td><td>{f(r.auc)} ± {f(r.auc_sd)}</td>{d}</tr>")


rule_rows = (rr("MAS old", "Hệ cũ") + rr("MAS gaze", "Chỉ đổi Gaze → chỉ Papanikolaou 2024 · LR")
             + rr("MAS behav", "Chỉ đổi Behavioral → cũ + WISC") + rr("MAS new", "<b>Hệ mới</b> (đổi cả hai)", hi=True))

d_acc = N["final"][0] - O["final"][0]
html = f'''<!-- NEWSYS:BEGIN -->
<section class="slide">
  <style>
    .ns table.mini td,.ns table.mini th{{padding:4px 8px}} .ns i{{color:var(--muted);font-style:normal}}
    .ns .dl{{color:#8A949A;font-size:.85em}}
  </style>
  <div class="ns" style="display:flex;flex-direction:column;gap:12px">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <h2>Hệ MAS mới trong code thật — chạy đủ LLM (Nemotron)</h2>
  <div class="rot">
    <div><div class="lab">Pupil agent</div><div class="m">giữ nguyên</div><div class="s">37 đặc trưng · RF</div></div>
    <div><div class="lab">Gaze agent</div><div class="m">chỉ Papanikolaou 2024</div><div class="s">5 đặc trưng Lévy · Logistic Regression</div></div>
    <div><div class="lab">Behavioral agent</div><div class="m">cũ + WISC</div><div class="s">34 đặc trưng task + 22 chỉ số WISC-III · RF</div></div>
    <div><div class="lab">Board · Critic</div><div class="m">không đổi</div><div class="s">Nemotron-3-Super-120B · cấu hình fullev2</div></div>
  </div>

  <h3>(1) MAS có LLM — seed 40, 50 trẻ, 5-fold theo Subject <span style="font-weight:400;color:var(--muted)">(hệ cũ → hệ mới)</span></h3>
  <table class="mini"><thead><tr><th>Mức</th><th>Accuracy</th><th>F1</th><th>AUC</th></tr></thead>
    <tbody>{agent_rows}{mas_rows}</tbody></table>
  <p class="sub">AUC của các dòng MAS tính trên điểm hợp nhất <code>weighted_risk</code> (LLM chỉ chốt nhãn) — cùng định nghĩa slide 16.
    Hệ cũ chạy lại trên đúng code này: trùng 181/181 lời gọi LLM đã lưu, nhãn khớp 50/50 với kết quả trước đây.
    So với hệ cũ, báo cáo cuối của hệ mới sửa đúng {fixed} trẻ, làm sai {broke} trẻ.</p>

  <div class="row" style="align-items:flex-start">
  <div style="flex:1;min-width:300px">
  <h3>(2) Hành vi của Board và Critic</h3>
  <table class="mini"><thead><tr><th>Seed 40 · 50 trẻ</th><th>Hệ cũ</th><th>Hệ mới</th></tr></thead><tbody>{beh_rows}</tbody></table>
  </div>
  <div style="flex:1.6;min-width:360px">
  <h3>(3) Tầng luật như hệ thật, 20 seed (40–59) <span style="font-weight:400;color:var(--muted)">— phân vị + ngưỡng 0,5</span></h3>
  <table class="mini"><thead><tr><th>MAS tầng luật</th><th>Acc</th><th>F1</th><th>AUC</th><th>ΔAcc</th><th>ΔAUC</th><th>Thắng Acc · AUC</th></tr></thead>
    <tbody>{rule_rows}</tbody></table>
  </div>
  </div>

  <div class="row">
    <div class="note" style="flex:1"><p><b>Hệ mới xếp hạng tốt hơn rõ, nhưng accuracy không tăng.</b>
      Có LLM, seed 40: AUC {f(O["final"][2])} → {f(N["final"][2])}; accuracy {f(O["final"][0])} → {f(N["final"][0])} ({sgn(d_acc)}, tức 1 trẻ),
      F1 {f(O["final"][1])} → {f(N["final"][1])}. 20 seed tầng luật cho cùng kết luận: AUC {f(R.loc["MAS old"].auc)} → {f(R.loc["MAS new"].auc)}
      (p &lt; 0,001, thắng {R.loc["MAS new"].wins_auc}), accuracy {f(R.loc["MAS old"].acc)} → {f(R.loc["MAS new"].acc)} (p = {f(R.loc["MAS new"].p_acc)}, không đổi).</p></div>
    <div class="note warm" style="flex:1"><p><b>Vì sao khác slide 29 (+0,037 accuracy)?</b> Slide 29 đo bằng khung benchmark
      (median–MAD + ngưỡng Youden), ở đó hệ cũ chỉ đạt {f(RB.loc["MAS old"].acc)}. Hệ thật hợp nhất bằng phân vị + ngưỡng cố định 0,5 và hệ cũ
      đã đạt {f(R.loc["MAS old"].acc)} — điểm tốt hơn của Gaze Lévy làm thứ hạng tốt hơn (AUC) nhưng không đổi được thêm nhãn nào qua ngưỡng 0,5.
      AUC tăng ở cả hai khung.</p></div>
  </div>
  <div class="foot"><span>agents/specialist.py (MASADHD_GAZE=levy) · data/processed/features_v2.csv · scripts/exp_mas_trace.py ·
    outputs/exp_mas_trace_macdys/{NEW} · scripts/exp_newagents_rule_sys.py · scripts/slide_newagents.py</span><span>30 / 30</span></div>
  </div>
</section>
<!-- NEWSYS:END -->'''

deck = DECK.read_text()
if "<!-- NEWSYS:BEGIN -->" in deck:
    deck = re.sub(r"<!-- NEWSYS:BEGIN -->.*?<!-- NEWSYS:END -->", lambda m: html, deck, flags=re.S)
else:
    deck = deck.replace("<!-- LIT:END -->", "<!-- LIT:END -->\n\n" + html, 1)
DECK.write_text(renumber(deck))
print("ok", "fixed", fixed, "broke", broke, "| old", [round(x, 3) for x in O["final"]], "new", [round(x, 3) for x in N["final"]])
