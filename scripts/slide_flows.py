"""Slide "So sánh 3 flow của kênh Gaze — MAS đầy đủ (Board + Critic, LLM), 2 model, 3 chỉ số".

  Flow cũ          Gaze cũ (fixation, saccade, off-grid, scanpath… 50 đặc trưng · RF), features.csv     tag *_fullev2_samecode
  Flow Lévy        Gaze chỉ 5 đặc trưng Lévy (Papanikolaou 2024) · LR, Behavioral + WISC (features_v2)    tag *_fullev2_newagents
  Flow Lévy + cũ   Gaze cũ + 5 Lévy (55 đặc trưng) · RF, Behavioral + WISC (features_v2)                   tag *_fullev2_levyold
                   (MASADHD_GAZE=levyold, agents/specialist.py)

Mọi lượt: seed 40, 50 trẻ, 5-fold theo Subject, cấu hình fullev2. Accuracy / F1 trên nhãn cuối; AUC trên điểm hợp nhất
weighted_risk (LLM chỉ chốt nhãn — cùng định nghĩa các slide kết quả). Lượt chưa chạy xong hiện "đang chạy". Ghi giữa marker FLOWS:BEGIN / FLOWS:END ở đầu outputs/slide_gaze_cases.html.

    .venv/bin/python scripts/slide_flows.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.make_slides_audit import renumber  # noqa: E402

DECK = Path("outputs/slide_gaze_cases.html")   # đặt ở đầu file slide ánh nhìn (tổng quan trước 3 ca trẻ)
ROOT = Path("outputs/exp_mas_trace_macdys")
FLOWS = [("samecode", "Flow cũ", "Gaze cũ: fixation, saccade, off-grid… (50 đặc trưng · RF)", "MAS old"),
         ("newagents", "Flow Lévy", "Gaze chỉ 5 số mũ Lévy (Papanikolaou 2024) · LR · + WISC", "MAS new"),
         ("levyold", "Flow Lévy + gaze cũ", "Gaze cũ + 5 Lévy (55 đặc trưng) · RF · + WISC", "MAS levyold")]
MODELS = [("nemotron", "Nemotron-3-Super-120B"), ("gptoss", "gpt-oss-120b")]


def f(x):
    return f"{x:.3f}".replace(".", ",")


def metrics(tag):
    p = ROOT / tag / "cases.json"
    if not p.exists():
        return None
    cs = list(json.loads(p.read_text()).values())
    if len(cs) < 50:
        return None
    y = [c["label"] for c in cs]
    pred = [int(c["board_final"]["final_risk_level"] == "high_risk") for c in cs]
    rule = [int(c["rule_risk_level"] == "high_risk") for c in cs]
    s = [c["board_final"]["weighted_risk"] for c in cs]
    acc = lambda p_: sum(a == b for a, b in zip(y, p_)) / len(y)  # noqa: E731
    return {"acc": acc(pred), "f1": f1_score(y, pred), "auc": roc_auc_score(y, s), "rule_acc": acc(rule),
            "rule_f1": f1_score(y, rule)}


RULE = [("MAS old", "Gaze cũ", "50 đặc trưng (fixation, saccade, ngoài lưới…) · RF"),
        ("MAS gaze", "Gaze Lévy", "5 số mũ Lévy (Papanikolaou 2024) · LR"),
        ("MAS levyold_b0", "Gaze Lévy + cũ", "55 đặc trưng (50 cũ + 5 Lévy) · RF")]


def build():
    """Bảng TẠM: ML (3 Specialist) + luật hợp nhất như hệ thật, không LLM — 3 mode của Gaze agent, Pupil + Behavioral giữ
    nguyên (không WISC). 20 seed (40–59), 5-fold theo Subject; scripts/exp_newagents_rule_sys.py."""
    import pandas as pd
    S = pd.read_csv("outputs/exp_newagents/rule_sys_summary.csv").set_index("config")
    P = pd.read_csv("outputs/exp_newagents/rule_sys_per_seed.csv")
    s40 = P[P.seed == 40].set_index("config")
    best = {k: max(S.loc[c][k] for c, *_ in RULE) for k in ("acc", "f1", "auc")}
    pa = lambda p: "&lt;0,001" if p < 0.001 else f(p)  # noqa: E731
    f4 = lambda x: f"{x:.4f}".replace(".", ",")  # noqa: E731
    rows = []
    for i, (c, name, desc) in enumerate(RULE, start=1):
        r = S.loc[c]
        cells = "".join(f'<td class="n">{"<b>" if abs(r[k] - best[k]) < 1e-9 else ""}{f4(r[k])}{"</b>" if abs(r[k] - best[k]) < 1e-9 else ""}'
                        f' <span class="sd">± {f(r[k + "_sd"])}</span></td>' for k in ("acc", "f1", "auc"))
        d_auc = "—" if c == "MAS old" else f'{"+" if r.d_auc >= 0 else "−"}{f4(abs(r.d_auc))} (p {pa(r.p_auc)})'
        rows.append(f'<tr><td class="id">{i}</td><td>{name}</td><td>{desc}</td>{cells}<td class="n">{d_auc}</td>'
                    f'<td class="n">{f4(s40.loc[c].acc)} · {f4(s40.loc[c].auc)}</td></tr>')
    # bảng 2: MAS đầy đủ có LLM (Board + Critic), Nemotron, seed 40 — cùng 3 mode, Behavioral không WISC như bảng 1.
    # Mode cũ: ưu tiên lượt chạy lại không cache (old_fresh); chưa xong thì dùng lượt cũ (có cache) và ghi chú.
    LLM = [("Gaze cũ", ["nemotron_fullev2_old_fresh", "nemotron_fullev2_samecode"]),
           ("Gaze Lévy", ["nemotron_fullev2_levy_nowisc"]),
           ("Gaze Lévy + cũ", ["nemotron_fullev2_levyold_nowisc"])]
    got = []
    for name, tags in LLM:
        m = next(((t, v) for t in tags if (v := metrics(t))), (None, None))
        got.append(m)
    bl = {k: max((v[k] for _, v in got if v), default=None) for k in ("acc", "f1", "auc")}
    rows2 = []
    for i, ((name, _), (tag, v)) in enumerate(zip(LLM, got), start=1):
        desc = RULE[i - 1][2]
        if v is None:
            cells = '<td class="n run" colspan="3">đang chạy…</td>'
        else:
            cells = "".join(f'<td class="n">{"<b>" if abs(v[k] - bl[k]) < 1e-9 else ""}{f4(v[k])}'
                            f'{"</b>" if abs(v[k] - bl[k]) < 1e-9 else ""}</td>' for k in ("acc", "f1", "auc"))
        note = ' <span class="sd">(lượt cũ, dùng cache)</span>' if tag == "nemotron_fullev2_samecode" else ""
        rows2.append(f'<tr><td class="id">{i}</td><td>{name}{note}</td><td>{desc}</td>{cells}</tr>')
    return f'''<!-- FLOWS:BEGIN -->
<section class="slide">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả</p>
  <style>.fl .sd{{color:var(--muted);font-size:.78em}} .fl td.n,.fl th{{white-space:nowrap}}
    .fl td.run{{text-align:center!important;color:var(--warm);font-style:italic}}</style>
  <div class="fl">
  <table class="acad tight"><thead><tr><th class="id">ID</th><th>Mode Gaze</th><th>Đặc trưng · mô hình</th>
    <th class="n">Accuracy</th><th class="n">F1-Score</th><th class="n">AUC</th><th class="n">ΔAUC vs cũ</th>
    <th class="n">Seed 40: Acc · AUC</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table>
  <p class="cap">MAS tầng ML + luật · trung bình ± độ lệch chuẩn qua 20 seed (40–59) · 5-fold cross-validation theo Subject · 50 trẻ</p>
  <table class="acad tight" style="margin-top:22px"><thead><tr><th class="id">ID</th><th>Mode Gaze</th><th>Đặc trưng · mô hình</th>
    <th class="n">Accuracy</th><th class="n">F1-Score</th><th class="n">AUC</th></tr></thead>
    <tbody>{"".join(rows2)}</tbody></table>
  <p class="cap">MAS đầy đủ (Specialist → Board → Critic → Board-final) + Nemotron-3-Super-120B · seed 40 · 5-fold cross-validation theo Subject · 50 trẻ</p>
  </div>
  <div class="foot"><span>scripts/exp_newagents_rule_sys.py · outputs/exp_newagents/rule_sys_summary.csv · scripts/exp_mas_trace.py ·
    outputs/exp_mas_trace_macdys/nemotron_fullev2_* · scripts/slide_flows.py</span><span>0 / 0</span></div>
</section>
<!-- FLOWS:END -->'''


def main():
    block = build()
    deck = DECK.read_text()
    if "<!-- FLOWS:BEGIN -->" in deck:
        deck = re.sub(r"<!-- FLOWS:BEGIN -->.*?<!-- FLOWS:END -->", lambda m: block, deck, flags=re.S)
    else:
        deck = deck.replace('<div class="track" id="track">', '<div class="track" id="track">\n\n' + block, 1)
    DECK.write_text(renumber(deck))
    print("ok", DECK)


if __name__ == "__main__":
    main()
