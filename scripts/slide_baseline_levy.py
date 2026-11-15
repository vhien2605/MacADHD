"""Đưa deck chính (outputs/bao_cao_slide.html) về BASELINE MỚI và dọn phần của cấu hình cũ.

Baseline mới: Pupil 37 đặc trưng · RF | Gaze chỉ 5 số mũ Lévy (Papanikolaou 2024) · Logistic Regression | Behavioral 34
đặc trưng · RF, không WISC (data/processed/features_v2_nowisc.csv) | hợp nhất phân vị + sum rule | Board/Critic LLM.

  - Bỏ slide của cấu hình cũ: so sánh báo cáo Board kiểu cũ, audit "cấu hình cuối" / Critic / bịa thông tin trên gaze cũ,
    benchmark bài báo (cũ vs paper) và "hệ cũ -> hệ mới".
  - Sửa lời mô tả đặc trưng / setting theo baseline mới.
  - Slide 19 (thuật toán lõi) và 20 (cách ghép) dựng lại từ outputs/exp_levy_baseline/summary.csv (20 seed, tầng luật).
  - Slide 21 (CV seed 40) và 22 (holdout) dựng lại từ outputs/exp_mas_trace_macdys/results_table_levy.json.

Chạy lại được nhiều lần (khối mới nằm giữa marker BASE_*):

    MASADHD_GAZE=levy .venv/bin/python scripts/results_table.py
    .venv/bin/python scripts/slide_baseline_levy.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.make_slides_audit import renumber  # noqa: E402
import scripts.slides_results as SR  # noqa: E402

DECK = Path("outputs/bao_cao_slide.html")
RESULTS = Path("outputs/exp_mas_trace_macdys/results_table_levy.json")
BENCH = Path("outputs/exp_levy_baseline/summary.csv")
SEEDS = Path("outputs/exp_levy_baseline/per_seed.csv")

# slide của cấu hình cũ — nhận theo nội dung tiêu đề (không theo số thứ tự, vì số đổi sau mỗi lần xoá)
DROP = ["So sánh báo cáo giữa các model LLM",
        "Cấu hình cuối — giảm phóng đại",
        "Critic có thật sự can thiệp trong MAS?",
        "Agent có bịa thông tin không?",
        "Benchmark phương pháp từ các bài cùng dataset",
        "Hệ MAS mới trong code thật"]

TEXT = [   # (cũ, mới) — lời mô tả theo baseline mới
    ('<div class="lab">4 · Gaze</div><div class="m">fixation, ô lưới</div>\n'
     '      <div class="s">tâm nhiệm vụ theo phiên, rời lưới, độ phân tán · <code>gaze.py</code></div>',
     '<div class="lab">4 · Gaze</div><div class="m">bước dịch mắt → số mũ Lévy</div>\n'
     '      <div class="s">tâm nhiệm vụ theo phiên, chuỗi bước dịch 1 ms lúc chấm hiện → 5 số mũ Lévy · '
     '<code>gaze.py</code>, <code>lit_features.py</code></div>'),
    ("đặc trưng của đúng kênh đó (37 / 50 / 34 cột)", "đặc trưng của đúng kênh đó (37 / 5 / 34 cột)"),
    ('<div class="m">Pre-trained RandomForest classifier</div>\n'
     '      <div class="s">impute median → chuẩn hoá → RF 300 cây, sâu ≤ 4, lá ≥ 5, cân bằng lớp</div>',
     '<div class="m">Pre-trained classifier</div>\n'
     '      <div class="s">impute median → chuẩn hoá → Pupil, Behavioral: RF 300 cây, sâu ≤ 4, lá ≥ 5, cân bằng lớp · '
     'Gaze: Logistic Regression (5 số mũ Lévy)</div>'),
    ('<li><b>Oculomotor (50):</b> tỉ lệ gaze rời lưới (probe / distractor), fixation stability, số và thời lượng fixation lúc probe,\n'
     '          số ô và scanpath lúc encoding, revisit, saccade rate, distractor cost,…</li>',
     '<li><b>Oculomotor (5):</b> số mũ Lévy của bước dịch mắt lúc chấm hiện (Papanikolaou et al. 2024): α phân bố bước '
     'dịch (chung / ngang / dọc), γ dịch chuyển bình phương trung bình (mắt trôi nhanh hay chậm), α DFA (độ đều của '
     'đường đi)</li>'),
    ("<li><b>Specialist agent:</b> RandomForest (300 trees, max_depth 4, min_samples_leaf 5, class_weight balanced) cho từng\n"
     "      kênh; SHAP TreeExplainer",
     "<li><b>Specialist agent:</b> Pupillometry, Behavioral: RandomForest (300 trees, max_depth 4, min_samples_leaf 5, "
     "class_weight balanced) · Oculomotor: Logistic Regression trên 5 số mũ Lévy · Behavioral không dùng WISC;\n"
     "      SHAP"),
    ("<li><b>Board / Critic agent:</b> Nemotron 3 Super 120B A12B · gpt-oss-120b · GLM 5.3;",
     "<li><b>Board / Critic agent:</b> Nemotron-3.5-Super-120B (NVIDIA) · gpt-oss-120b (Groq);"),
    ("<li><b>Baseline:</b> RandomForest từng kênh và RF hợp nhất 3 kênh",
     "<li><b>Baseline:</b> từng kênh (RF / Lévy · LR) và hợp nhất 3 kênh bằng luật"),
]


def sections(deck):
    """[(start, end)] của từng <section class="slide…">…</section>."""
    return [(m.start(), deck.index("</section>", m.start()) + len("</section>"))
            for m in re.finditer(r'<section class="slide', deck)]


def find(deck, pred):
    for a, b in sections(deck):
        if pred(deck[a:b]):
            return a, b
    return None


def put(deck, marker, html, pred):
    """Thay khối marker (nếu đã có) hoặc slide đầu tiên khớp pred bằng html, bọc trong marker."""
    block = f"<!-- {marker}:BEGIN -->{html}\n<!-- {marker}:END -->"
    if f"<!-- {marker}:BEGIN -->" in deck:
        return re.sub(rf"<!-- {marker}:BEGIN -->.*?<!-- {marker}:END -->", lambda m: block, deck, flags=re.S)
    hit = find(deck, pred)
    assert hit, f"không tìm thấy slide cho {marker}"
    return deck[:hit[0]] + block + deck[hit[1]:]


f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731


def pm(r, k):
    return f'{f3(r[k])} <span class="sd">± {f3(r[k + "_sd"])}</span>'


def slide_algos():
    S = pd.read_csv(BENCH)
    sysr = S[S.kind == "system"].set_index("name")
    flat = S[S.kind == "flat"].set_index("name")
    top = ["RandomForest"] + [n for n in sysr.sort_values("auc", ascending=False).index if n != "RandomForest"][:4]
    rows = []
    for n in top:
        r = sysr.loc[n]
        d = "—" if n == "RandomForest" else f'{"+" if r.d_auc >= 0 else "−"}{f3(abs(r.d_auc))}'
        p = "—" if n == "RandomForest" else ("&lt;0,001" if r.p_auc < .001 else f3(r.p_auc))
        w = "—" if n == "RandomForest" else f"{int(r.wins_auc)}/20"
        rows.append(f'<tr{" class=\"hi\"" if n == "RandomForest" else ""}><td>{n}{" (hiện tại)" if n == "RandomForest" else ""}</td>'
                    f'<td class="n">{pm(r, "acc")}</td><td class="n">{pm(r, "f1")}</td><td class="n">{pm(r, "auc")}</td>'
                    f'<td class="n">{f3(flat.loc[n].auc)}</td><td class="n">{d}</td><td class="n">{w}</td><td class="n">{p}</td></tr>')
    rest = ", ".join(f"{n} {f3(sysr.loc[n].auc)}" for n in sysr.sort_values("auc", ascending=False).index if n not in top)
    return f'''
<section class="slide">
  <style>.bl .sd{{color:var(--muted);font-size:.78em}} .bl tr.hi td{{background:#F6E7DD;font-weight:600}} .bl td.n,.bl th{{white-space:nowrap}}</style>
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Năm thuật toán tốt nhất trong lõi Specialist <span>· baseline Lévy</span></p>
  <p class="lead">13 thuật toán thay nhau vào vị trí bộ phân lớp của Pupillometry và Behavioral; Gaze giữ Logistic Regression
    trên 5 số mũ Lévy. Tầng gộp giữ đúng như hệ thật: phân vị trong điểm OOF của trẻ train → sum rule → ngưỡng 0,5.</p>
  <div class="bl"><table class="acad tight"><thead><tr><th>Thuật toán</th><th class="n">Accuracy</th><th class="n">F1</th>
    <th class="n">AUC</th><th class="n">Gộp thẳng AUC</th><th class="n">ΔAUC vs RF</th><th class="n">Thắng</th><th class="n">p</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div>
  <p class="cap">20 seed (40–59) × 5-fold theo Subject · 50 trẻ · tầng luật, không LLM · TB ± SD · p: Wilcoxon theo cặp seed
    (AUC) · Thắng: số seed AUC cao hơn RF · Gộp thẳng: một model trên toàn bộ 76 đặc trưng của 3 kênh</p>
  <p class="sub">Các thuật toán còn lại (AUC hệ): {rest}.</p>
  <div class="foot"><span>scripts/exp_levy_baseline.py · outputs/exp_levy_baseline/summary.csv · features_v2_nowisc.csv</span><span>0 / 0</span></div>
</section>'''


def slide_fusion():
    S = pd.read_csv(BENCH)
    P = pd.read_csv(SEEDS)
    ch = S[S.kind == "channel"].set_index("name")
    sysr = S[(S.kind == "system") & (S.name == "RandomForest")].iloc[0]
    flat = S[(S.kind == "flat") & (S.name == "RandomForest")].iloc[0]
    rows = "".join(f'<tr><td>{n}</td><td class="n">{pm(ch.loc[n], "acc")}</td><td class="n">{pm(ch.loc[n], "f1")}</td>'
                   f'<td class="n">{pm(ch.loc[n], "auc")}</td></tr>'
                   for n in ("Pupillometry · RF", "Oculomotor · Lévy · LR", "Behavioral · RF"))
    rows += (f'<tr><td>Gộp thẳng · một RF trên 76 đặc trưng</td><td class="n">{pm(flat, "acc")}</td><td class="n">{pm(flat, "f1")}</td>'
             f'<td class="n">{pm(flat, "auc")}</td></tr>'
             f'<tr class="hi"><td>3 Specialist · phân vị + sum rule (hệ)</td><td class="n">{pm(sysr, "acc")}</td>'
             f'<td class="n">{pm(sysr, "f1")}</td><td class="n">{pm(sysr, "auc")}</td></tr>')
    s40 = P[(P.seed == 40) & (P.kind == "system") & (P.name == "RandomForest")].iloc[0]
    return f'''
<section class="slide">
  <style>.bl .sd{{color:var(--muted);font-size:.78em}} .bl tr.hi td{{background:#F6E7DD;font-weight:600}} .bl td.n,.bl th{{white-space:nowrap}}</style>
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Benchmark các cách ghép hệ thống <span>· baseline Lévy</span></p>
  <div class="bl"><table class="acad tight"><thead><tr><th>Cấu hình</th><th class="n">Accuracy</th><th class="n">F1</th>
    <th class="n">AUC</th></tr></thead><tbody>{rows}</tbody></table></div>
  <p class="cap">20 seed (40–59) × 5-fold theo Subject · 50 trẻ · tầng luật, không LLM · TB ± SD · kênh đơn: ngưỡng Youden
    trên OOF train · hệ: ngưỡng 0,5 · seed 40 của hệ: acc {f3(s40.acc)} · AUC {f3(s40.auc)} (bảng kết quả slide sau)</p>
  <p class="sub"><b>Tầng tính điểm:</b> (1) mỗi kênh một model trên đặc trưng của riêng kênh → điểm thô; (2) nhóm tham chiếu
    = điểm out-of-fold của trẻ train, không chạm tập test; (3) điểm của trẻ → phân vị trong nhóm tham chiếu (Jain, Nandakumar
    &amp; Ross 2005); (4) sum rule — trung bình 3 phân vị, mỗi kênh 1/3 (Kittler et al. 1998); (5) ≥ 0,5 → nguy cơ cao.</p>
  <div class="foot"><span>scripts/exp_levy_baseline.py · outputs/exp_levy_baseline/{{summary,per_seed}}.csv · kết quả tầng LLM: slide sau</span><span>0 / 0</span></div>
</section>'''


def slide_scope():
    rows = [("13 thuật toán lõi Specialist (Pupil + Behavioral; Gaze Lévy · LR)", "40–59", "20", "13", "13 000", "19"),
            ("Cách ghép: 3 Specialist (sum rule) vs gộp thẳng 76 đặc trưng", "40–59", "20", "13 + 13", "13 000", "20"),
            ("MAS + LLM (Nemotron-3.5-Super-120B, gpt-oss-120b) · 5-fold CV", "40", "1", "2", "100", "21"),
            ("MAS + LLM · holdout 70/30 (15 trẻ test)", "40", "1", "2", "30", "22"),
            ("Báo cáo cho bác sĩ + đối chiếu với product (ánh nhìn, đồng tử)", "40", "1", "1", "3 trẻ", "23–27")]
    body = "".join(f"<tr><td>{a}</td><td class=\"n\">{b}</td><td class=\"n\">{c}</td><td class=\"n\">{d}</td>"
                   f"<td class=\"n\">{e}</td><td class=\"n\">{f}</td></tr>" for a, b, c, d, e, f in rows)
    return f'''
<section class="slide">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Phạm vi thực nghiệm <span>· baseline Lévy</span></p>
  <table class="acad tight"><thead><tr><th>Thí nghiệm</th><th class="n">Bộ seed</th><th class="n">Seed</th>
    <th class="n">Cấu hình</th><th class="n">Dự đoán</th><th class="n">Slide</th></tr></thead><tbody>{body}</tbody></table>
  <p class="cap">Baseline: Pupil 37 đặc trưng · RF · Gaze 5 số mũ Lévy · LR · Behavioral 34 đặc trưng · RF (không WISC) ·
    hợp nhất phân vị + sum rule, ngưỡng 0,5 · 50 trẻ, 5-fold theo Subject</p>
  <div class="foot"><span>scripts/exp_levy_baseline.py · scripts/results_table.py (MASADHD_GAZE=levy) · _runs/levy_base.sh</span><span>0 / 0</span></div>
</section>'''


def results_slides():
    SR.RESULTS = RESULTS
    names = json.loads(RESULTS.read_text())
    SR.MODEL_ROWS = [("MAS + Nemotron-3.5-Super-120B", "MAS + Nemotron-3.5-Super-120B"),
                     ("MAS + gpt-oss-120b", "MAS + gpt-oss-120b")]
    fix = lambda h: (h.replace("<td>RandomForest</td><td>Oculomotor</td>",  # noqa: E731
                               "<td>Logistic Regression · 5 số mũ Lévy</td><td>Oculomotor</td>")
                     .replace("<td>RandomForest</td><td>3 kênh</td>", "<td>3 Specialist · luật (sum rule)</td><td>3 kênh</td>")
                     .replace("RF Pupillometry của hệ", "Pupillometry · RF của hệ").replace("RF 3 kênh", "luật 3 kênh")
                     .replace("đang chạy lại theo workflow hiện tại", "đang chạy (baseline Lévy)")
                     .replace("3 model chấm cùng", "các model chấm cùng")
                     .replace("outputs/exp_mas_trace_macdys/results_table.json", "outputs/exp_mas_trace_macdys/results_table_levy.json")
                     .replace("results_table.json[holdout]", "results_table_levy.json[holdout]")
                     .replace("MAS: outputs/exp_mas_trace_macdys/*_holdout", "MAS: nemotron35_holdout_levy · gptoss_holdout_levy")
                     .replace('<p class="sub-h">Kết quả</p>', '<p class="sub-h">Kết quả <span>· baseline Lévy, 5-fold CV</span></p>'))
    cv = fix(SR.slide_results_seed(40))
    ho = fix(SR.slide_results_holdout())
    note = ('Baseline: Pupil 37 · RF, Gaze 5 số mũ Lévy · LR, Behavioral 34 · RF (không WISC). Board/Critic: Nemotron-3-Super '
            'đã bị NVIDIA gỡ (20/10/2026) nên chạy bằng Nemotron-3.5-Super-120B.')
    cv = cv.replace('<div class="tight-notes">', f'<div class="tight-notes">\n  <p class="sub">{note}</p>', 1)
    return cv, ho


def main():
    deck = DECK.read_text()
    for t in DROP:
        while (hit := find(deck, lambda h, t=t: t in h)):
            deck = deck[:hit[0]] + deck[hit[1]:]
    n_txt = 0
    for old, new in TEXT:
        if old in deck:
            deck, n_txt = deck.replace(old, new), n_txt + 1
    if BENCH.exists():
        deck = put(deck, "BASE_ALGO", slide_algos(), lambda h: "Năm thuật toán tốt nhất trong lõi Specialist" in h)
        deck = put(deck, "BASE_FUSE", slide_fusion(), lambda h: "Benchmark các cách ghép hệ thống" in h)
    deck = put(deck, "BASE_SCOPE", slide_scope(), lambda h: "Phạm vi thực nghiệm" in h)
    cv, ho = results_slides()
    deck = put(deck, "BASE_CV", cv, lambda h: "scripts/results_table.py · outputs/exp_mas_trace_macdys/results_table.json" in h)
    deck = put(deck, "BASE_HO", ho, lambda h: "Holdout validation" in h and "results_table.json[holdout]" in h)
    DECK.write_text(renumber(deck))
    print("ok", DECK, deck.count('<section class="slide'), "slide · sửa lời", n_txt, "chỗ")


if __name__ == "__main__":
    main()
