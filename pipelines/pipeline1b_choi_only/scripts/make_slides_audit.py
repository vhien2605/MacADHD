"""
Kết quả MAS theo cách GIAO TIẾP / CAN THIỆP multi-agent của MacDys -> slide 7-12 + cache .md.

  7-8   bảng kết quả: CV seed 40 + holdout validation            scripts/slides_results.py
  9     hai báo cáo cạnh nhau (slide 16)                      scripts/slides_results.py
  10    visualize dữ liệu gốc <-> báo cáo, có đường nối (17)   scripts/slides_results.py
  11    đối chiếu từng claim: agent nói -> raw data -> Ctrl tham chiếu -> tính lại z -> ✓ ❌ ⚠
  12    Critic có thật sự can thiệp?
  13    Agent có bịa thông tin không?

Chỉ lấy Ý TƯỞNG của MacDys, không bê nguyên code: MASADHD_BOARD_MODE=macdys (Board-LLM
chốt nhãn, luật chỉ dự phòng), Critic giữ bộ kiểm tra của MAS-ADHD (KHÔNG bật 4 hard
gate MacDys — MASADHD_CRITIC_MODE để mặc định). Critic yêu cầu sửa thì Board-final
chạy lại với phản hồi của Critic và CÓ THỂ đổi nhãn.

Hai đầu ra, cùng một nguồn số liệu (outputs/exp_mas_trace_macdys):
  outputs/bao_cao_slide.html    slide 7-12, nằm giữa marker AUDIT:BEGIN / AUDIT:END
                                nên chạy lại là thay thế, không chèn trùng
  outputs/KET_QUA_MAS_MACDYS.md CACHE KẾT QUẢ: mọi con số, bảng, danh sách ca và
                                trích dẫn dùng trong báo cáo. Sửa báo cáo lần sau
                                thì đọc file này — không cần chạy lại LLM.

    .venv/bin/python scripts/results_table.py
    .venv/bin/python scripts/viz_agent_vs_data.py
    .venv/bin/python scripts/make_slides_audit.py
"""

from __future__ import annotations

import html as H
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os  # noqa: E402
# từ slide 23 trở đi trình bày hệ cuối (Gaze = Lévy + LR, seed 42): slides_results đọc các biến này lúc import
os.environ.setdefault("MASADHD_GAZE", "levy")
os.environ.setdefault("MASADHD_FEATURES", "data/processed/features_v2.csv")
os.environ.setdefault("MASADHD_SLIDE_SEED", "42")
from scripts import slides_results as SR  # noqa: E402
from scripts.viz_agent_vs_data import feature_stats  # noqa: E402

ROOT = Path("outputs/exp_mas_trace_macdys")
DECK = Path("outputs/bao_cao_slide.html")
CACHE_MD = Path("outputs/KET_QUA_MAS_MACDYS.md")
ALL_TAGS = [("gptoss", "gpt-oss-120b · Groq"), ("nemotron", "Nemotron-3-Super-120B · NVIDIA"),
            ("glm", "GLM-5.3 · NVIDIA")]
# chỉ model đã chạy XONG (có cases.json) — lượt dở dang không được vào báo cáo
TAGS = [(t, lab) for t, lab in ALL_TAGS if (ROOT / t / "cases.json").exists()]
PENDING = [lab for t, lab in ALL_TAGS if (t, lab) not in TAGS]
BEGIN, END = "<!-- AUDIT:BEGIN -->", "<!-- AUDIT:END -->"
TAIL_BEGIN, TAIL_END = "<!-- AUDIT_TAIL:BEGIN -->", "<!-- AUDIT_TAIL:END -->"
# hệ cuối: cùng workflow fullev2 + Gaze Lévy, seed 42 — hai model; trẻ minh hoạ = ca đúng và chắc nhất
LEVY_TAGS = [("gptoss_fullev2_newagents_s42", "gpt-oss-120b · Groq"),
             ("nemotron_fullev2_newagents_s42", "Nemotron-3-Super-120B · NVIDIA")]
FOCUS_SID = 3
# lượt Nemotron có chiều ADHD trong evidence + luật Critic suy luận (MASADHD_ADHD_DIRECTION=1)
DIR_TAG = "nemotron_fullev2"   # chiều ADHD + luật Critic theo mệnh đề + giải thích nêu đủ bằng chứng mạnh
GPT_DIR_TAG = "gptoss_fullev2"                          # gpt-oss, cùng workflow (hiện chỉ trẻ minh hoạ)
RD_JSON = ROOT / "reasoning_direction_board_final.json"   # scripts/exp_reasoning_direction.py
ES_JSON = ROOT / "evidence_selection.json"                 # scripts/evidence_selection.py
TEMPLATE_METRICS = {"pupil_load_effect", "pupil_distractor_effect", "pupil_tepr_probe", "gaze_off_grid_distractor",
                    "gaze_fix_stability_probe", "gaze_distractor_cost", "behav_dprime_load_high", "behav_rt_cv",
                    "behav_lapse_rate"}   # các đặc trưng có câu mẫu trong specialist._localized_findings
STATUSES = ["ỦNG HỘ", "KHÔNG ỦNG HỘ", "NGƯỢC CHIỀU", "NÓI QUÁ", "TÊN KHÔNG CÓ"]

EXTRA_CSS = """
  /* ---------- slide kiểm toán agent ---------- */
  svg.strip{display:block;max-width:560px}
  svg.strip .box{fill-opacity:.18} svg.strip .box.c{fill:#6E8FA8} svg.strip .box.a{fill:#C0562F}
  svg.strip .dot{fill-opacity:.75} svg.strip .dot.c{fill:#6E8FA8} svg.strip .dot.a{fill:#C0562F}
  svg.strip .med{stroke:#1F2A30;stroke-width:1.5} svg.strip .child{stroke:#1F2A30;stroke-width:2.5}
  svg.strip .lab{font-size:10px;fill:#5B6A72} svg.strip .childlab{font-size:10px;fill:#1F2A30;font-weight:700}
  .quote{font-size:clamp(13px,1.1vw,15px);color:var(--ink);background:var(--card);border:1px solid var(--line);
    border-radius:10px;padding:10px 14px;line-height:1.5}
  .quote .who{display:block;font-size:11px;letter-spacing:1px;text-transform:uppercase;color:var(--muted);
    font-weight:600;margin-bottom:3px}
  .tag{display:inline-block;font-size:11px;font-weight:700;color:#fff;padding:1px 7px;border-radius:8px}
  .tag.ok{background:#2E6F6B} .tag.bad{background:#C0562F}
"""

num = lambda x, n=3: f"{x:.{n}f}".replace(".", ",")          # noqa: E731
sgn = lambda x: f"{x:+.2f}".replace(".", ",")                 # noqa: E731
pct = lambda a, b: f"{a / b:.0%}" if b else "—"               # noqa: E731
rng = lambda xs: f"{min(xs):.0%}" if f"{min(xs):.0%}" == f"{max(xs):.0%}" else f"{min(xs):.0%}–{max(xs):.0%}"  # noqa: E731
high = lambda c, k: c[k]["final_risk_level"] == "high_risk"   # noqa: E731
short = lambda lab: lab.split(" ·")[0]                        # noqa: E731
RISK = {"high_risk": "cao", "low_risk": "thấp"}


# ------------------------------------------------------------------ số liệu dùng chung

def load(tag):
    cases = list(json.loads((ROOT / tag / "cases.json").read_text()).values())
    for c in cases:   # nhãn luật dưới dạng "báo cáo" để so như Board
        c["rule"] = {"final_risk_level": c["rule_risk_level"]}
    cases.sort(key=lambda c: int(c["subject_id"]))
    return cases, json.loads((ROOT / tag / "summary.json").read_text())


def changes(cases, a, b):
    cs = [c for c in cases if high(c, a) != high(c, b)]
    good = sum(high(c, b) == (c["label"] == 1) for c in cs)
    return cs, good


def revise_origin(cases):
    c = Counter()
    for r in cases:
        iss = r["critic_report"]["issues"]
        hard = lambda s: any(i["source"] == s and i["severity"] in ("major", "blocking") for i in iss)  # noqa: E731
        ru, ll = hard("rules"), hard("llm")
        c["rules" if ru and not ll else "llm" if ll and not ru else "both" if ru else "pass"] += 1
    return c


def critic_rows(data, TAGS=TAGS):
    """Bảng Critic dùng chung cho slide 7 và file .md: [(nhãn, {tag: giá trị})]."""
    out = []
    add = lambda name, f: out.append((name, {t: f(t) for t, _ in TAGS}))  # noqa: E731
    n = {t: len(data[t][0]) for t, _ in TAGS}
    o = {t: revise_origin(data[t][0]) for t, _ in TAGS}
    s = {t: data[t][1] for t, _ in TAGS}

    def chg(t, a, b):
        cs, g = changes(data[t][0], a, b)
        return f"{len(cs)} ({g} thành đúng · {len(cs) - g} thành sai)"

    add("Node Critic chạy (trace LangGraph)", lambda t: f'{sum("critic" in c["trace"] for c in data[t][0])}/{n[t]}')
    add("Critic gọi được LLM thật", lambda t: f'{sum(c["critic_source"] == "llm" for c in data[t][0])}/{n[t]}')
    add("↳ rơi về luật, không báo lỗi", lambda t: str(sum(c["critic_source"] == "rules" for c in data[t][0])))
    add("Critic yêu cầu sửa → Board-final chạy lại", lambda t: f'{sum(c["revision_ran"] for c in data[t][0])}/{n[t]}')
    add("  chỉ do bộ kiểm tra luật", lambda t: str(o[t]["rules"]))
    add("  chỉ do LLM", lambda t: str(o[t]["llm"]))
    add("  cả hai", lambda t: str(o[t]["both"]))
    add("Board-LLM lật nhãn của luật", lambda t: chg(t, "rule", "board_draft"))
    add("Critic can thiệp đổi nhãn (nháp → cuối)", lambda t: chg(t, "board_draft", "board_final"))
    add("Accuracy · chỉ tầng luật", lambda t: num(s[t]["accuracy_rule"]))
    add("Accuracy · Board, bỏ Critic", lambda t: num(s[t]["accuracy_draft"]))
    add("Accuracy · MAS đầy đủ", lambda t: num(s[t]["accuracy"]))
    add("Lời gọi LLM mới / cache / lỗi / đổi khoá", lambda t: "{new} / {cached} / {failed} / {key_switch}".format(
        **s[t]["llm_calls"]))
    return out


def verdict_lines(data, TAGS=TAGS):
    out = []
    for t, lab in TAGS:
        cs, g = changes(data[t][0], "board_draft", "board_final")
        s = data[t][1]
        d = s["accuracy"] - s["accuracy_draft"]
        out.append(f"{short(lab)}: Critic đổi {len(cs)}/{len(data[t][0])} nhãn, {g} thành đúng, "
                   f"{len(cs) - g} thành sai → accuracy {'+' if d >= 0 else '−'}{num(abs(d))} so với bỏ Critic")
    return out


def audit_rows(claims, notes, TAGS=TAGS):
    """Bảng đối chiếu mệnh đề — dùng chung cho slide 9 và file .md."""
    c = claims[~claims.meta]
    bad_note = set(zip(notes[notes.status != "ỦNG HỘ"].subject, notes[notes.status != "ỦNG HỘ"].metric))
    rows = []
    for t, lab in TAGS:
        g = c[c.tag == t]
        cnt = g.status.value_counts()
        err = g[g.status.isin(["NGƯỢC CHIỀU", "KHÔNG ỦNG HỘ"])]
        inh = sum((s, f) in bad_note for s, f in zip(err.subject, err.feature))
        rows.append({"lab": lab, "n": len(g), "cnt": {s: int(cnt.get(s, 0)) for s in STATUSES},
                     "bad_frac": (len(g) - cnt.get("ỦNG HỘ", 0)) / max(len(g), 1),
                     "cases_bad": g[g.status != "ỦNG HỘ"].subject.nunique(),
                     "inh": inh, "err": len(err), "wrong_num": int((g.status == "SỐ SAI").sum())})
    nc = notes.status.value_counts()
    rows.append({"lab": "Câu mẫu Specialist (không LLM)", "n": len(notes),
                 "cnt": {s: int(nc.get(s, 0)) for s in STATUSES}, "bad_frac": 1 - nc.get("ỦNG HỘ", 0) / len(notes),
                 "cases_bad": None, "inh": None, "err": None, "wrong_num": 0})
    top = notes[notes.status != "ỦNG HỘ"].metric.value_counts().head(3)
    return rows, top


def auc_txt(st):
    return num(max(st["auc"], 1 - st["auc"]), 2) + (" (ADHD cao hơn)" if st["auc"] >= .5 else " (ADHD thấp hơn)")


# ------------------------------------------------------------------ slide

def slide_critic(data, TAGS=TAGS, seed_lab="Seed 40"):
    body = "".join(
        f"<tr><td>{H.escape(name).replace('  ', '&nbsp;&nbsp;')}</td>"
        + "".join(f"<td>{H.escape(v[t])}</td>" for t, _ in TAGS) + "</tr>"
        for name, v in critic_rows(data, TAGS) if not name.startswith("Lời gọi"))
    auto = " và ".join(f'{sum(c["revision_ran"] for c in data[t][0])}/{len(data[t][0])}' for t, _ in TAGS)
    orig = {t: revise_origin(data[t][0]) for t, _ in TAGS}
    gate_txt = " ".join(
        f'{short(lab)}: {orig[t]["both"]} ca cả luật lẫn LLM cùng nêu lỗi nặng, {orig[t]["llm"]} ca chỉ LLM, '
        f'{orig[t]["rules"]} ca chỉ luật.' for t, lab in TAGS)
    n_fail = sum(data[t][1]["llm_calls"]["failed"] for t, _ in TAGS)
    fail_txt = ("Khi LLM hỏng, Critic im lặng rơi về luật mà không báo lỗi — " + " · ".join(
        f'{short(lab)} {data[t][1]["llm_calls"]["failed"]} lời gọi lỗi' for t, lab in TAGS) + ".") if n_fail else (
        "Lượt này không có lời gọi LLM nào lỗi. Lưu ý: khi LLM hỏng, Critic im lặng rơi về luật mà không báo "
        "lỗi — đã gặp ở lượt gpt-oss bị Groq trả 429.")
    pending = (f'<p class="sub">Chưa đưa vào: {", ".join(PENDING)} — Groq trả 429 ở cả hai khoá, '
               f'phần lớn ca rơi về báo cáo thuần luật; sẽ chạy lại khi quota hồi.</p>') if PENDING else ""
    return f"""
<section class="slide">
  <h2>Critic có thật sự can thiệp trong MAS?</h2>
  <p class="lead">Cách giao tiếp multi-agent của MacDys: Board-LLM chốt nhãn (luật chỉ dự phòng), Critic review bản
     nháp, phản hồi quay lại Board và có thể đổi kết luận. Critic dùng bộ kiểm tra của MAS-ADHD, không chép hard gate
     của MacDys. Chạy đúng workflow LangGraph, 50 trẻ, {seed_lab.lower()}, ghi vết từng node.</p>
  <table>
    <thead><tr><th>{seed_lab} · 50 trẻ</th>{"".join(f"<th>{lab}</th>" for _, lab in TAGS)}</tr></thead>
    <tbody>{body}</tbody>
  </table>
  <div class="row">
    <div class="note" style="flex:1">
      <p><b>Critic chạy ở mọi ca và đổi được nhãn.</b> Edge <code>board_draft → critic</code> vô điều kiện; vòng
      Board-final chạy khi Critic yêu cầu sửa.<br>{"<br>".join(verdict_lines(data, TAGS))}.</p>
    </div>
    <div class="note warm" style="flex:1">
      <p><b>Critic yêu cầu sửa ở {auto} ca.</b> {gate_txt}
      {fail_txt}</p>
    </div>
  </div>
  {pending}
  <div class="foot"><span>scripts/exp_mas_trace.py · outputs/KET_QUA_MAS_MACDYS.md · n = 1 seed</span><span>7 / 9</span></div>
</section>"""


def slide_summary(rows, top, seed_lab="Seed 40", extra=""):
    tr = []
    for r in rows:
        cells = "".join(
            f"<td>{r['cnt'][s]} <span style='color:var(--muted)'>({pct(r['cnt'][s], r['n'])})</span></td>"
            if r["cases_bad"] is not None or r["cnt"][s] else "<td>—</td>" for s in STATUSES)
        tail = (f"<td>{r['cases_bad']}/50</td><td>{r['inh']}/{r['err']}</td>" if r["cases_bad"] is not None
                else "<td>—</td><td>—</td>")
        tr.append(f"<tr{' class=dim' if r['cases_bad'] is None else ''}><td>{r['lab']}</td><td>{r['n']}</td>{cells}{tail}</tr>")
    llm = [r for r in rows if r["cases_bad"] is not None]
    wrong_num = sum(r["wrong_num"] for r in llm)
    bf = [r["bad_frac"] for r in llm]
    inh = [r["inh"] / max(r["err"], 1) for r in llm]
    top_txt = " · ".join(f"<code>{m}</code> {v}/50" for m, v in top.items()) or "không có — mọi câu mẫu đều khớp dữ liệu"
    return f"""
<section class="slide">
  <h2>Agent có bịa thông tin không?</h2>
  <p class="lead">Mỗi mệnh đề trong báo cáo cuối của Board có nêu tên đặc trưng được so với dữ liệu gốc của chính trẻ đó.</p>
  <table class="mini">
    <thead><tr><th>{seed_lab} · 50 trẻ</th><th>Mệnh đề</th>{"".join(f"<th>{s}</th>" for s in STATUSES)}
      <th>Ca có ≥1 lỗi</th><th>Lỗi chép từ câu mẫu</th></tr></thead>
    <tbody>{"".join(tr)}</tbody>
  </table>
  <div class="rot">
    <div><div class="lab">Không ủng hộ</div><div class="s">|z| &lt; 0,5 — trẻ nằm trong dải bình thường nhưng bị nêu là bất thường</div></div>
    <div><div class="lab">Ngược chiều</div><div class="s">nói "cao/tăng" khi trẻ thấp hơn nhóm chứng, hoặc ngược lại</div></div>
    <div><div class="lab">Nói quá</div><div class="s">từ mạnh ("đáng kể", "rõ rệt") khi |z| &lt; 1 hoặc |d| &lt; 0,3</div></div>
    <div><div class="lab">Tên không có</div><div class="s">tên đặc trưng không tồn tại — model viết tắt/gộp tên thật</div></div>
  </div>
  <div class="row">
    <div class="note" style="flex:1">
      <p><b>{"Không bịa số" if wrong_num == 0 else f"{wrong_num} con số trích sai"}, sai ở diễn giải.</b>
      {"Mọi con số z / giá trị mà hai model trích dẫn đều khớp số Specialist đưa vào. " if wrong_num == 0 else ""}
      {rng(bf)} mệnh đề không được dữ liệu của trẻ ủng hộ; {rng(inh)} lỗi chiều
      rơi đúng vào đặc trưng mà câu mẫu của Specialist đã sai. Hai nhầm lẫn từng lặp lại trước khi sửa — đọc <code>direction</code>
      (dấu SHAP) thành "giá trị thấp/cao", và đọc "(mức high)" (|z| lớn) thành "giá trị cao" — đã loại bỏ bằng cách tách
      <code>data_deviation</code> / <code>shap_direction</code> và sinh câu định vị theo z (xem slide các bước sửa).</p>
    </div>
    <div class="note warm" style="flex:1">
      <p><b>Câu mẫu sai nhiều nhất:</b> {top_txt}.<br>
      Nhãn tự động là sàng lọc thô bằng từ khoá tiếng Việt — đã soát tay các cờ và sửa các lỗi của bộ lọc;
      toàn văn từng ca kèm biểu đồ trong <code>outputs/agent_vs_data.html</code> để tự phán xét. n = 1 seed.</p>
    </div>
  </div>
  {extra}
  <div class="foot"><span>outputs/KET_QUA_MAS_MACDYS.md · outputs/exp_mas_trace_macdys/claims_audit*.csv</span><span>9 / 9</span></div>
</section>"""


# ------------------------------------------------------------------ cache .md

def md_table(header, rows):
    esc = lambda x: str(x).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    return "\n".join(["| " + " | ".join(map(esc, header)) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(map(esc, r)) + " |" for r in rows])


def results_md():
    R = json.loads(SR.RESULTS.read_text())
    keys = [k for k, _ in SR.CHANNEL_ROWS] + [k for k, _ in SR.MODEL_ROWS]
    names = dict(SR.CHANNEL_ROWS) | dict(SR.MODEL_ROWS)
    out = ["## 0. Bảng kết quả (slide 7–8)", ""]
    for seed in R["seeds"]:
        P = R["per_seed"][str(seed)]
        out += [f"**Seed {seed}** · 5-fold CV theo Subject", "",
                md_table(["ID", "Phương pháp", "Kênh", "Accuracy", "F1", "AUC", "Ca LLM fallback"],
                         [[i + 1, "RandomForest" if k.startswith("RF") else names[k],
                           names[k] if k.startswith("RF") else "3 kênh",
                           num(P[k]["acc"], 4), num(P[k]["f1"], 4), num(P[k]["auc"], 4), P[k].get("fallback", "—")]
                          for i, k in enumerate(keys) if k in P]), ""]
    M = R["mean"]
    out += [f"**Trung bình ± SD {len(R['seeds'])} seed**", "",
            md_table(["ID", "Phương pháp", "Kênh", "Accuracy", "F1", "AUC"],
                     [[i + 1, "RandomForest" if k.startswith("RF") else (
                         names[k] + ("" if M[k]["n_seeds"] == len(R["seeds"]) else
                                     f" ({M[k]['n_seeds']}/{len(R['seeds'])} seed, tạm thời)")),
                       names[k] if k.startswith("RF") else "3 kênh"]
                      + [f"{num(M[k][m]['mean'], 4)} ± " + (num(M[k][m]['sd'], 4) if M[k]["n_seeds"] > 1 else "—")
                         for m in ("acc", "f1", "auc")]
                      for i, k in enumerate(keys) if k in M]),
            ""]
    Hd = R["holdout"]
    P = Hd["methods"]
    out += [f"**Holdout validation (slide 8)** · một lần chia {1 - Hd['test_size']:.0%}/{Hd['test_size']:.0%} "
            f"phân tầng, seed {Hd['seed']}: train {Hd['n_train']} / test {Hd['n_test']} trẻ "
            f"({Hd['n_test'] - Hd['test_adhd']} Ctrl, {Hd['test_adhd']} ADHD) · test = "
            f"{', '.join(map(str, Hd['subjects']))} · MAS: `outputs/exp_mas_trace_macdys/<model>_holdout`", "",
            md_table(["ID", "Phương pháp", "Kênh", "Accuracy", "F1", "AUC"],
                     [[i + 1, "RandomForest" if k.startswith("RF") else names[k],
                       names[k] if k.startswith("RF") else "3 kênh",
                       num(P[k]["acc"], 4), num(P[k]["f1"], 4), num(P[k]["auc"], 4)]
                      for i, k in enumerate(keys) if k in P]),
            "", "- AUC dòng MAS = AUC của điểm hợp nhất luật (LLM chỉ chốt nhãn). Ca LLM fallback tính bằng báo "
            "cáo thuần luật để mọi dòng cùng n = 50.",
            "- **z định vị đưa cho Board tính theo rank** (`agents/specialist.py · Z_NORM`). Lượt cũ dùng z TB/SD "
            "(đã xoá ngày 27/09/2026) cho MAS + Nemotron: accuracy seed 40/41/42 = 0,780 / 0,760 / 0,820 "
            "(TB 0,787), F1 0,800 / 0,769 / 0,836; bản nháp 0,780 / 0,780 / 0,740; Critic đổi nhãn 8 / 3 / 4 ca. "
            "Chênh 3 seed không đủ để kết luận bên nào tốt hơn.",
            "- Vì sao đổi z: TB/SD trên ~18 Ctrl fold train thổi phồng z ở đuôi (trẻ 43: +5,40 so với +1,62 theo 22 "
            "Ctrl). So 4 cách trên 1332 cặp (`scripts/exp_robust_z.py`): chênh lớn nhất meansd 6,49 · median/MAD 11,49 "
            "· log 2,75 · rank 0,92; AUC 0,697 / 0,698 / 0,695 / 0,693. Rank bị chặn |z| ≤ 1,94 (18 Ctrl) nên hết "
            "phóng đại **một phần do cách xây dựng**; quy về phân vị thì 4 cách tương đương (Spearman ≈ 0,99). Cái giá: "
            "8% cặp chạm trần (mất độ phân giải ở đuôi), tỉ lệ |z| ≥ 0,8 ('mức high') 51% → 56%.", ""]
    return out


def claim_table_md(case, claims, stats):
    df = pd.read_csv("data/processed/features.csv")
    row = df[df.subject == int(case["subject_id"])].iloc[0]
    zg_map = {x["metric"]: x["contrast"] for r in case["specialist_reports"] for x in r["localized_findings"]}
    ctr = SR.train_ctrl_norms(case)
    c = claims[(claims.subject == int(case["subject_id"])) & (~claims.meta) & claims.feature.isin(list(stats))].copy()
    c["bad"] = c.status != "ỦNG HỘ"
    out = []
    for r in c.sort_values("bad", ascending=False).drop_duplicates("feature").itertuples():
        v = row[r.feature]
        zg = zg_map.get(r.feature, SR.z_of(v, ctr[r.feature]))
        za = SR.z_of(v, stats[r.feature]["ctrl"])
        kind, why = SR.verdict_of(r.status, zg, za)
        out.append([SR.VERDICT[kind][0] + " " + SR.VERDICT[kind][2], f"`{r.feature}`", sgn(zg), sgn(za), why, r.text])
    return [md_table(["Kết luận", "Đặc trưng", "z Board", "z 22 Ctrl", "Lý do", "Câu agent"], out)]


def models_md():
    if not SR.MODELS.exists():
        return []
    D = json.loads(SR.MODELS.read_text())
    return ["", f"**So giữa các model — bản cuối, seed {D['seed']}**", "",
            md_table(["Model", "Mệnh đề", "✓", "❌", "⚠", "Câu cường điệu (khi |z|<1)", "Câu ngoại ngữ", "Accuracy"],
                     [[m["name"], m["n"], f"{m['ok']:.0%}", f"{m['bad']:.0%}", f"{m['warn']:.0%}",
                       f"{m['strong']} ({m['strong_weak']:.0%})", format(m.get("foreign", 0), ".1%").replace(".", ","),
                       num(float(np.mean(m["acc"])), 3)] for m in D["models"]]), ""]


def stages_md():
    if not SR.STAGES.exists():
        return []
    D = json.loads(SR.STAGES.read_text())
    rows = [[i, st["name"], SR.STAGE_DESC.get(st["name"], ""), st["n"], f"{st['ok']:.0%}", f"{st['bad']:.0%}",
             f"{st['warn']:.0%}", f"{st['strong']} ({st['strong_weak']:.0%})",
             format(st.get("foreign", 0), ".1%").replace(".", ","), st.get("wrongref", "—"),
             num(float(np.mean(st["acc"])), 3)] for i, st in enumerate(D["stages"], 1)]
    return ["## 0b. Giảm phóng đại qua từng bước sửa (slide 11)", "",
            md_table(["#", "Bước", "Thay đổi", "Mệnh đề", "✓", "❌", "⚠", "Câu cường điệu (khi |z|<1)",
                      "Câu ngoại ngữ", "Gọi sai nhóm", "Accuracy"], rows), "",
            f"- MAS + Nemotron 3 Super, {len(D['tags'])} seed × 50 trẻ; mọi bước chấm bằng cùng bộ đối chiếu với dữ liệu gốc "
            "(`scripts/exp_audit_compare.py`). Bản cuối: toàn bộ đầu vào / đầu ra LLM bằng tiếng Anh.",
            *models_md(),
            "- Accuracy dao động 0,77–0,81 giữa các lần chạy vì bản nháp LLM đổi khi prompt đổi; với 3 seed, chênh lệch "
            "này không có ý nghĩa thống kê. Các bước sửa nhắm vào độ trung thực của lời giải thích.", ""]


def write_cache_md(data, rows, top, case, stats, claims):
    L = [f"# Kết quả MAS-ADHD — cách giao tiếp multi-agent của MacDys",
         "",
         f"_Cache sinh tự động bởi `scripts/make_slides_audit.py` ngày {date.today():%d/%m/%Y}. "
         "Dùng file này khi sửa báo cáo / slide — **không cần chạy lại LLM**._",
         "",
         "## Cấu hình",
         "",
         "- Kiến trúc: cách giao tiếp / can thiệp multi-agent của MacDys — `MASADHD_BOARD_MODE=macdys` (Board-LLM "
         "chốt nhãn, luật chỉ dự phòng); Critic dùng bộ kiểm tra của MAS-ADHD, **không** bật 4 hard gate MacDys. "
         "Critic yêu cầu sửa → Board-final chạy lại, có thể đổi nhãn.",
         "- Cùng cấu hình với lượt Nemotron ở slide 6 (`scripts/exp_macdys_board.py`). Một lượt thử bật thêm hard "
         "gate MacDys (`MASADHD_CRITIC_MODE=macdys`) cho accuracy cuối 0,660 so với nháp 0,780 — đã bỏ vì không phải "
         "mục tiêu (chỉ lấy ý tưởng MacDys, không bê nguyên code).",
         "- Dữ liệu: 50 trẻ (22 Ctrl / 28 ADHD off-med), `StratifiedGroupKFold(5)` theo Subject, seed 40 — **n = 1 seed**.",
         "- Model: " + "; ".join(f"{lab} (`{data[t][1]['model']}`)" for t, lab in TAGS) + ".",
         *([f"- **Chưa có trong cache:** {', '.join(PENDING)} — lượt chạy ngày 27/09/2026 bị Groq trả 429 ở cả "
            "hai khoá, 25/30 ca Board rơi về báo cáo thuần luật nên đã dừng và bỏ. Chạy lại bằng lệnh bên dưới "
            "khi quota hồi; các lời gọi đã thành công nằm sẵn trong `outputs/llm_cache/`."] if PENDING else []),
         "- Nguồn đầy đủ: `outputs/exp_mas_trace_macdys/<model>/cases.json` (toàn văn mọi báo cáo), `summary.json`, "
         "`claims_audit.csv`, `specialist_notes_audit.csv`; trang xem: `outputs/agent_vs_data.html`.",
         "- Lời gọi LLM được cache trong `outputs/llm_cache/` theo hash prompt — chạy lại cùng cấu hình sẽ đọc cache.",
         "",
         "Tái tạo từ đầu (chỉ khi đổi code/cấu hình):",
         "",
         "```bash",
         "MASADHD_BOARD_MODE=macdys .venv/bin/python scripts/exp_mas_trace.py "
         "--tag gptoss --out outputs/exp_mas_trace_macdys --workers 2",
         "MASADHD_BOARD_MODE=macdys LLM_ENV_FILE=.env.bak "
         "LLM_BASE_URL=https://integrate.api.nvidia.com/v1 LLM_MODEL=nvidia/nemotron-3-super-120b-a12b "
         'LLM_SYSTEM_PREFIX="/no_think " LLM_TPM_LIMIT=1000000 .venv/bin/python scripts/exp_mas_trace.py '
         "--tag nemotron --out outputs/exp_mas_trace_macdys --workers 4",
         ".venv/bin/python scripts/viz_agent_vs_data.py && .venv/bin/python scripts/make_slides_audit.py",
         "```",
         "",
         *results_md(),
         *stages_md(),
         "## 1. Critic có thật sự can thiệp? (slide 12)",
         "",
         md_table(["Seed 40 · 50 trẻ"] + [lab for _, lab in TAGS],
                  [[name.strip()] + [v[t] for t, _ in TAGS] for name, v in critic_rows(data)]),
         "",
         *[f"- {x}" for x in verdict_lines(data)],
         "",
         "### Các ca Critic đổi nhãn (nháp → cuối)",
         ""]
    ch_rows = []
    for t, lab in TAGS:
        cs, _ = changes(data[t][0], "board_draft", "board_final")
        for c in cs:
            gate = "; ".join(i["message"] for i in c["critic_report"]["issues"]
                             if i["severity"] == "blocking")[:220]
            ch_rows.append([short(lab), c["subject_id"], "ADHD" if c["label"] else "Ctrl",
                            RISK[c["rule"]["final_risk_level"]], RISK[c["board_draft"]["final_risk_level"]],
                            RISK[c["board_final"]["final_risk_level"]],
                            "đúng" if high(c, "board_final") == (c["label"] == 1) else "SAI", gate or "—"])
    L += [md_table(["Model", "Trẻ", "Thật", "Luật", "Nháp", "Cuối", "Kết quả", "Issue blocking của Critic"], ch_rows)
          if ch_rows else "_Không có ca nào._", ""]

    L += ["## 2. Agent có bịa thông tin không? (slide 13)", "",
          md_table(["Seed 40 · 50 trẻ", "Mệnh đề"] + STATUSES + ["Ca có ≥1 lỗi", "Lỗi chép từ câu mẫu"],
                   [[r["lab"], r["n"]] + [f"{r['cnt'][s]} ({pct(r['cnt'][s], r['n'])})" for s in STATUSES]
                    + ([f"{r['cases_bad']}/50", f"{r['inh']}/{r['err']}"] if r["cases_bad"] is not None else ["—", "—"])
                    for r in rows]),
          "",
          "- Con số trích sai (SỐ SAI): " + ", ".join(f"{short(r['lab'])} {r['wrong_num']}" for r in rows[:-1]),
          "- Câu mẫu Specialist sai nhiều nhất: " + ", ".join(f"`{m}` {v}/50" for m, v in top.items()),
          "- Định nghĩa nhãn: KHÔNG ỦNG HỘ = |z| < 0,5 mà bị nêu là bất thường · NGƯỢC CHIỀU = nói cao/tăng khi trẻ "
          "thấp hơn nhóm chứng hoặc ngược lại · NÓI QUÁ = từ mạnh khi |z| < 1 hoặc |d| < 0,3 · TÊN KHÔNG CÓ = tên đặc "
          "trưng không tồn tại. z = (giá trị trẻ − TB Ctrl) / SD Ctrl trên 50 trẻ. Nhãn tự động là sàng lọc thô.",
          "",
          f"## 3. Ca minh hoạ (slide 9–10) — trẻ {case['subject_id']}, nhóm thật {'ADHD' if case['label'] else 'Ctrl'}",
          "",
          f"- Luật {RISK[case['rule_risk_level']]} → Board nháp {RISK[case['board_draft']['final_risk_level']]} → "
          f"Critic {case['critic_report']['verdict']} → cuối {RISK[case['board_final']['final_risk_level']]}",
          *[f"- `{r.feature}` · {r.status} · z trẻ {sgn(r.z) if pd.notna(r.z) else '—'} · «{r.text}»"
            for r in claims[(claims.subject == int(case['subject_id'])) & (~claims.meta)].itertuples()],
          f"- Toàn văn báo cáo: `cases.json` khoá `{int(case['subject_id']):02d}`",
          "",
          "Bảng đối chiếu từng claim (slide 10):",
          "",
          *claim_table_md(case, claims, stats),
          "- **Slide 10 vẽ MỘT trục z chung cho cả 4 biểu đồ**, theo đúng thang Board nhận (Ctrl fold train); "
          "mọi trẻ được quy về thang này, vạch đen = số z Board trích; z so với 22 Ctrl chỉ ghi ở ô xám. "
          "z Board trích = z Specialist tính so với Ctrl của **fold train** "
          "(`agents/specialist.py · _localized_findings`, `norms = Ctrl của df_tr`) — Board chép đúng số này, "
          "không bịa. z so với 22 Ctrl tính trên toàn bộ dữ liệu. Hai thang lệch vì fold train bỏ ra các trẻ Ctrl "
          "của bucket test (có chính trẻ đang xét) nên SD nhỏ hơn; với trẻ 43: `gaze_off_grid_distractor` "
          "+5,40 so với +1,62, `gaze_distractor_cost` +3,51 so với +1,91.",
          "",
          "## 4. Từng ca", ""]
    c_ok = claims[~claims.meta]
    per = []
    for t, lab in TAGS:
        for c in data[t][0]:
            sid = int(c["subject_id"])
            g = c_ok[(c_ok.tag == t) & (c_ok.subject == sid)]
            per.append([short(lab), sid, "ADHD" if c["label"] else "Ctrl", RISK[c["rule"]["final_risk_level"]],
                        RISK[c["board_draft"]["final_risk_level"]], RISK[c["board_final"]["final_risk_level"]],
                        f'{c["critic_report"]["verdict"]} ({"LLM" if c["critic_source"] == "llm" else "luật"})',
                        len(c["critic_report"]["issues"]), f"{int((g.status != 'ỦNG HỘ').sum())}/{len(g)}"])
    L += [md_table(["Model", "Trẻ", "Thật", "Luật", "Nháp", "Cuối", "Critic", "Issue", "Mệnh đề lỗi"], per), "",
          "## 5. Mọi mệnh đề bị gắn cờ (báo cáo cuối)", ""]
    flagged = c_ok[c_ok.status != "ỦNG HỘ"].sort_values(["tag", "subject"])
    L += [md_table(["Model", "Trẻ", "Nhãn", "Đặc trưng", "z trẻ", "d nhóm", "Mệnh đề"],
                   [[short(dict(TAGS)[r.tag]), r.subject, r.status, f"`{r.feature}`",
                     sgn(r.z) if pd.notna(r.z) else "—", sgn(r.d) if pd.notna(r.d) else "—", r.text]
                    for r in flagged.itertuples()]), ""]
    CACHE_MD.write_text("\n".join(L), encoding="utf8")


# ------------------------------------------------------------------ main

def renumber(deck: str) -> str:
    """Đánh lại số trang ở chân mọi slide theo thứ tự thật trong deck."""
    total = deck.count('<section class="slide')
    k = iter(range(1, total + 1))
    deck = re.sub(r'(<div class="foot"><span>.*?</span>)<span>\d+ / \d+</span>',
                  lambda m: f"{m.group(1)}<span>{next(k)} / {total}</span>", deck, flags=re.S)
    return re.sub(r'<span class="count" id="count">\d+ / \d+</span>',
                  f'<span class="count" id="count">1 / {total}</span>', deck)


def doctor_note(levy):
    """Một dòng về báo cáo cho bác sĩ: kiểm tra số liệu tự động trên 50 ca của mỗi model."""
    parts = []
    for t, lab in levy:
        reps = [c.get("clinical_report") for c in json.loads((ROOT / t / "cases.json").read_text()).values()]
        if not any(reps):
            p = ROOT / t / f"clinical_reports_{'nemotron' if 'nemotron' in t else 'gptoss'}.json"
            reps = list(json.loads(p.read_text()).values()) if p.exists() else []
        reps = [r for r in reps if r]
        if reps:
            ok = sum(not r["check_errors"] for r in reps)
            llm = sum(r["source"] == "llm" for r in reps)
            parts.append(f"{short(lab)}: {ok}/{len(reps)} báo cáo đạt kiểm tra (LLM viết {llm}, khuôn mẫu {len(reps) - llm})")
    if not parts:
        return ""
    return ('<p class="sub"><b>Báo cáo cuối cho bác sĩ</b> (slide báo cáo bác sĩ): mọi con số phải có trong bằng chứng câu đó '
            'dẫn, nên bịa số bị chặn tự động — ' + " · ".join(parts) + ".</p>")


def main():
    data = {t: load(t) for t, _ in TAGS}
    df = pd.read_csv("data/processed/features.csv")
    df = df[df.label.notna()].reset_index(drop=True)
    stats = feature_stats(df)
    claims_all = pd.read_csv(ROOT / "claims_audit.csv")
    claims = claims_all[claims_all.tag.isin(dict(TAGS))]   # slide 12-13 + cache .md: chỉ 3 model gốc
    notes = pd.read_csv(ROOT / "specialist_notes_audit.csv")
    rows, top = audit_rows(claims, notes)

    # ca minh hoạ cho file .md (hệ cũ, seed 40) — giữ nguyên để cache .md không đổi
    main_tag = "nemotron" if any(t == "nemotron" for t, _ in TAGS) else TAGS[0][0]
    case = SR.pick_case(data[main_tag][0], claims[claims.tag == main_tag])

    # ---- từ slide 23: hệ cuối (Lévy, seed 42), hai model, trẻ FOCUS_SID
    levy = [(t, lab) for t, lab in LEVY_TAGS if (ROOT / t / "cases.json").exists()]
    ldata = {t: load(t) for t, _ in levy}
    case_by = {t: next(c for c in ldata[t][0] if int(c["subject_id"]) == FOCUS_SID) for t, _ in levy}
    s9 = SR.slide_compare(case_by, {t: short(lab) for t, lab in levy}, FOCUS_SID)
    df2 = pd.read_csv(os.environ["MASADHD_FEATURES"])
    row2 = df2[(df2.subject == FOCUS_SID) & df2.label.notna()].iloc[0]
    nem = "nemotron_fullev2_newagents_s42"
    s11 = SR.slide_evidence_selection(case_by[nem], case_by[nem], short(dict(levy)[nem]), row2)
    cl = pd.read_csv(ROOT / "claims_audit_levy.csv")
    nt = pd.read_csv(ROOT / "specialist_notes_audit_levy.csv")
    full = [(t, lab) for t, lab in levy if len(ldata[t][0]) >= 50]   # thống kê 50 trẻ: chỉ lượt chạy đủ
    rows_l, top_l = audit_rows(cl[cl.tag.isin(dict(full))], nt, full)
    tail = (TAIL_BEGIN + s11 + SR.slide_fix_stages() + slide_critic(ldata, full, "Seed 42")
            + slide_summary(rows_l, top_l, "Seed 42", doctor_note(full)) + "\n" + TAIL_END + "\n")
    block = BEGIN + SR.slide_results_seed(40) + SR.slide_results_holdout() + s9 + "\n" + END + "\n"
    deck = DECK.read_text(encoding="utf8")
    if BEGIN in deck:
        deck = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END) + "\n?", lambda _: block, deck, flags=re.S)
    else:
        deck = deck.replace("</div><!-- /track -->", block + "\n</div><!-- /track -->")
    if TAIL_BEGIN in deck:
        deck = re.sub(re.escape(TAIL_BEGIN) + ".*?" + re.escape(TAIL_END) + "\n?", lambda _: tail, deck, flags=re.S)
    else:   # sau các slide báo cáo bác sĩ / product nếu đã có
        anchor = next(m for m in ("<!-- REPLAY:END -->", "<!-- STATIC:END -->", "<!-- CLINREP:END -->", END) if m in deck)
        deck = deck.replace(anchor, anchor + "\n\n" + tail, 1)
    if "slide kiểm toán agent" not in deck:
        deck = deck.replace("  /* ---------- in ra PDF", EXTRA_CSS + "\n  /* ---------- in ra PDF")
    if "slide kết quả kiểu MacDys" not in deck:
        deck = deck.replace("  /* ---------- in ra PDF", SR.CSS + "\n  /* ---------- in ra PDF")
    js = "<!-- LINKS:BEGIN -->" + SR.JS + "<!-- LINKS:END -->"
    if "<!-- LINKS:BEGIN -->" in deck:
        deck = re.sub(r"<!-- LINKS:BEGIN -->.*?<!-- LINKS:END -->", lambda _: js, deck, flags=re.S)
    else:
        deck = deck.replace("</body>", js + "\n</body>")
    deck = renumber(deck)
    DECK.write_text(deck, encoding="utf8")
    write_cache_md(data, rows, top, case, stats, claims)
    print("đã cập nhật", DECK, "—", deck.count('<section class="slide'), "slide · ca minh hoạ: trẻ", FOCUS_SID,
          "· cache:", CACHE_MD)


if __name__ == "__main__":
    main()
