"""Slide "toàn văn lời diễn giải của agent" đặt TRƯỚC slide ánh nhìn của mỗi trẻ trong outputs/slide_gaze_cases.html.

Cùng format slide báo cáo cho bác sĩ của deck chính (scripts/slide_clinical_report.py), chỉ bản đủ giải thích
(clinical_reports_nemotron_num.json, MASADHD_FULL_COVERAGE: nêu mọi bằng chứng, thêm mục "Other observations" cho chỉ số
lệch rõ mà Specialist không đưa lên Board). Đầu khung ghi độ bao phủ: số mục trong gói bằng chứng được nêu, chung và
riêng kênh ánh nhìn.

Khối REP<n>:BEGIN / REP<n>:END đặt ngay trước khối slide ánh nhìn tương ứng (STATIC / GAZE2 / GAZE3).

    .venv/bin/python scripts/slide_gaze_reports.py
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.eval_report_coverage import cited_features  # noqa: E402
from scripts.make_slides_audit import renumber  # noqa: E402
from scripts.slide_clinical_report import CSS, LEVEL, chips  # noqa: E402

DECK = Path("outputs/slide_gaze_cases.html")
RUN = Path("outputs/exp_mas_trace_macdys/nemotron_fullev2_newagents_s42")
CHILDREN = [("03", "STATIC", "REP1"), ("18", "GAZE2", "REP2"), ("30", "GAZE3", "REP3")]


def box(case, rep, label, pack):
    ok = case["board_final"]["final_risk_level"] == ("high_risk" if case["label"] == 1 else "low_risk")
    feats = {e["feature"] for e in pack}
    gaze = {e["feature"] for e in pack if "eye" in e["domain"].lower()}
    got = cited_features(rep) & feats
    obs = "".join(f'<li><b>{html.escape(o["domain"])}.</b> {chips(o["text"])}</li>' for o in rep["observations"])
    con = "".join(f"<li>{chips(t)}</li>" for t in rep["against"]) or "<li>—</li>"
    oth = "".join(f'<li><b>{html.escape(o["domain"])}.</b> {chips(o["text"])}</li>' for o in rep.get("other_observations", []))
    ivs = "".join(f'<li><b>{html.escape(i["focus_area"])}</b> <span class="cr-pr">{i["priority"]}</span>: '
                  f'{html.escape(i["suggested_action"])} <span class="cr-why">— {chips(i["reason"])}</span></li>'
                  for i in rep.get("interventions", [])) or "<li>—</li>"
    src = "bản khuôn mẫu" if rep["source"] == "template" else "LLM viết"
    chk = ("đạt kiểm tra" if not rep["check_errors"] else f'{len(rep["check_errors"])} lỗi') + f" · {src}"
    cov = (f'nêu {len(got)}/{len(feats)} bằng chứng · ánh nhìn {len(got & gaze)}/{len(gaze)}')
    return f'''<div class="cr-col">
      <h3>{html.escape(label)} <span class="{"cr-v" if ok else "cr-x"}">{"✓" if ok else "✗"}</span>
        <span class="cr-chk">{chk}</span> <span class="cr-chk cr-cov">{cov}</span></h3>
      <div class="cr-box">
        <p><b>Final risk level:</b> {LEVEL.get(rep["risk_level"], rep["risk_level"])}, confidence {rep["confidence"]:.2f}.
          {html.escape(rep.get("agreement", ""))}</p>
        <p><b>Integrated rationale:</b> {chips(rep["summary"])}</p>
        <p><b>Converging evidence:</b></p><ul>{obs}</ul>
        <p><b>Conflicting evidence:</b></p><ul>{con}</ul>
        {f'<p><b>Other observations</b> <span class="cr-why">(seen in the test, not weighed for the conclusion)</span><b>:</b></p><ul>{oth}</ul>' if oth else ""}
        <p><b>Intervention suggestions:</b></p><ul>{ivs}</ul>
        <p><b>Uncertainty:</b> {chips(rep["uncertainty"])}</p>
        <p><b>Recommendation:</b> {chips(rep["recommendation"])}</p>
      </div>
    </div>'''


def slide(sid, cases, new, marker):
    case, pack = cases[sid], new[sid]["evidence"]
    truth = "ADHD" if case["label"] == 1 else "Ctrl"
    cols = box(case, new[sid], "Lời diễn giải của agent — viết bởi Nemotron-3.5-Super-120B (kết luận: Board Nemotron-3-Super)", pack)
    return f'''<!-- {marker}:BEGIN -->
<section class="slide">
{CSS}
<style>
  .cr-cov{{background:#F6E7DD!important;color:var(--warm)!important}}
  .gr{{grid-template-columns:1fr!important}}
  .gr .cr-box{{column-count:2;column-gap:28px;max-height:650px;overflow-y:auto}}
  .gr .cr-box p,.gr .cr-box li{{break-inside:avoid}}
</style>
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Toàn văn lời diễn giải của agent cho bác sĩ · trẻ #{int(sid)} ({truth}) — slide sau đối chiếu
    phần ánh nhìn trên đường đi thật của mắt</span></p>
  <div class="cr gr">{cols}</div>
  <p class="cr-sub">Báo cáo viết SAU khi Board đã chốt nhãn và độ tin cậy (accuracy, F1, AUC không đổi). Mỗi bằng chứng được nêu
    kèm SỐ LIỆU (giá trị của trẻ vs giá trị điển hình của Ctrl, thứ hạng x/y Ctrl); lời văn gọn (&lt; 450 từ, không tính số) và bắt buộc nêu đủ mọi chỉ số ánh nhìn THẤY ĐƯỢC trên bảng ô chấm (slide sau) và mọi bằng chứng mạnh; chỉ số
    ánh nhìn lệch rõ mà Specialist không đưa lên Board nằm riêng ở "Other observations".
    Mã <span class="cr-e">E#</span> = mục trong gói bằng chứng.</p>
  <div class="foot"><span>agents/reporter.py (MASADHD_FULL_COVERAGE) · {RUN.name}/clinical_reports_nemotron_num.json ·
    scripts/slide_gaze_reports.py</span><span>0 / 0</span></div>
</section>
<!-- {marker}:END -->'''


def main():
    cases = json.loads((RUN / "cases.json").read_text())
    new = json.loads((RUN / "clinical_reports_nemotron_num.json").read_text())
    deck = DECK.read_text()
    for sid, before, marker in CHILDREN:
        block = slide(sid, cases, new, marker)
        if f"<!-- {marker}:BEGIN -->" in deck:
            deck = re.sub(rf"<!-- {marker}:BEGIN -->.*?<!-- {marker}:END -->", lambda m: block, deck, flags=re.S)
        else:
            deck = deck.replace(f"<!-- {before}:BEGIN -->", block + f"\n\n<!-- {before}:BEGIN -->", 1)
    DECK.write_text(renumber(deck))
    print("ok", DECK, deck.count('<section class="slide'), "slide")


if __name__ == "__main__":
    main()
