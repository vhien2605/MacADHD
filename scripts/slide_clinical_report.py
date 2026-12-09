"""Sinh 2 slide "Báo cáo cuối cho bác sĩ" (agents/reporter.py, gọi trong bước finalize) — hai model.

  A. Báo cáo Board đầy đủ (slide so sánh model ngay trước) được ánh xạ 1-1 sang báo cáo cho bác sĩ: cùng các mục
     Final risk level · Integrated rationale · Converging · Conflicting · Intervention suggestions · Uncertainty ·
     Recommendation, viết bằng tiếng Anh tự nhiên, mỗi câu dẫn mã bằng chứng [E#]. gpt-oss-120b | Nemotron.
  B. Gói bằng chứng (chung cho hai model — Specialist tất định) + kiểm tra tự động trên 50 ca của mỗi model.

Báo cáo của model nào lấy từ trace của chính model đó: lượt gpt-oss viết trong finalize (cases.json →
clinical_report); lượt Nemotron viết sau bằng scripts/run_clinical_reports.py --name nemotron.
Ghi giữa marker CLINREP:BEGIN / CLINREP:END, ngay sau AUDIT:END.

    .venv/bin/python scripts/slide_clinical_report.py --subject 3
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.reporter import JARGON  # noqa: E402
from scripts.make_slides_audit import renumber  # noqa: E402

DECK = Path("outputs/bao_cao_slide.html")
ROOT = Path("outputs/exp_mas_trace_macdys")
MODELS = [("gptoss_fullev2_newagents_s42", "gptoss", "gpt-oss-120b"),
          ("nemotron_fullev2_newagents_s42", "nemotron", "Nemotron-3-Super-120B")]
LEVEL = {"high_risk": "high risk", "low_risk": "low risk"}


def vn(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def chips(text):
    return re.sub(r"\[(E\d+)\]", r'<span class="cr-e">\1</span>', html.escape(text))


def load(tag, name):
    """(cases, báo cáo cho bác sĩ) của một lượt: ưu tiên báo cáo viết trong finalize, rồi file chạy sau."""
    cases = json.loads((ROOT / tag / "cases.json").read_text())
    reps = {k: c["clinical_report"] for k, c in cases.items() if c.get("clinical_report")}
    f = ROOT / tag / f"clinical_reports_{name}.json"
    if f.exists():   # bản viết lại sau (bộ kiểm tra mới hơn) ưu tiên hơn bản viết trong finalize
        reps = {**reps, **json.loads(f.read_text())}
    return cases, reps


def recheck(r):
    """Kiểm tra lại báo cáo đã lưu bằng bộ kiểm tra HIỆN TẠI (các lượt chạy trước có thể dùng bộ cũ hơn)."""
    from agents.reporter import check_report
    from agents.schemas import EvidenceRef
    raw = {"integrated_rationale": r["summary"],
           "converging_evidence": [{"domain": o["domain"], "text": o["text"]} for o in r["observations"]],
           "conflicting_evidence": r["against"], "intervention_suggestions": r.get("interventions", []),
           "uncertainty_note": r["uncertainty"], "recommendation": r["recommendation"]}
    return check_report(raw, [EvidenceRef(**e) for e in r["evidence"]], r["risk_level"],
                        frozenset({f'{r["confidence"]:.2f}'}))


def stats(cases, reps):
    def share(texts):
        ss = [s for t in texts for s in re.split(r"(?<=[.;!?])\s+", t.strip()) if s]
        return sum(any(re.search(p, s) for p in JARGON) for s in ss), len(ss)
    b = c = (0, 0)
    for sid, r in reps.items():
        bf = cases[sid]["board_final"]
        x = share([bf["integrated_rationale"], *bf["converging_evidence"], *bf["conflicting_evidence"],
                   bf["uncertainty_note"], bf["recommendation"]])
        y = share([r["summary"], *[o["text"] for o in r["observations"]], *r["against"], r["uncertainty"],
                   *[" ".join([i["focus_area"], i["reason"], i["suggested_action"]]) for i in r.get("interventions", [])],
                   r["recommendation"]])
        b, c = (b[0] + x[0], b[1] + x[1]), (c[0] + y[0], c[1] + y[1])
    obs = [o for r in reps.values() for o in r["observations"]]
    return dict(n=len(reps), board=b, clin=c, obs=len(obs),
                cited=sum(bool(re.search(r"\[E\d+\]", o["text"])) for o in obs),
                with_num=sum(bool(re.search(r"\d", re.sub(r"\[E\d+\]", "", o["text"]))) for o in obs),
                ok=sum(not recheck(r) for r in reps.values()),
                first=sum(r["source"] == "llm" and r["repair_rounds"] == 0 for r in reps.values()),
                fixed=sum(r["source"] == "llm" and r["repair_rounds"] > 0 for r in reps.values()),
                tmpl=sum(r["source"] == "template" for r in reps.values()),
                same=sum(r["risk_level"] == cases[s]["board_final"]["final_risk_level"] for s, r in reps.items()))


def report_box(case, rep, label):
    ok = case["board_final"]["final_risk_level"] == ("high_risk" if case["label"] == 1 else "low_risk")
    obs = "".join(f'<li><b>{html.escape(o["domain"])}.</b> {chips(o["text"])}</li>' for o in rep["observations"])
    con = "".join(f"<li>{chips(t)}</li>" for t in rep["against"]) or "<li>—</li>"
    ivs = "".join(f'<li><b>{html.escape(i["focus_area"])}</b> <span class="cr-pr">{i["priority"]}</span>: '
                  f'{html.escape(i["suggested_action"])} <span class="cr-why">— {chips(i["reason"])}</span></li>'
                  for i in rep.get("interventions", [])) or "<li>—</li>"
    chk = ("đạt kiểm tra" if not rep["check_errors"] else f'{len(rep["check_errors"])} lỗi') + \
          (" · bản khuôn mẫu" if rep["source"] == "template" else
           f' · {"sửa 1 vòng" if rep["repair_rounds"] else "đạt ngay"}')
    return f'''<div class="cr-col">
      <h3>{html.escape(label)} <span class="{"cr-v" if ok else "cr-x"}">{"✓" if ok else "✗"}</span>
        <span class="cr-chk">{chk}</span></h3>
      <div class="cr-box">
        <p><b>Final risk level:</b> {LEVEL.get(rep["risk_level"], rep["risk_level"])}, confidence {rep["confidence"]:.2f}.
          {html.escape(rep.get("agreement", ""))}</p>
        <p><b>Integrated rationale:</b> {chips(rep["summary"])}</p>
        <p><b>Converging evidence:</b></p><ul>{obs}</ul>
        <p><b>Conflicting evidence:</b></p><ul>{con}</ul>
        <p><b>Intervention suggestions:</b></p><ul>{ivs}</ul>
        <p><b>Uncertainty:</b> {chips(rep["uncertainty"])}</p>
        <p><b>Recommendation:</b> {chips(rep["recommendation"])}</p>
      </div>
    </div>'''


def slide_a(data, sid):
    cols = "".join(report_box(data[t][0][sid], data[t][1][sid], lab) for t, _, lab in MODELS
                   if t in data and sid in data[t][1])
    return f'''<section class="slide">
{CSS}
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Báo cáo Board (slide trước) ánh xạ sang báo cáo cuối cho bác sĩ — cùng các mục, viết tự
    nhiên, mỗi câu dẫn mã bằng chứng · trẻ {int(sid)}</span></p>
  <div class="cr">{cols}</div>
  <p class="cr-sub">Không thêm agent: đây là bước xuất báo cáo của Board-final. Mức nguy cơ / độ tin cậy chép nguyên; chỉ
    diễn đạt lại tên biến, z, SHAP thành điều trẻ đã làm trong bài test, kèm số của trẻ so với trẻ đối chứng.
    Mã <span class="cr-e">E#</span> tra ở slide sau.</p>
  <div class="foot"><span>agents/reporter.py (gọi trong finalize) · outputs/exp_mas_trace_macdys/*_newagents_s42 ·
    scripts/slide_clinical_report.py</span><span>0 / 0</span></div>
</section>'''


def slide_b(data, sid, S):
    cited = {t: {i for o in data[t][1][sid]["observations"] for i in re.findall(r"\[(E\d+)\]", o["text"])}
             | {i for x in data[t][1][sid]["against"] for i in re.findall(r"\[(E\d+)\]", x)}
             | {i for x in data[t][1][sid]["interventions"] for i in re.findall(r"\[(E\d+)\]", x["reason"])}
             | set(re.findall(r"\[(E\d+)\]", data[t][1][sid]["summary"])) for t, _, _ in MODELS if t in data}
    ev = next(iter(data.values()))[1][sid]["evidence"]
    rows = []
    for e in ev:
        marks = "".join(f'<td class="c">{"✓" if e["id"] in cited[t] else ""}</td>' for t, _, _ in MODELS if t in data)
        link = {"higher_risk": "ADHD-like", "lower_risk": "typical"}.get(e["points_to"], "unclear")
        z = "—" if e["z"] is None else f'{e["z"]:+.2f}'
        auc = "—" if e["adhd_auc"] is None else f'{e["adhd_auc"]:.2f}'
        st = {"rõ": "strong", "vừa": "moderate", "nhẹ": "weak"}[e["strength"]]
        rows.append(f'<tr><td><span class="cr-e">{e["id"]}</span></td><td>{html.escape(e["domain"])}</td>'
                    f'<td>{html.escape(e["finding"])}</td><td class="n">{e["child"] or "—"}</td>'
                    f'<td class="n">{e["typical"] or "—"}</td><td>{e["comparison"]}</td><td>{link} · {st}</td>'
                    f'<td class="k"><code>{e["feature"]}</code> z {z} · AUC {auc}</td>{marks}</tr>')
    heads = "".join(f'<th>{lab.split("-")[0]}</th>' for t, _, lab in MODELS if t in data)

    def cell(f):
        return "".join(f"<td><b>{f(S[t])}</b></td>" for t, _, _ in MODELS if t in S)
    pc = lambda a, b: f"{100 * a / max(b, 1):.0f}%"  # noqa: E731
    stat_rows = [
        ("Câu có thuật ngữ mô hình — Board → báo cáo bác sĩ", lambda s: f'{pc(*s["board"])} → {pc(*s["clin"])}'),
        ("Mục converging có dẫn mã bằng chứng", lambda s: f'{s["cited"]}/{s["obs"]}'),
        ("Mục converging có số liệu cụ thể", lambda s: f'{s["with_num"]}/{s["obs"]}'),
        ("Báo cáo đạt toàn bộ kiểm tra", lambda s: f'{s["ok"]}/{s["n"]}'),
        ("LLM đạt ngay · sau 1 vòng sửa · khuôn mẫu", lambda s: f'{s["first"]} · {s["fixed"]} · {s["tmpl"]}'),
        ("Giữ đúng nhãn của Board", lambda s: f'{s["same"]}/{s["n"]}'),
    ]
    stat_html = "".join(f"<tr><td>{n}</td>{cell(f)}</tr>" for n, f in stat_rows)
    return f'''<section class="slide alt">
  <p class="eyebrow">3 · Thực nghiệm và kết quả</p>
  <p class="sub-h">Kết quả: <span>Gói bằng chứng của báo cáo — lời cho bác sĩ, số liệu cho người kiểm tra · trẻ {int(sid)}</span></p>
  <table class="cr-t"><thead><tr><th>Mã</th><th>Lĩnh vực</th><th>Trẻ khác trẻ đối chứng thế nào</th><th>Trẻ</th>
    <th>Trẻ đối chứng: trung vị (10–90%)</th><th>Xếp hạng</th><th>Liên quan ADHD</th><th>Số liệu kiểm toán</th>{heads}
    </tr></thead><tbody>{"".join(rows)}</tbody></table>
  <p class="cr-sub">Gói bằng chứng dựng tất định từ báo cáo Specialist + dữ liệu thô của trẻ + trẻ Ctrl của fold train, nên giống
    nhau ở hai model; cột cuối = model nào dẫn mã đó. Bằng chứng chỉ có xếp hạng (đồng tử, ánh mắt) là chỉ số không có đơn vị tự nhiên.</p>
  <div class="row">
    <div class="note cr-note" style="flex:1"><h3 style="margin-bottom:4px">Kiểm tra tự động mỗi báo cáo</h3><ul style="margin:0">
      <li>Mã E# phải có trong gói; mục converging phải cùng chiều kết luận và nhắc đủ bằng chứng mạnh.</li>
      <li><b>Mọi con số phải có trong bằng chứng câu đó dẫn</b> — chặn bịa số.</li>
      <li>Không tên biến / z / SHAP / AUC; không chen chữ ngoài tiếng Anh; không lặp từ.</li>
      <li>Sai → 1 vòng sửa có phản hồi; vẫn sai → báo cáo khuôn mẫu từ gói bằng chứng.</li></ul></div>
    <div class="note warm" style="flex:1.2"><h3 style="margin-bottom:4px">Toàn bộ ca đã chạy · seed 42 · Gaze Lévy</h3>
      <table class="mini"><thead><tr><th></th>{"".join(f'<th>{lab.split("-")[0]} · {S[t]["n"]} ca</th>' for t, _, lab in MODELS if t in S)}</tr></thead><tbody>{stat_html}</tbody></table></div>
  </div>
  <div class="foot"><span>agents/reporter.py · scripts/run_clinical_reports.py · scripts/slide_clinical_report.py</span><span>0 / 0</span></div>
</section>'''


CSS = '''<style>
  .cr{display:grid;grid-template-columns:1fr 1fr;gap:20px;align-items:start}
  .cr h3{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .cr-x{color:#C0392B;font-size:20px} .cr-v{color:#2E9E5B;font-size:20px}
  .cr-chk{font-size:11px;font-weight:600;color:var(--teal);background:var(--teal-soft);border-radius:9px;padding:1px 8px}
  .cr-sub{font-size:12px;color:var(--muted);margin:4px 0 6px}
  .cr-box{background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px 14px}
  .cr-box p{margin:0 0 5px;font-size:12px;line-height:1.5;color:var(--ink)}
  .cr-box ul{margin:0 0 6px;padding-left:18px} .cr-box li{margin-bottom:3px;font-size:12px!important;line-height:1.45!important;color:var(--ink)}
  .cr-pr{font-size:10px;font-weight:700;text-transform:uppercase;color:var(--warm)} .cr-why{color:var(--muted)}
  .cr-e{display:inline-block;background:var(--teal-soft);color:var(--teal);border-radius:8px;padding:0 6px;
    font-size:10px;font-weight:700;margin-left:2px}
  table.cr-t{width:100%;border-collapse:collapse;font-size:11px;background:#fff}
  table.cr-t th{text-align:left!important;font-weight:600;color:var(--muted);border-bottom:1px solid var(--line);padding:4px 6px}
  table.cr-t td{padding:3px 6px;border-bottom:1px solid #F0EDE6;vertical-align:top;text-align:left}
  table.cr-t td.n{white-space:nowrap;font-variant-numeric:tabular-nums} table.cr-t td.c{text-align:center;color:#2E9E5B;font-weight:700}
  table.cr-t td.k{color:var(--muted);font-size:10px} table.cr-t code{font-size:9.5px}
  .cr-note li{font-size:12.5px!important;line-height:1.5}
</style>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, default=3)
    args = ap.parse_args()
    sid = f"{args.subject:02d}"
    data = {t: load(t, name) for t, name, _ in MODELS if (ROOT / t / "cases.json").exists()}
    data = {t: d for t, d in data.items() if sid in d[1]}
    S = {t: stats(*d) for t, d in data.items()}
    block = "<!-- CLINREP:BEGIN -->\n" + slide_a(data, sid) + "\n" + slide_b(data, sid, S) + "\n<!-- CLINREP:END -->"
    deck = DECK.read_text()
    if "<!-- CLINREP:BEGIN -->" in deck:
        deck = re.sub(r"<!-- CLINREP:BEGIN -->.*?<!-- CLINREP:END -->", lambda m: block, deck, flags=re.S)
    else:
        deck = deck.replace("<!-- AUDIT:END -->", "<!-- AUDIT:END -->\n\n" + block, 1)
    DECK.write_text(renumber(deck))
    print("ok", {t: S[t] for t in S})


if __name__ == "__main__":
    main()
