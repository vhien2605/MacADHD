"""
Viết báo cáo cuối cho bác sĩ (agents/reporter.py, gọi trong finalize) lên một trace MAS đã có, không chạy lại Specialist/Board/Critic.

Dựng lại đúng fold của trace (StratifiedGroupKFold 5 bucket, seed của trace) để có `row` (giá trị thô của trẻ)
và `norms` (trẻ Ctrl của tập train) — y hệt những gì node clinical_report nhận trong workflow. Kiểm chéo:
bucket của từng ca phải khớp, và câu "x/y trẻ đối chứng" tính lại phải khớp ctrl_rank Specialist đã đưa.

Ghi outputs/exp_mas_trace_macdys/<tag>/clinical_reports.json + in thống kê:
  - tỉ lệ câu có thuật ngữ mô hình (tên biến, z=...) trong lời Board so với báo cáo bác sĩ
  - tỉ lệ câu quan sát có dẫn bằng chứng, tỉ lệ ca đạt bộ kiểm tra số liệu, số ca phải sửa / rơi về khuôn mẫu

Model của Reporter: gpt-oss-120b qua Groq (mặc định của LLMClient). Đã thử Nemotron-3-Super (cùng model với Board):
tắt thinking thì câu văn chép nguyên ô bảng; bật thinking thì hay trả JSON hỏng tên khoá, lặp chữ ("rối rối"), chen
chữ Hàn — và ~20 phút/ca. Reporter không đổi nhãn nên đổi model ở tầng này không ảnh hưởng accuracy/AUC.

    MASADHD_GAZE=levy .venv/bin/python scripts/run_clinical_reports.py --tag nemotron_fullev2_newagents_s42
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.llm import LLMClient  # noqa: E402
from agents.reporter import JARGON, run_reporter  # noqa: E402

MODEL_TERMS = JARGON
from agents.schemas import BoardReport, SpecialistReport  # noqa: E402
from scripts._bench import load_features  # noqa: E402

ROOT = Path(os.environ.get("MASADHD_TRACE_ROOT", "outputs/exp_mas_trace_macdys"))


def sentences(text):
    return [s for s in re.split(r"(?<=[.;!?])\s+", text.strip()) if s]


def jargon_share(texts):
    ss = [s for t in texts for s in sentences(t)]
    bad = sum(any(re.search(p, s) for p in MODEL_TERMS) for s in ss)
    return bad, len(ss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--features", default="data/processed/features_v2_nowisc.csv")
    ap.add_argument("--subjects", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-llm", action="store_true", help="chỉ dùng bản khuôn mẫu (kiểm tra gói bằng chứng)")
    ap.add_argument("--name", default="gptoss", help="hậu tố file kết quả: clinical_reports_<name>.json (theo model viết)")
    args = ap.parse_args()

    run = ROOT / args.tag
    cases = json.loads((run / "cases.json").read_text())
    seed = json.loads((run / "summary.json").read_text())["seed"]
    df, y, groups = load_features(args.features)
    jobs = []
    for b, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df.index.to_numpy(), y, groups), 1):
        norms = df.iloc[tr][df.iloc[tr].group == "Ctrl"]
        for p in te:
            sid = f"{int(df.loc[p].subject):02d}"
            if args.subjects and int(sid) not in args.subjects:
                continue
            c = cases[sid]
            assert c["bucket"] == b, f"ca {sid}: bucket {c['bucket']} ≠ {b} — sai file đặc trưng hoặc seed"
            jobs.append((sid, df.loc[p], norms, c, df.iloc[tr]))

    llm = None if args.no_llm else LLMClient()
    if llm is not None:
        assert llm.available, "không có khoá LLM"
        print("model", llm.model, flush=True)

    name = "clinical_reports_template.json" if args.no_llm else f"clinical_reports_{args.name}.json"
    lock = __import__("threading").Lock()

    def save(part):
        with lock:
            old = json.loads((run / name).read_text()) if (run / name).exists() else {}
            (run / name).write_text(json.dumps(dict(sorted({**old, **part}.items())), ensure_ascii=False, indent=1))

    def one(job):
        sid, row, norms, c, train = job
        reps = [SpecialistReport(**r) for r in c["specialist_reports"]]
        # train: chỉ dùng khi MASADHD_FULL_COVERAGE=1 (chiều ADHD của mục bổ sung, tính trên fold train)
        if llm is not None:
            llm.begin_meta()
        rep = run_reporter(BoardReport(**c["board_final"]), reps, row, norms, llm, train=train)
        if llm is not None:   # finish_reason/usage từng lời gọi: tệp riêng, không đụng clinical_reports_<name>.json
            with lock:
                mp = run / f"clinical_reports_{args.name}_llm_meta.json"
                old = json.loads(mp.read_text()) if mp.exists() else {}
                old[sid] = llm.take_meta()
                mp.write_text(json.dumps(dict(sorted(old.items())), ensure_ascii=False, indent=1))
        # kiểm chéo xếp hạng với Specialist
        for r in reps:
            for e in r.top_evidence:
                m = re.search(r"(\d+)/(\d+)", e.ctrl_rank or "")
                ev = next((x for x in rep.evidence if x.feature == e.feature), None)
                if m and ev:
                    assert m.group(2) in ev.comparison, (sid, e.feature, e.ctrl_rank, ev.comparison)
        print(f"  {sid}: {rep.source} · sửa {rep.repair_rounds} · lỗi {len(rep.check_errors)}", flush=True)
        save({sid: rep.model_dump()})       # ghi ngay sau mỗi ca: job bị dừng giữa chừng không mất ca đã xong
        return sid, rep.model_dump()

    with ThreadPoolExecutor(args.workers) as ex:
        out = dict(sorted(ex.map(one, jobs)))
    if args.subjects and (run / name).exists():   # chạy lại vài ca: gộp vào file có sẵn, không ghi đè cả 50 ca
        out = {**json.loads((run / name).read_text()), **out}
    (run / name).write_text(json.dumps(out, ensure_ascii=False, indent=1))

    b_bad = b_n = c_bad = c_n = cited = obs = 0
    for sid, r in out.items():
        bf = cases[sid]["board_final"]
        x, n = jargon_share([bf["integrated_rationale"], *bf["converging_evidence"], *bf["conflicting_evidence"],
                             bf["uncertainty_note"], bf["recommendation"]])
        b_bad, b_n = b_bad + x, b_n + n
        texts = [r["summary"], *[o["text"] for o in r["observations"]], *r["against"], r["uncertainty"],
                 *[" ".join([i["focus_area"], i["reason"], i["suggested_action"]]) for i in r["interventions"]],
                 r["recommendation"]]
        x, n = jargon_share(texts)
        c_bad, c_n = c_bad + x, c_n + n
        obs += len(r["observations"])
        cited += sum(bool(re.search(r"\[E\d+\]", o["text"])) for o in r["observations"])
    stats = {
        "tag": args.tag, "n": len(out),
        "board_sentences_with_jargon": [b_bad, b_n], "clinical_sentences_with_jargon": [c_bad, c_n],
        "observations_cited": [cited, obs],
        "pass_checks": sum(not r["check_errors"] for r in out.values()),
        "source_llm": sum(r["source"] == "llm" for r in out.values()),
        "repaired": sum(r["repair_rounds"] > 0 for r in out.values()),
        "llm_first_try_ok": sum(r["source"] == "llm" and r["repair_rounds"] == 0 for r in out.values()),
    }
    print(json.dumps(stats, ensure_ascii=False))
    if not args.no_llm:
        (run / f"clinical_reports_{args.name}_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
