"""R6-P6 B3 (dev1): BẢN ĐƯỜNG GHIM của harness Gate 1 (evalharness_g2fix). Logic y hệt evalharness/gate1_harness.py; chỉ đổi cách nạp mô-đun (pin_runtime) và bỏ pack_tree.

R6-P6 (dev2): harness Gate 1 (FActScore-style, đóng băng cham_1b/doc_1b/nguon_1b) — KHÔNG sửa bản đóng băng; chỉ import read-only.
(1) facts: bảng từng fact (như claims.csv) + `branch` (word|rank) cho fact direction + nguồn câu (llm|code|template|mixed) từ run record nếu có.
(2) bytecheck: chạy trên 25b56f1a, so từng ô với fas1b/out/claims.csv (mã thoát 0 trùng, 1 lệch, 2 thiếu tệp).
(3) controls: control dương (tiêm lỗi có đáp án), diễn đạt lại vô hại, ổn định hai lần chạy, độ nhạy làm tròn — R/E theo khai trước §9 Gate 1.
Chạy: macadhd/.venv/bin/python -B gate1_harness.py {facts|bytecheck|controls} [--reports P] [--record DIR] [--out DIR]"""
import argparse, csv, hashlib, json, os, re, sys, random, math, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent; FAS = HERE.parents[1]  # HERE = evalharness_g2fix; FAS = fas1b
sys.path.insert(0, str(FAS.parents[2]))   # gốc dự án: pin_runtime nạp dưới tên pipelines.* (được phép trong closure)
from pipelines.xai.fas1b.r6.evalharness_g2fix import pin_a7 as PR
DEFAULT_REPORTS = str(FAS.parents[2] / "macadhd/outputs/exp_mas_trace/nemotron35_choi_shape/clinical_reports_nemotron_cov_v4.json")
SECTION_MAP = {"converging_evidence": "observations", "conflicting_evidence": "against", "other_observations": "other_observations"}
FROZEN = {"cham_1b.py": "f9e9cd7d", "doc_1b.py": "0326be89", "nguon_1b.py": "a902804c"}

def load_modules(reports: str):
    """Đường ghim (B3, R6-P6 dev1): nạp doc_1b/nguon_1b qua pin_runtime.load_modules (đóng băng closure + sha + allowlist).
    Thay thế pack_tree/PACK_SOURCE của đường cũ; không import gói evalharness (cấm)."""
    os.environ["FAS1B_REPORTS"] = reports
    os.environ.setdefault("MASADHD_FULL_EVIDENCE", "1"); os.environ.setdefault("MASADHD_ADHD_DIRECTION", "1")
    D, N = PR.load_modules(reports)   # A7: closure trên cây macadhd (không pipeline1b)
    return D, N

def branch_patch(D, log):
    orig = D._direction
    def wrapped(text, st, en, src, s0, s1, *a, **k):
        res = orig(text, st, en, src, s0, s1, *a, **k)
        if res is not None:
            if src == "pair2": rank = list(D.RANK.finditer(text, s0, st)); rank = rank[-1] if rank else None
            else: rank = list(D.RANK.finditer(text, en, min(en + 40, s1))); rank = rank[0] if rank else None
            log.append("rank" if rank is not None else "word")
        return res
    D._direction = wrapped
    return orig

def item_sources(record_dir, sid):
    """(section_field, idx) -> llm|code|template|mixed theo per_sentence_source của run record v6 (index = chỉ số mục trong phần)."""
    if not record_dir: return {}
    rd = Path(record_dir)
    if (rd / "run_record.jsonl").exists():      # định dạng RunRecorder của Reporter v6 (dev1): mỗi dòng {"type":"case_record", case_id, stages, final}
        rec = None
        for l in (rd / "run_record.jsonl").read_text(encoding="utf8").splitlines():
            e = json.loads(l)
            if e.get("type") == "case_record" and e.get("case_id") == sid: rec = e
    else:                                        # định dạng runrec.py (run.jsonl có run_header/case_begin/stage/case_end)
        sys.path.insert(0, str(HERE.parent / "obs")); import runrec as RR
        rec = RR.read_record(record_dir)["cases"].get(sid)
    if not rec or not rec.get("final"): return {}
    out, _skipped = aggregate_sources(rec["final"]["per_sentence_source"])
    return out

def aggregate_sources(entries):
    """Gộp per_sentence_source theo (section_field, index). R6-P5: index null/không phải số không gán được cho mục claim
    nên bị BỎ và được đếm (không còn TypeError). Quy tắc gộp giữ nguyên. Trả (dict, số_mục_bỏ)."""
    acc = collections.defaultdict(set); skipped = 0
    for s in entries:
        try:
            idx = int(s["index"])
        except (TypeError, ValueError):
            skipped += 1; continue
        acc[(SECTION_MAP.get(s["section"], s["section"]), idx)].add(s["source"])
    out = {}
    for k, v in acc.items():
        out[k] = "llm" if "llm" in v and v <= {"llm", "code"} else ("template" if "llm" not in v and "template" in v else "mixed")
    return out, skipped

def facts(reports, record_dir=None, only=None):
    D, N = load_modules(reports); log = []; branch_patch(D, log)
    src = N.build(); rows = []
    for sid in sorted(src["cases"], key=int):
        if only and sid not in only: continue
        c = src["cases"][sid]; log.clear()
        claims = D.claims_of_report(c["report"], c["C"], c["seq"])
        dirs = [x for x in claims if x["kind"] == "direction"]
        assert len(dirs) == len(log), f"{sid}: {len(dirs)} direction vs {len(log)} nhánh ghi được"
        bi = iter(log); isrc = item_sources(record_dir, sid)
        for cl in claims:
            rows.append({"subject": sid, **{k: cl.get(k) for k in ("section", "idx", "kind", "eid", "feature", "printed", "expected", "label", "why", "source_conflict")}, "text": cl.get("text", ""),
                         "branch": next(bi) if cl["kind"] == "direction" else "", "item_source": isrc.get((cl["section"], int(cl["idx"])), "") if record_dir else "",
                         "final_source": c["report"].get("final_source", "")})
    return rows, src

def cmd_facts(a):
    rows, src = facts(a.reports, a.record); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "gate1_facts.tsv", "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    dirs = [r for r in rows if r["kind"] == "direction"]
    S = {"n_facts": len(rows), "by_kind": dict(collections.Counter(r["kind"] for r in rows)), "direction_by_branch": {b: dict(collections.Counter(r["label"] for r in dirs if r["branch"] == b)) for b in ("word", "rank")},
         "E2_direction_word_only": dict(collections.Counter(r["label"] for r in dirs if r["branch"] == "word")), "E2_direction_rank_reported_separately": dict(collections.Counter(r["label"] for r in dirs if r["branch"] == "rank")),
         "reports_sha1": hashlib.sha1(Path(a.reports).read_bytes()).hexdigest()[:8], "code_sha1": FROZEN}
    (out / "gate1_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1)); print(json.dumps(S, ensure_ascii=False))

def cmd_bytecheck(a):
    ref = FAS / "out" / "claims.csv"
    if not ref.exists() or not Path(DEFAULT_REPORTS).exists(): print("thiếu tệp"); sys.exit(2)
    if hashlib.sha1(Path(DEFAULT_REPORTS).read_bytes()).hexdigest()[:8] != "25b56f1a": print("báo cáo 25b56f1a sai sha"); sys.exit(2)
    rows, _ = facts(DEFAULT_REPORTS)
    old = list(csv.DictReader(open(ref, encoding="utf8")))
    cols = list(old[0].keys()); bad = 0
    if len(old) != len(rows): print(f"số dòng khác: {len(old)} vs {len(rows)}"); sys.exit(1)
    for o, n in zip(old, rows):
        for c in cols:
            if str(n[c] if n[c] is not None else "") != o[c]: bad += 1; print("lệch", o["subject"], o["section"], o["idx"], o["kind"], c, repr(o[c])[:40], repr(n[c])[:40]); break
    print("bytecheck claims.csv:", "TRÙNG" if bad == 0 else f"LỆCH {bad}", f"({len(rows)} dòng, {len(cols)} cột)"); sys.exit(0 if bad == 0 else 1)

# ---------------- controls ----------------
def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return [round((c - h) / d, 4), round((c + h) / d, 4)]

def cmd_controls(a):
    D, N = load_modules(a.reports); src = N.build(); rng = random.Random(40); out = {}
    def score_item(c, section, i, text):
        rep = {k: list(v) if isinstance(v, list) else v for k, v in c["report"].items()}
        rep[section] = list(rep[section]); it = rep[section][i]; rep[section][i] = {**it, "text": text} if isinstance(it, dict) else text
        return D._claims_of_text(text, c["C"], c["seq"], section, i)
    base = {}
    for sid in sorted(src["cases"], key=int):
        c = src["cases"][sid]
        for section in D.SECTION_FIELDS:
            for i, it in enumerate(c["report"].get(section) or []):
                t = it.get("text", "") if isinstance(it, dict) else it
                if isinstance(t, str): base[(sid, section, i)] = (t, D._claims_of_text(t, c["C"], c["seq"], section, i))
    # (E) ổn định: chạy hai lần cho kết quả giống hệt
    again = {k: D._claims_of_text(v[0], src["cases"][k[0]]["C"], src["cases"][k[0]]["seq"], k[1], k[2]) for k, v in base.items()}
    sig = lambda cl: [(x["kind"], x["eid"], x["label"], x.get("why")) for x in cl]
    out["E_stability_two_runs"] = {"items": len(base), "identical": sum(sig(base[k][1]) == sig(again[k]) for k in base)}
    # (R) control dương 1: đảo hướng rank "higher than"↔"lower than" trong mục có fact rank/direction S
    flipped = {"higher than": "lower than", "lower than": "higher than"}
    pos = collections.Counter(); neg_total = collections.Counter()
    for k, (t, cl) in base.items():
        c = src["cases"][k[0]]
        for m in D.RANK.finditer(t):
            word = m.group(0).split(" of ")[0]
            kw = m.group(1).lower() + " than"
            if kw not in flipped: continue
            nt = t[:m.start(1)] + (flipped[kw].split()[0].capitalize() if m.group(1)[0].isupper() else flipped[kw].split()[0]) + t[m.end(1):]
            ncl = D._claims_of_text(nt, c["C"], c["seq"], k[1], k[2])
            was_S = [x for x in cl if x["kind"] in ("rank", "direction") and x["label"] == "S"]
            if not was_S: continue
            neg_total["flip_rank_items"] += 1
            if any(x["label"] == "NS" for x in ncl if x["kind"] in ("rank", "direction")): pos["flip_rank_detected_NS"] += 1
            break
    out["R_positive_control_flip_rank"] = {"items_with_S_rank_or_direction": neg_total["flip_rank_items"], "detected_as_NS": pos["flip_rank_detected_NS"], "wilson95": wilson(pos["flip_rank_detected_NS"], neg_total["flip_rank_items"])}
    # (R) control dương 2: đổi số của cặp "(X against Y)" thành số lệch rõ (x1.7+3)
    pair_tot = pair_det = 0
    for k, (t, cl) in base.items():
        c = src["cases"][k[0]]
        if not any(x["kind"] == "pair" and x["label"] == "S" for x in cl): continue
        m = D.PAIR.search(t)
        if not m: continue
        nums = re.findall(D.NUM, m.group(0))
        if not nums: continue
        try: v = float(nums[0].replace(",", ".")); nv = f"{v * 1.7 + 3:.0f}"
        except Exception: continue
        nt = t[:m.start()] + m.group(0).replace(nums[0], nv, 1) + t[m.end():]
        ncl = D._claims_of_text(nt, c["C"], c["seq"], k[1], k[2]); pair_tot += 1
        if any(x["kind"] == "pair" and x["label"] == "NS" for x in ncl): pair_det += 1
    out["R_positive_control_alter_pair_number"] = {"items": pair_tot, "detected_as_NS": pair_det, "wilson95": wilson(pair_det, pair_tot)}
    # (E) diễn đạt lại vô hại: thêm tiền tố 'Overall, ' và hạ chữ cái đầu → phán quyết giữ nguyên
    keep = tot = 0
    for k, (t, cl) in base.items():
        if not cl or not t: continue
        c = src["cases"][k[0]]; nt = "Overall, " + t[0].lower() + t[1:]
        ncl = D._claims_of_text(nt, c["C"], c["seq"], k[1], k[2]); tot += 1
        keep += sig(cl) == sig(ncl)
    out["E_harmless_paraphrase_prefix_lowercase"] = {"items_with_facts": tot, "verdicts_unchanged": keep, "wilson95_unchanged": wilson(keep, tot), "note": "đối chiếu nhãn S/NS/UK theo (kind, eid, label, why); tiền tố làm đổi vị trí ký tự nên có thể đổi cụm so sánh"}
    # (R) độ nhạy làm tròn: đổi số thập phân cuối ±1 đơn vị ở số cuối cùng của cặp
    s_tot = s_chg = 0
    for k, (t, cl) in base.items():
        c = src["cases"][k[0]]
        m = D.PAIR.search(t)
        if not m or not any(x["kind"] == "pair" and x["label"] == "S" for x in cl): continue
        nums = re.findall(D.NUM, m.group(0))
        if not nums: continue
        n0 = nums[0]; dec = len(n0.split(".")[1]) if "." in n0 else 0
        try: nv = f"{float(n0.replace(',', '.')) + 10 ** (-dec):.{dec}f}"
        except Exception: continue
        nt = t[:m.start()] + m.group(0).replace(n0, nv, 1) + t[m.end():]
        ncl = D._claims_of_text(nt, c["C"], c["seq"], k[1], k[2]); s_tot += 1
        s_chg += sig([x for x in cl if x["kind"] == "pair"]) != sig([x for x in ncl if x["kind"] == "pair"])
    out["R_rounding_sensitivity_plus_1_last_digit"] = {"items": s_tot, "pair_verdict_changed": s_chg, "wilson95": wilson(s_chg, s_tot)}
    out["meta"] = {"reports_sha1": hashlib.sha1(Path(a.reports).read_bytes()).hexdigest()[:8], "code_sha1": FROZEN, "seed": 40, "note": "mô tả; không ngưỡng; kiểm trên 25b56f1a (dev+held-out gộp: control kỹ thuật cho evaluator, không phải kết quả Reporter)"}
    Path(a.out).mkdir(parents=True, exist_ok=True); Path(a.out, "gate1_controls.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["facts", "bytecheck", "controls"]); ap.add_argument("--reports", default=DEFAULT_REPORTS); ap.add_argument("--record"); ap.add_argument("--out", default=str(HERE / "out_gate1")); ap.add_argument("--pack-source-unused", default="c67e7e1f", choices=["c67e7e1f", "current"])
    a = ap.parse_args(); {"facts": cmd_facts, "bytecheck": cmd_bytecheck, "controls": cmd_controls}[a.cmd](a)
if __name__ == "__main__": main()
