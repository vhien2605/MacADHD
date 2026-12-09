#!/usr/bin/env bash
# Giải thích 1b (Nemotron 120B, seed 40) + 3 Gate trên CẢ 50 trẻ Rojas, cùng pipeline với slide 14–20.
# Mỗi trẻ chỉ có MỘT báo cáo: trẻ đã có báo cáo (#3, #30 từ run 06/12; #23 từ run 10/12; 6 ứng viên từ
# oneb_candidates_20261210) dùng đúng bản đó; Reporter v7 chỉ chạy cho các trẻ còn lại.
# Chạy từ gốc dự án:  bash macadhd/scripts/run_all50_gates_20261210.sh
set -euo pipefail
P=$(cd "$(dirname "$0")/../.." && pwd)
M=$P/macadhd
PY=$M/.venv/bin/python
RUN=$M/outputs/oneb_full_v7_all50_20261210
CAND=$M/outputs/oneb_candidates_20261210
GATES=reports/ONEB_full_v7_all50_20261210/gates
ALL=$(seq -f "%02g" 1 50 | paste -sd,)
HAVE="03,30,23,11,13,16,17,20,24"          # trẻ đã có báo cáo
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "0. chờ run ứng viên xong (trace + Reporter)"
until [ -f "$CAND/nemotron35/cases.json" ]; do sleep 30; done
until [ -f "$CAND/v7_nemotron35/p4_status.json" ]; do sleep 30; done

log "1. trace Nemotron 50 trẻ (cache gộp)"
if [ ! -f "$RUN/nemotron35/cases.json" ]; then
  mkdir -p "$RUN/cache_nemotron"
  cp -n "$M"/outputs/oneb_full_v7_20261210/cache_nemotron/*.json "$CAND"/cache_nemotron/*.json "$RUN/cache_nemotron/"
  ( cd "$P/pipelines/pipeline1b_choi_only" && \
    MASADHD_ADHD_DIRECTION=1 MASADHD_FULL_EVIDENCE=1 MASADHD_CLINICAL_REPORT=0 \
    LLM_ENV_FILE=$M/.env.bak LLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b \
    LLM_BASE_URL=https://integrate.api.nvidia.com/v1 \
    LLM_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}' \
    LLM_CACHE_DIR=$RUN/cache_nemotron LLM_MAX_TOKENS=4500 LLM_TIMEOUT=180 LLM_CALL_BUDGET=1500 \
    $PY scripts/exp_mas_trace.py --subjects $(seq 1 50) --seed 40 --workers 3 --max-fallback 0 \
      --tag nemotron35 --out "$RUN" ) > "$RUN/trace.log" 2>&1
fi
tail -n 3 "$RUN/nemotron35/summary.json" >/dev/null

log "2. kiểm Board của các trẻ đã có trùng run cũ"
$PY -W ignore - <<EOF
import json
n = json.load(open("$RUN/nemotron35/cases.json"))
assert sorted(n) == [f"{i:02d}" for i in range(1, 51)], sorted(n)
assert all(c["board_final_source"] == "llm" for c in n.values())
src = {**{k: "$M/outputs/oneb_full_v7_20261206/nemotron35/cases.json" for k in ("03", "30")},
       "23": "$M/outputs/oneb_full_v7_20261210/nemotron35/cases.json",
       **{k: "$CAND/nemotron35/cases.json" for k in ("11", "13", "16", "17", "20", "24")}}
for k, f in src.items():
    o = json.load(open(f))[k]
    bad = [x for x in o if x not in ("seconds", "trace") and o[x] != n[k].get(x)]
    assert not bad, (k, bad)
print("Board trùng run cũ:", sorted(src))
EOF

log "3. gói bằng chứng 50 trẻ"
( cd "$P/pipelines/pipeline1b_choi_only" && ONEB_SUBJECTS=$ALL MASADHD_FULL_COVERAGE=1 MASADHD_ADHD_DIRECTION=1 \
  MASADHD_FULL_EVIDENCE=1 $PY -W ignore $M/scripts/build_oneb_full_packs.py --trace "$RUN/nemotron35" \
  --out "$RUN/packs_nemotron35.json" ) 2>&1 | grep -v -i warn | tail -1

log "4. Reporter v7 cho các trẻ chưa có báo cáo"
REST=$($PY -c "h=set('$HAVE'.split(','));print(','.join(f'{i:02d}' for i in range(1,51) if f'{i:02d}' not in h))")
$PY -W ignore - <<EOF
import json
p = json.load(open("$RUN/packs_nemotron35.json")); r = "$REST".split(",")
json.dump({k: p[k] for k in r}, open("$RUN/packs_nemotron35_rest.json", "w"), ensure_ascii=False, indent=1)
EOF
if [ ! -f "$RUN/v7_nemotron35_rest/p4_status.json" ]; then
  ( cd "$P" && ONEB_SUBJECTS=$REST $PY -W ignore -m macadhd.scripts.run_oneb_full_v7_derived \
      --packs "$RUN/packs_nemotron35_rest.json" --out "$RUN/v7_nemotron35_rest" ) 2>&1 | grep -v -i warn | tail -2
fi

log "5. ghép báo cáo 50 trẻ + kiểm"
$PY -W ignore - <<EOF
import json
from pathlib import Path
R = Path("$RUN")
src = {"03": "$M/outputs/oneb_full_v7_20261206/nemotron35/clinical_reports_oneb.json",
       "30": "$M/outputs/oneb_full_v7_20261206/nemotron35/clinical_reports_oneb.json",
       "23": "$M/outputs/oneb_full_v7_20261210/v7_nemotron35_23/clinical_reports_S3_r1.json",
       **{k: "$CAND/v7_nemotron35/clinical_reports_S3_r1.json" for k in ("11", "13", "16", "17", "20", "24")}}
rest = json.loads((R / "v7_nemotron35_rest/clinical_reports_S3_r1.json").read_text())
st = json.loads((R / "v7_nemotron35_rest/p4_status.json").read_text())
packs = json.loads((R / "packs_nemotron35.json").read_text()); cases = json.loads((R / "nemotron35/cases.json").read_text())
rep = {k: json.load(open(f))[k] for k, f in src.items()} | rest
assert sorted(rep) == sorted(packs) == sorted(cases) and len(rep) == 50
bad = []
for k, r in rep.items():
    ok = (r["source"] == "llm" and not r["check_errors"] and r["evidence"] == packs[k]["pack"]
          and r["risk_level"] == packs[k]["board"]["final_risk_level"] and cases[k]["board_final"] == packs[k]["board"])
    if not ok: bad.append(k)
print("Reporter phần còn lại:", st["status_counts"], st["source_counts"])
print("ca không đạt kiểm (llm, không lỗi, evidence = pack, risk = Board):", bad)
(R / "nemotron35/clinical_reports_oneb.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
(R / "nemotron35/clinical_reports_oneb_provenance.json").write_text(json.dumps(
    {"kind": "derived-v7-method-on-new-choi-only-trace", "sources": src | {"rest": str(R / "v7_nemotron35_rest")},
     "failed_checks": bad}, ensure_ascii=False, indent=2))
EOF

log "6. ba Gate trên 50 trẻ"
cd "$P"
for g in gate1 gate2 gate3; do
  ONEB_RUN=macadhd/outputs/oneb_full_v7_all50_20261210 ONEB_GATES_OUT=$GATES ONEB_SUBJECTS=$ALL \
    $PY -B -W ignore macadhd/scripts/gates_oneb_full_v7.py $g > "$RUN/$g.log" 2>&1 || { log "LỖI $g"; tail -20 "$RUN/$g.log"; exit 1; }
done

log "7. tóm tắt"
$PY -W ignore - <<EOF
import json, pandas as pd
G = "$P/$GATES"
t = pd.read_csv(f"{G}/gate1/gate1_facts.tsv", sep="\t", dtype={"subject": str})
t = t[t.kind.isin(["pair", "direction", "rank", "phase"])]
S, NS, UK = [(t.label == x).sum() for x in ("S", "NS", "UK")]
print(f"Gate 1: S {S}, NS {NS}, UK {UK} -> {S/(S+NS+UK):.3f}"); print(pd.crosstab(t.kind, t.label))
e = json.load(open(f"{G}/gate2/eraser.json"))["pooled"]
print(f"Gate 2: Comp {e['comp_cited']['mean']:.3f} [{e['comp_cited']['lo']:.3f}; {e['comp_cited']['hi']:.3f}] vs ngẫu nhiên {e['comp_random']['mean']:.3f}, p {e['wilcoxon_comp']['p']:.2g}; "
      f"Suff {e['suff_cited']['mean']:.3f} vs ngẫu nhiên {e['suff_random']['mean']:.3f}, p {e['wilcoxon_suff']['p']:.2g}; n {e['comp_cited']['n']}")
s = json.load(open(f"{G}/gate3_ec/ec_summary.json"))
for x in s["variants"]["main"]["strata"]:
    if x["group"] == "M" and x["source"] == "all":
        print(f"Gate 3 {x['channel']}: n mục {x['n_items']}, A {x['A']['mean']:.3f}, X {x['X']['mean']:.3f} {x['X']['ci95']}")
EOF
log "XONG"
