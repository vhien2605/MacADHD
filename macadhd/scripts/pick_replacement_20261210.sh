#!/usr/bin/env bash
# Chọn trẻ thay #18/#23 trên slide 17–18 theo quy tắc khai trước (10/12, theo yêu cầu người dùng):
#   ứng viên = trẻ ADHD 1b đoán đúng ở seed 40, gần trung vị risk (0,725): #11 #13 #16 #17 #20 #24
#   (#13 loại: không đủ đoạn gaze liền mạch để tính số đo cả phiên → không dựng được Virtual Product mắt)
#   1) Board LLM đoán đúng; 2) Virtual Product 0 thẻ đỏ; 3) ưu tiên 0 thẻ xám; 4) |risk − 0,725| nhỏ nhất; 5) hoà → mã nhỏ.
#   Không ai 0 đỏ (người dùng 10/12): lấy trẻ đoán đúng, ít đỏ nhất, rồi nhiều xanh nhất, rồi ít xám, rồi gần trung vị risk.
# Lưu ý minh bạch: chọn SAU KHI xem kết quả Virtual Product → ca minh hoạ, không đại diện.
# Chạy từ gốc dự án:  bash macadhd/scripts/pick_replacement_20261210.sh
set -euo pipefail
P=$(cd "$(dirname "$0")/../.." && pwd)
M=$P/macadhd
PY=$M/.venv/bin/python
C=$M/outputs/oneb_candidates_20261210
F=$M/outputs/oneb_full_v7_20261210b
SUBJ=11,13,16,17,20,24
PUP=outputs/case_replay/pupil_traces_candidates_20261210.json
DECK="$P/reports/slide_va_baocao/slide tổng hợp overall.html"
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "0. chờ trace ứng viên xong"
until [ -f "$C/nemotron35/cases.json" ]; do sleep 30; done

log "1. gói bằng chứng ứng viên"
( cd "$P/pipelines/pipeline1b_choi_only" && ONEB_SUBJECTS=$SUBJ MASADHD_FULL_COVERAGE=1 MASADHD_ADHD_DIRECTION=1 \
  MASADHD_FULL_EVIDENCE=1 $PY -W ignore $M/scripts/build_oneb_full_packs.py --trace "$C/nemotron35" \
  --out "$C/packs_nemotron35.json" ) 2>&1 | grep -v -i warn | tail -1

log "2. Reporter v7 cho ứng viên"
if [ ! -f "$C/v7_nemotron35/p4_status.json" ]; then
  ( cd "$P" && ONEB_SUBJECTS=$SUBJ $PY -W ignore -m macadhd.scripts.run_oneb_full_v7_derived \
      --packs "$C/packs_nemotron35.json" --out "$C/v7_nemotron35" ) 2>&1 | grep -v -i warn | tail -2
fi
$PY -W ignore - <<EOF
import json
from pathlib import Path
C = Path("$C")
rep = json.loads((C / "v7_nemotron35/clinical_reports_S3_r1.json").read_text())
packs = json.loads((C / "packs_nemotron35.json").read_text()); cases = json.loads((C / "nemotron35/cases.json").read_text())
for k, r in rep.items():
    assert r["source"] == "llm" and r["evidence"] == packs[k]["pack"], k
    assert r["risk_level"] == packs[k]["board"]["final_risk_level"] and cases[k]["board_final"] == packs[k]["board"], k
(C / "nemotron35/clinical_reports_oneb.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
print("báo cáo ứng viên:", {k: (r["risk_level"], r["check_errors"]) for k, r in sorted(rep.items())})
EOF

log "3. chấm Virtual Product từng ứng viên (bỏ #13)"
cd "$M"
ONEB_AUDIT_ROOT=outputs/oneb_candidates_20261210 ONEB_CHILDREN=11:10,16:15,17:16,20:19,24:23 CASE_PUPIL_OUT=$PUP \
  MASADHD_GAZE_LOC_V2=1 PYTHONPATH=. $PY -W ignore -m scripts.audit_oneb_visual_reports 2>/dev/null > "$C/vp_audit.json"

log "4. chọn theo quy tắc"
PICK=$($PY -W ignore - <<EOF
import json
C = "$C"
a = json.load(open(f"{C}/vp_audit.json"))["children"]
cases = json.load(open(f"{C}/nemotron35/cases.json")); rep = json.load(open(f"{C}/nemotron35/clinical_reports_oneb.json"))
rows = []
for k, v in a.items():
    c = cases[k]; b = c["board_final"]
    correct = (b["final_risk_level"] == "high_risk") == (c["label"] == 1)
    red = v["gaze"]["red"] + v["pupil"]["red"] + v["gaze"]["missing"] + v["pupil"]["missing"]
    gray = v["gaze"]["unlocalizable"] + v["pupil"]["unlocalizable"]
    elig = v["valid"] and correct and not rep[k]["check_errors"]
    ok = elig and red == 0
    rows.append(dict(sid=k, risk=b["weighted_risk"], conf=b["overall_confidence"], correct=correct, red=red, gray=gray,
                     green=v["gaze"]["green"] + v["pupil"]["green"], gaze=v["gaze"], pupil=v["pupil"], ok=ok, elig=elig))
if any(r["ok"] for r in rows):
    rows.sort(key=lambda r: (not r["ok"], r["gray"] > 0, abs(r["risk"] - 0.725), int(r["sid"])))
else:   # dự phòng: đoán đúng + ít đỏ + nhiều xanh
    rows.sort(key=lambda r: (not r["elig"], r["red"], -r["green"], r["gray"], abs(r["risk"] - 0.725), int(r["sid"])))
json.dump(rows, open(f"{C}/pick.json", "w"), ensure_ascii=False, indent=1)
import sys
for r in rows: print({k: r[k] for k in ("sid", "risk", "correct", "red", "gray", "green", "ok")}, file=sys.stderr)
print(rows[0]["sid"] if rows[0]["elig"] else "NONE")
EOF
)
log "chọn: $PICK"
[ "$PICK" != "NONE" ] || { log "KHÔNG ứng viên nào hợp lệ (đoán đúng, báo cáo llm không lỗi) — dừng, chưa sửa slide"; exit 2; }

log "5. ghép run cuối (#3, #$PICK, #30) — không gọi LLM"
mkdir -p "$F/nemotron35"
$PY -W ignore - <<EOF
import json
from pathlib import Path
M = "$M"; k = "$PICK"; F = Path("$F")
o_cases = json.load(open(f"{M}/outputs/oneb_full_v7_20261206/nemotron35/cases.json"))
o_rep = json.load(open(f"{M}/outputs/oneb_full_v7_20261206/nemotron35/clinical_reports_oneb.json"))
c_cases = json.load(open(f"$C/nemotron35/cases.json")); c_rep = json.load(open(f"$C/nemotron35/clinical_reports_oneb.json"))
cases = {"03": o_cases["03"], k: c_cases[k], "30": o_cases["30"]}
rep = {"03": o_rep["03"], k: c_rep[k], "30": o_rep["30"]}
(F / "nemotron35/cases.json").write_text(json.dumps(cases, ensure_ascii=False))
(F / "nemotron35/clinical_reports_oneb.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
(F / "nemotron35/clinical_reports_oneb_provenance.json").write_text(json.dumps({
  "kind": "derived-v7-method-on-new-choi-only-trace",
  "sources": {"03": "oneb_full_v7_20261206", "30": "oneb_full_v7_20261206", k: "oneb_candidates_20261210"},
  "selection": "macadhd/scripts/pick_replacement_20261210.sh (chọn sau khi xem Virtual Product; ca minh hoạ)"},
  ensure_ascii=False, indent=2))
print("ghép xong", sorted(cases))
EOF

log "6. dựng slide 17–18 (giữ slide 14 và các slide khác)"
IDX=$((10#$PICK - 1))
cp -p "$DECK" "$P/reports/slide_va_baocao/_bak/slide_tong_hop_overall.truoc_doi_23_sang_${PICK}_2026-12-10.html"
ONEB_ROOT=outputs/oneb_full_v7_20261210b ONEB_VIS_MODEL=nemotron35 MASADHD_GAZE_LOC_V2=1 ONEB_KEEP_BOARD=1 \
  ONEB_CHILDREN=3:2,$((10#$PICK)):$IDX,30:46 CASE_PUPIL_OUT=$PUP PYTHONPATH=. \
  $PY -W ignore -m scripts.build_oneb_unified_overall 2>&1 | grep -v Warn | tail -1
$PY - <<EOF
import re
p = "$DECK"; s = open(p, encoding="utf-8").read()
parts = re.split(r'(?=<section class="slide)', s)
for i in range(1, len(parts)):
    parts[i] = re.sub(r'<span class="page">\d+ / 22</span>', f'<span class="page">{i} / 22</span>', parts[i])
s = "".join(parts).replace("(#3, #23, #30)", "(#3, #$((10#$PICK)), #30)")   # slide 21 (Gate) sẽ viết lại riêng theo kết quả 50 trẻ
open(p, "w", encoding="utf-8").write(s)
b = open("$P/reports/slide_va_baocao/_bak/slide_tong_hop_overall.truoc_doi_23_sang_${PICK}_2026-12-10.html", encoding="utf-8").read()
sa = re.split(r'(?=<section class="slide)', b)[1:]; sb = re.split(r'(?=<section class="slide)', s)[1:]
print("slide khác bản trước:", [i + 1 for i, (x, y) in enumerate(zip(sa, sb)) if x != y])
EOF
log "XONG"
