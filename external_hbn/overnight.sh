#!/usr/bin/env bash
# Chuỗi chạy qua đêm (pipeline 2, HBN nhóm A). Ưu tiên thấp + ít luồng để máy không bị đơ.
set -u
cd /home/hvu6582/khoa_luan_tot_nghiep/macadhd
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="nice -n 19 .venv/bin/python"
LOG=outputs/external_hbn/overnight.log
echo "[$(date +%H:%M)] 1. đặc trưng baseline" >> $LOG
[ -f data/external/hbn/baselines/papanikolaou.csv ] || $PY external_hbn/baselines_hbn.py features --jobs 4 >> $LOG 2>&1

echo "[$(date +%H:%M)] 2. chờ Kaggle" >> $LOG
while true; do s=$(kaggle kernels status vg45hien/macadhd-choi-train 2>&1 | tail -1)
  case "$s" in *RUNNING*|*QUEUED*) sleep 300;; *) break;; esac; done
echo "[$(date +%H:%M)] Kaggle: $s" >> $LOG
rm -rf outputs/choi_jobs_hbn/kaggle_out; mkdir -p outputs/choi_jobs_hbn/kaggle_out outputs/choi_jobs_hbn/scores
kaggle kernels output vg45hien/macadhd-choi-train -p outputs/choi_jobs_hbn/kaggle_out >> $LOG 2>&1
find outputs/choi_jobs_hbn/kaggle_out -path "*choi_jobs_hbn/scores/*.csv" -exec cp {} outputs/choi_jobs_hbn/scores/ \;
find outputs/choi_jobs_hbn/kaggle_out -name full_model.pt -exec cp {} outputs/choi_jobs_hbn/ \;
find outputs/choi_jobs_hbn/kaggle_out -name "*.log" -exec tail -3 {} \; >> $LOG 2>&1
missing=$(.venv/bin/python -c "
import json,os; j=json.load(open('outputs/choi_jobs_hbn/jobs.json'))
print(sum(1 for k,v in j.items() if any(t.startswith(('k10','full')) for t in v['tags']) and not os.path.exists(f'outputs/choi_jobs_hbn/scores/{k}.csv')))")
echo "[$(date +%H:%M)] điểm Choi: $(ls outputs/choi_jobs_hbn/scores | wc -l) file, thiếu k10: $missing" >> $LOG

if [ "$missing" = "0" ]; then
  echo "[$(date +%H:%M)] 3. MAS đầy đủ có Choi, 10x10" >> $LOG
  MASADHD_PUPIL_SEQ=outputs/choi_jobs_hbn $PY scripts/evaluate_system.py --features data/external/hbn/features_hbn_vis_learn_rednmm.csv \
    --no-llm --buckets 10 --seeds 10 --seed-start 0 --out outputs/external_hbn/mas_choi_10x10 > outputs/external_hbn/mas_choi_10x10.log 2>&1
  MAS=outputs/external_hbn/mas_choi_10x10/per_subject_rule.csv
else
  echo "[$(date +%H:%M)] Choi chưa đủ -> so sánh dùng bản MAS chưa Choi" >> $LOG
  MAS=outputs/external_hbn/deng_rednmm/per_subject_rule.csv
fi
echo "[$(date +%H:%M)] 4. so sánh cùng fold" >> $LOG
$PY external_hbn/baselines_hbn.py eval --mas $MAS --jobs 4 >> $LOG 2>&1
echo "[$(date +%H:%M)] XONG" >> $LOG
