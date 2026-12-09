# Kaggle — pipeline 2 (HBN): train Choi theo tập trẻ train

(Bản Kaggle của pipeline 1 nằm ở ../pipelines/pipeline1_rojas_auc092/kaggle.)

dataset/ -> vg45hien/macadhd-choi-pupil (riêng tư): core/pupil_seq.py, scripts/exp_pupil_seq.py, external_hbn/choi_jobs_hbn.py,
            data/external/hbn/{choi_trials_hbn.npz, labels_hbn.csv (subject, label)}, outputs/choi_jobs_hbn/jobs.json
kernel/  -> vg45hien/macadhd-choi-train, run_choi_hbn.py (2×T4, mỗi GPU một worker, tự dừng sau 10,8 h)

    cd kaggle/dataset && kaggle datasets version -p . -m "..." -r zip
    (chờ `kaggle datasets files vg45hien/macadhd-choi-pupil` thấy file mới) rồi
    cd ../kernel && kaggle kernels push -p . --accelerator NvidiaTeslaT4
Kết quả: chép outputs/choi_jobs_hbn/scores/*.csv + full_model.pt về macadhd/outputs/choi_jobs_hbn/.
