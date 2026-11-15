# Huấn luyện Choi (core/pupil_seq.py) trên Kaggle GPU

`dataset/` = bộ dữ liệu Kaggle (riêng tư) cần upload, ~183 MB:
  core/pupil_seq.py, scripts/exp_pupil_seq.py   chép nguyên từ macadhd
  data/choi_trials.npz                          trial đồng tử đã cắt (build_trials)
  data/labels.csv                               subject, label — cùng thứ tự features_v2_nowisc.csv (để chia fold giống hệt)
  outputs/exp_paper_pupil/choi_scores_e20.csv   các (seed, bucket) đã xong ở máy, script tự bỏ qua

Upload: `kaggle datasets create -p dataset` (sửa `id` trong dataset/dataset-metadata.json), hoặc kéo thả trên web.

Notebook (Accelerator: GPU T4/P100), một cell:

    !cp -r /kaggle/input/<ten-dataset>/* /kaggle/working/ && cd /kaggle/working && \
     python scripts/exp_pupil_seq.py --features data/labels.csv --trials data/choi_trials.npz --seeds 44-44 --epochs 20 && \
     python scripts/exp_pupil_seq.py --features data/labels.csv --trials data/choi_trials.npz --seeds 60-62 --epochs 20

Kết quả: /kaggle/working/outputs/exp_paper_pupil/choi_scores_e20.csv → chép về
macadhd/outputs/exp_paper_pupil/ rồi chạy ở máy (chỉ CPU, nhẹ):

    .venv/bin/python scripts/exp_paper_pupil.py --seeds 40-44
    .venv/bin/python scripts/exp_paper_pupil.py --seeds 60-62
