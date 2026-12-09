# Pipeline 1 — Rojas-Líbano (bản chốt 03/11/2026, KHÔNG sửa)

Dữ liệu: Pupil_dataset.mat (Sternberg, EyeLink 1000 Hz, 50 trẻ). Pupil = RF + Choi (train trên Kaggle), Gaze = Lévy + tuổi, Behavioral = top-10.
Bản tốt nhất = KHÔNG WISC (features_v2_nowisc.csv); bản có WISC (features_v2.csv) thấp hơn: 0,840 / AUC 0,908 ở seed 40–44.
Benchmark (luật, không LLM):
- seed 40–44: acc 0,848 / F1 0,860 / AUC 0,915  — đã chạy lại từ thư mục này, khớp (outputs/verify_seed40-44)
- seed 60–62: acc 0,840 / F1 0,858 / AUC 0,920  — đã chạy lại TỪ CHÍNH THƯ MỤC NÀY, khớp (outputs/verify_seed60-62)

Có sẵn: agents/ core/ scripts/ kaggle/ data/ README.md, outputs/choi_jobs (246 điểm Choi + full_model.pt),
outputs/choi_explain(+_v6) (giải thích theo pha), outputs/exp_mas_trace/nemotron35_choi_shape (báo cáo bác sĩ v4).
Không có .env (API key) và .venv — dùng venv của macadhd.

Chạy lại:
    cd pipelines/pipeline1_rojas_auc092
    ../../macadhd/.venv/bin/python scripts/evaluate_system.py --features data/processed/features_v2_nowisc.csv \
        --no-llm --buckets 5 --seeds 3 --seed-start 60 --out outputs/verify_seed60-62
