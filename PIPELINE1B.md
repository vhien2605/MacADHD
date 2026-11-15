# Pipeline 1b — Pupillometry chỉ dùng mạng chuỗi Choi (11/11/2026)

Chép từ pipeline1_rojas_auc092 (không sửa bản gốc). Khác duy nhất: `agents/specialist.py` cờ `PUPIL_CHOI_ONLY = True`
→ điểm nguy cơ và nhóm tham chiếu (phân vị) của Pupillometry = điểm Choi, không còn trung bình với RF.
RF vẫn được fit để giữ bằng chứng mô tả trong báo cáo kênh (chưa đổi phần giải thích / báo cáo bác sĩ;
board.py / critic.py vẫn có câu "mean of feature model and pupil-sequence network" — cần sửa trước khi chạy LLM).

Benchmark (luật, không LLM), cùng fold với pipeline 1:
- seed 40–44: acc 0,836 / F1 0,848 / AUC 0,920   (pipeline 1: 0,848 / 0,860 / 0,915)
- seed 60–62: acc 0,860 / F1 0,873 / AUC 0,920   (pipeline 1: 0,840 / 0,858 / 0,920)
- 8 seed: AUC 0,920 ± 0,007, acc 0,845 (pipeline 1: 0,917 ± 0,011, acc 0,845); 22/400 nhãn khác.

Chạy lại: ../../macadhd/.venv/bin/python scripts/evaluate_system.py --features data/processed/features_v2_nowisc.csv \
    --no-llm --buckets 5 --seeds 5 --seed-start 40 --out outputs/verify_seed40-44

12/11/2026 — MỘT ngưỡng duy nhất: Board chốt nhãn bằng ngưỡng Youden của tập train (agents/board.py: fit_threshold,
set_decision_threshold; trường decision_threshold trong report) thay vì 0,5 cố định. evaluate_system, exp_mas_trace,
run_assessment đặt ngưỡng sau khi fit agent; accuracy/F1 lấy từ nhãn Board chốt (= nhãn báo cáo bác sĩ).
Nghiệm thu: chạy lại seed 40–44 và 60–62 — 400/400 nhãn và điểm trùng hệt bản trước (0 khác biệt).

15/11/2026 — CHỐT bản Rojas (bản dùng cho slide 12/11): thư mục chuyển sang chỉ đọc (chmod -R a-w). Kiểm chứng trên
dataset khác làm ở thư mục riêng (pipelines/pipeline3_granovetter/), copy code từ đây, không sửa ở đây.
