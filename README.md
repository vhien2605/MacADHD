# MacADHD

Hệ multi-agent hỗ trợ sàng lọc ADHD ở trẻ từ dữ liệu đồng tử, eye-tracking và hành vi, chuyển thể từ
MacDys (dyslexia). Đây là bản đã chốt chạy trên bộ Rojas-Líbano et al. (2019).

- **3 specialist agent** theo kênh bằng chứng:
  - **Pupillometry** — mạng chuỗi Choi trên tín hiệu đồng tử từng trial (`core/pupil_seq.py`, train trên Kaggle GPU)
  - **Oculomotor (Gaze)** — 5 số mũ Lévy (Papanikolaou 2024) + tuổi, LogisticRegression
  - **Behavioral** — đúng/sai, RT, độ dao động giữa các trial (top-10 ANOVA + RF)
- **Board** hợp nhất trên thang phân vị so với nhóm tham chiếu (sum rule, ngưỡng Youden trên tập train)
- **Critic** kiểm tra bằng luật + LLM, có vòng sửa (LangGraph, `agents/workflow.py`)
- **Báo cáo cho bác sĩ** viết ở bước cuối (`agents/reporter.py`)

WISC chỉ làm ngữ cảnh, không vào mô hình (tránh rò nhãn).

## Kết quả (không LLM, CV 5 bucket theo trẻ, 22 Ctrl / 28 ADHD không thuốc)

| Seed | Accuracy | F1 | AUC |
|---|---|---|---|
| 40–44 | 0,836 | 0,848 | 0,920 |
| 60–62 | 0,860 | 0,873 | 0,920 |

Dự đoán từng trẻ: `outputs/verify_seed40-44/`, `outputs/verify_seed60-62/`. Lịch sử thay đổi: `PIPELINE1.md`, `PIPELINE1B.md`.
Ghi chép phát triển chi tiết (các thí nghiệm, lý do chọn kiến trúc): `NOTES_DEV.md`.

## Dữ liệu

Repo **không kèm dữ liệu**. Bộ Rojas dùng giấy phép CC BY-NC-ND, không cho phát hành bản biến đổi.
Tải `Pupil_dataset.mat` từ figshare: <https://doi.org/10.6084/m9.figshare.7218725> rồi đặt ở `../dataset/Pupil_dataset.mat`
(cùng cấp với thư mục repo), hoặc truyền `--mat`.

> Rojas-Líbano D., Wainstein G., Carrasco X., Aboitiz F., Crossley N., Ossandón T. (2019). A pupil size, eye-tracking and
> neuropsychological dataset from ADHD children during a cognitive task. *Scientific Data* 6:25.

## Cài đặt

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Chạy lại

```bash
# 1. Trích đặc trưng từ file .mat -> data/processed/
.venv/bin/python scripts/extract_features.py --mat ../dataset/Pupil_dataset.mat   # features.csv
.venv/bin/python scripts/extract_lit_features.py                                  # features_lit.csv (Lévy)
.venv/bin/python scripts/extract_wisc.py                                          # wisc.csv (chỉ làm ngữ cảnh)
.venv/bin/python scripts/build_features_v2.py                                     # features_v2.csv
# features_v2_nowisc.csv = features_v2.csv bỏ các cột behav_wisc_*
.venv/bin/python -c "import pandas as p; d=p.read_csv('data/processed/features_v2.csv'); \
  d[[c for c in d.columns if not c.startswith('behav_wisc_')]].to_csv('data/processed/features_v2_nowisc.csv', index=False)"

# 2. Đánh giá toàn hệ (tầng luật, không cần khoá LLM)
.venv/bin/python scripts/evaluate_system.py --features data/processed/features_v2_nowisc.csv \
    --no-llm --buckets 5 --seeds 5 --seed-start 40 --out outputs/verify_seed40-44
```

Điểm của mạng Choi cho đúng các fold trên đã tính sẵn ở `outputs/choi_jobs/` (246 job). Muốn train lại thì tạo
`data/processed/choi_trials.npz` bằng `scripts/exp_pupil_seq.py` rồi làm theo `kaggle/README.md`.

Chạy có LLM (Board / Critic / báo cáo bác sĩ): đặt khoá qua biến môi trường `LLM_API_KEY` (hoặc `GROQ_API_KEY`,
`OPENAI_API_KEY`), cùng `LLM_BASE_URL`, `LLM_MODEL`; bỏ `--no-llm`. Không commit file `.env`.
Ví dụ báo cáo bác sĩ: `outputs/exp_mas_trace/nemotron35_choi_shape/`.

## Cấu trúc

```
core/      đọc .mat (MATLAB v7.3 + MCOS), cắt trial, tiền xử lý đồng tử/gaze, đặc trưng, mạng Choi
agents/    specialist, board, critic, reporter, LangGraph workflow, client LLM
scripts/   chỉ những gì pipeline 1b dùng:
           extract_features / extract_lit_features / extract_wisc / build_features_v2   đặc trưng
           exp_pupil_seq (cắt trial + train) / choi_jobs                              mạng Choi
           choi_trial_meta / choi_explain_jobs / choi_explain_eval /
           choi_phase_signal / choi_phase_shape / choi_shape_explain / choi_shape_intervene   giải thích Choi theo pha
           mechanism_concordance                                                       bảng cơ chế y văn
           evaluate_system / run_assessment                                            đánh giá toàn hệ
           exp_mas_trace / run_clinical_reports / model_inputs                         báo cáo bác sĩ (có LLM)
kaggle/    dataset + kernel để train mạng Choi trên GPU
outputs/   điểm Choi, giải thích theo pha, kết quả kiểm chứng, ví dụ báo cáo
data/literature/mechanisms.json   từ điển cơ chế y văn dùng cho phần giải thích
```
