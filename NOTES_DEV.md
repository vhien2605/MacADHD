> Ghi chép phát triển. Các script thí nghiệm (exp_* cũ, slide_*, build_case_*...) nhắc tới bên dưới đã được gỡ khỏi repo;
> repo chỉ giữ code của pipeline 1b (xem README).

# MAS-ADHD

Hệ multi-agent hỗ trợ sàng lọc ADHD từ dữ liệu đồng tử và eye-tracking, chuyển thể
từ baseline MacDys (dyslexia). Thiết kế và lý do chọn kiến trúc: xem
`../paper/BaoCao_MacDys_to_ADHD.pdf`.

**Trạng thái:** chạy được end-to-end — tầng dữ liệu, trích đặc trưng, ba Specialist Agent,
Board Agent và Critic Agent (LLM `openai/gpt-oss-120b` qua Groq).

## Dữ liệu

`Pupil_dataset.mat` — Rojas-Líbano et al. (2019), *Scientific Data* 6:25.
67 phiên / 50 trẻ (22 Ctrl, 28 ADHD off-med, 17 trong số đó có thêm phiên on-med).
Nhiệm vụ Sternberg visuospatial working memory, 160 trial/phiên, EyeLink 1000 @ **1 kHz**.

## Cấu trúc

```
core/
├── loader.py         giải mã MATLAB v7.3 + MCOS (table, categorical)
├── epochs.py         mốc thời gian trial, đo từ cột Events
├── pupil.py          deblink → nội suy → lọc → trừ baseline
├── gaze.py           mặt nạ hợp lệ, tâm nhiệm vụ theo phiên, ô lưới, fixation
├── trials.py         đặc trưng CẤP TRIAL (160 hàng/phiên) — nguồn của IIV
└── features.py       đặc trưng cấp phiên: trung bình + tản mạn giữa trial
agents/
├── schemas.py        Pydantic — ràng buộc vai trò mã hoá trong kiểu dữ liệu
├── llm.py            máy khách Groq, cache theo hash prompt, backoff 429
├── specialist.py     RF + SHAP ổn định qua fold + phân vị so nhóm tham chiếu
├── board.py          hợp nhất trên thang phân vị (luật) → LLM diễn giải
├── critic.py         8 rule-based check → LLM review → pass/revise
└── workflow.py       LangGraph, có conditional edge cho vòng revision
scripts/
├── extract_trials.py       67 phiên → trials.csv (10.654 trial, ~70 s)
├── extract_features.py     67 phiên → features.csv  (~140 s)
├── evaluate.py             bậc thang baseline tầng ML cho T1
├── improve.py              thí nghiệm các hướng cải thiện
├── validate_medication.py  kiểm chứng within-subject T2
├── run_assessment.py       chạy workflow cho từng trẻ (leave-one-subject-out)
└── evaluate_system.py      đánh giá TOÀN HỆ theo bucket xoay vòng
```

## Chạy

```bash
python3 -m venv .venv && .venv/bin/pip install numpy scipy pandas scikit-learn h5py

.venv/bin/python scripts/extract_features.py --mat ../dataset/Pupil_dataset.mat
.venv/bin/python scripts/evaluate.py                    # T1 tầng ML, thêm --perm N
.venv/bin/python scripts/evaluate_system.py --no-llm    # toàn hệ, 5 bucket x 10 seed
.venv/bin/python scripts/validate_medication.py         # T2 kiểm chứng thuốc
.venv/bin/python scripts/run_assessment.py --limit 3    # sinh báo cáo đầy đủ (cần khoá LLM)
```

## Pipeline hiện tại (27/10/2026)

Mặc định, không cần biến môi trường; file đặc trưng `data/processed/features_v2_nowisc.csv` (WISC chỉ là ngữ cảnh):

| Kênh | Mô hình |
|---|---|
| Pupillometry (P) | trung bình xác suất RF (38 đặc trưng) và mạng chuỗi Choi et al. (2023), `core/pupil_seq.py` |
| Oculomotor (G) | 5 số mũ Lévy (Papanikolaou et al. 2024) + hiệu chỉnh tuổi, LogisticRegression |
| Behavioral (B) | RF trên 10 đặc trưng ANOVA tốt nhất, chọn trong fold train |

Board: phân vị trong điểm out-of-fold + sum rule + ngưỡng Youden trên train. Nhãn và điểm luôn do luật chốt; LLM
(Board, Critic, Reporter) chỉ viết và kiểm lời giải thích, nên chạy có LLM ra cùng accuracy/AUC với `--no-llm`. Chế độ
cho LLM chốt nhãn kiểu MacDys đã gỡ: seed 40, 3 model lật 9 ca của luật, 3 thành đúng · 6 thành sai.

Giải thích kênh P: SHAP / bằng chứng chỉ giải thích nửa RF, nửa Choi không quy được về đặc trưng. Báo cáo kênh có
`feature_model_score` và `seq_net_score` tách riêng; Board được dặn không gán phần Choi cho các đặc trưng và phải nói
khi hai nửa trái chiều; Critic có tiêu chí 9 kiểm việc này. Không ảnh hưởng nhãn / accuracy.

Giải thích nửa Choi theo PHA của lượt (28/10/2026): Shapley chính xác trên 6 pha (encoding, delay, distractor, chờ,
probe, feedback; 64 tổ hợp) của xác suất ADHD, mốc = trial Ctrl THẬT cùng tải của tập train (`core/pupil_explain.py`).
Tính trên Kaggle cho 5 model ngoài của seed 40 (train lại, lần này lưu trọng số: `outputs/choi_explain/models`;
`scripts/choi_explain_jobs.py`), đánh giá trên 50 trẻ mạng chưa thấy (`scripts/choi_explain_eval.py` ->
`outputs/choi_explain_v6/eval.md`):

| Kiểm tra | Kết quả |
|---|---|
| Điểm model train lại vs điểm đang dùng | tương quan 0,998, lệch trung vị 0,011 → benchmark giữ nguyên (đã chạy lại: 0,848 / 0,860 / 0,915, nhãn trùng 100 %) |
| Độ nhạy theo mốc (2 bộ 10 trial Ctrl rút độc lập) | Spearman trung vị 1,00 |
| Tách đôi trial | 0,94 |
| Mạng khởi tạo ngẫu nhiên vs mạng thật | −0,11 (giải thích phụ thuộc cái mạng đã học) |
| Deletion (xoá riêng một pha) | thứ hạng 0,89, pha đầu trùng 88 % — sau khi bỏ độ lệch chung ≈ −0,1 do ghép đoạn lạ (b < 0 ở 50/50 trẻ) |
| AUC tách nhóm của Φ từng pha | feedback 0,83 · encoding 0,79 · probe 0,74 |
| Qua cổng (độ nhạy mốc ≥ 0,6 và tách đôi ≥ 0,6) | 48/50 trẻ |
| Chiều tín hiệu thô ở pha đó khớp chiều đóng góp | 62 % — chỉ dùng tín hiệu làm số MÔ TẢ, có cờ khớp / không khớp |

Mốc đường trung bình Ctrl đã bỏ: mạng chấm nó 0,07 (trial Ctrl thật 0,33) — đường trơn nằm ngoài phân phối, thổi phồng
encoding ở mọi trẻ (`outputs/choi_explain/eval_v5.md`). Chỉ trình bày THỨ HẠNG / tỉ trọng pha, không trình bày độ lớn
tuyệt đối (lẫn hiệu ứng ghép đoạn). Báo cáo kênh P có `seq_net_phases` (pha ≥ 20 % Σ|Φ|, tối đa 2); Board, Critic và
Reporter nhận thêm mục "pupil-pattern model" kèm tín hiệu đồng tử thật ở pha đó (`data/processed/pupil_phase_signal.csv`,
đã trừ mức nghỉ như đồ thị A của slide). Seed khác 40 chưa có → phần Choi vẫn ghi "không quy được" như trước.

Báo cáo bác sĩ theo khuôn 23/10 (trích số + "Other observations", `MASADHD_FULL_COVERAGE=1`), Nemotron 3.5, seed 40
(`outputs/exp_mas_trace/nemotron35_choi_phase/clinical_reports_nemotron_cov.json`; bản trước khi dọn lặp:
`*.before_tidy.json`):

| | 15/10 (seed 42) | Choi chưa theo pha | **Choi theo pha** |
|---|---|---|---|
| Đạt kiểm tra · giữ nhãn Board | 50 · 50 | 50 · 50 | **50 · 50** |
| Câu nhận xét có số | 147/176 | 142/152 | **170/170** |
| LLM ngay · sau sửa · khuôn mẫu | 6 · 22 · 22 | 16 · 27 · 7 | 8 · 38 · 4 |
| Báo cáo nêu mô hình đồng tử dựa vào pha nào | 0 | 0 | **49/50** (48 qua cổng + 1 nêu "chưa ổn định") |
| Mệnh đề Board được dữ liệu ủng hộ · ngược chiều · nói quá | — | 86 % · 48 · 3 | **90 % · 35 · 0** |

Truy vết (91 mục "pupil-pattern model"): mọi mục đều được dẫn trong báo cáo, kèm giá trị của trẻ; chiều tăng/giảm rủi ro
khớp dấu Φ 91/91; cờ "khớp / không cho thấy lý do" khớp `eval_per_child.csv` 91/91; tỉ trọng % khớp Φ 87/91 (4 mục lệch
1 điểm % do làm tròn share 3 chữ số rồi làm tròn tiếp — đã đổi sang 4 chữ số cho lượt sau; Board và báo cáo dùng cùng
số nên không mâu thuẫn nhau). Trùng lặp: 0 mã nằm ở cả hai phần ủng hộ / mâu thuẫn, 0 câu lặp, 0 mục trùng nghĩa trong
gói bằng chứng. `_tidy_report` (reporter) bỏ cụm "(child X vs Y in control children)" chèn lại khi số đó đã có trong
đoạn và mã dẫn hai lần trong cùng câu — chỉ nhận khi bản đã dọn vẫn đạt mọi kiểm tra; còn 4 ca dẫn cùng mã ở HAI câu
liền nhau theo đúng khuôn hai tầng (câu giá trị → câu tỉ trọng của mô hình), không lặp số.

Hình dạng đường cong giải thích vì sao mạng dựa vào một pha (`scripts/choi_shape_explain.py`, `choi_shape_intervene.py` ->
`outputs/choi_explain_v6/shape/{results,intervene}.md`; CPU, không train lại). Đặc trưng tính trên chính đầu vào của mạng
(z theo trial): level, slope, peak_lat, rise (thay đổi so với đầu pha), wiggle (dao động quanh xu hướng).
- Thêm hình dạng vào mức trung bình: Spearman LOCO cấp trẻ wait −0,03→0,70, feedback 0,33→0,66, distractor 0,07→0,37
  (đều vượt p95 hoán vị); probe đã giải thích bằng level (0,78); encoding 0,16 và delay 0,13 yếu.
- Can thiệp (giữ mức trung bình pha, ±0,5 z, cùng model ngoài fold): encoding·wiggle +0,28 (100 % trẻ đúng chiều),
  wait·rise +0,13 (100 %), feedback·rise +0,03 (90 %), distractor·rise +0,02 (76 %), probe·level −0,11 (100 %, đối chứng);
  probe·wiggle KHÔNG xác nhận (CI chứa 0). Sửa "+wiggle" = sóng sin nhân tạo nên độ lớn có thể bị thổi phồng; chiều "−"
  (làm trơn) vẫn cùng hướng.
- Mốc Shapley là trial Ctrl của tập train mạng đã học (chấm 0,33; trẻ Ctrl chưa thấy 0,45) -> Φ > 0 ở 64–77 % trẻ Ctrl:
  "raising its risk score" chỉ đúng nghĩa so với trial đã học; nên so với trẻ Ctrl chưa thấy (Φ̃ = Φ − trung vị Ctrl khác).
  Lệch này không phải nguyên nhân chính của mục "không khớp" (khớp 53 → 54/91).
- 37 mục mức trung bình không khớp: đặc trưng hình dạng chọn trước lệch đúng chiều Φ̃ ở 23/32 (72 %; ngẫu nhiên 57 %, p95 69 %),
  20 mục cùng chiều ở cả hai nửa trial.
- Kiểm liều (a = 0,2 z; wiggle = phóng / thu phần dư sẵn có ×1,5 / ×0,5, không sóng nhân tạo; `intervene_a02.md`):
  encoding·wiggle +0,12 (100 %), wait·rise +0,07 (100 %), feedback·rise +0,014 (90 %) giữ chiều; distractor·rise 60 %,
  probe·wiggle ngược (34 %) -> loại.
- ĐÃ ĐƯA VÀO HỆ (`agents/specialist.SEQ_SHAPE_FEATURE` = encoding·wiggle, wait·rise, feedback·rise;
  `data/processed/pupil_phase_shape.csv` từ `scripts/choi_phase_shape.py`): chiều Choi nói "so với trẻ Ctrl"
  (Φ − trung vị Φ trẻ Ctrl khác); lý do = mức trung bình nếu khớp, không thì hình dạng nếu lệch đúng chiều, ổn định hai nửa
  trial và vượt ≥ 60 % trẻ Ctrl train, không thì nói thẳng chưa rõ. Board, Critic, Reporter dùng chung `seq_direction` /
  `seq_reason`. Khuôn mẫu seed 40: 50/50 đạt kiểm tra, 91 mục Choi = 51 mức · 19 hình dạng · 21 chưa rõ (trước: 53 · 0 · 38).
  Benchmark không đổi (seed 40–44: 0,848 / 0,860 / 0,915, 250/250 nhãn trùng, điểm lệch 0).
- Lượt LLM `outputs/exp_mas_trace/nemotron35_choi_shape` (Nemotron 3.5, seed 40; trace acc 0,86, nhãn Board giữ 50/50):
  91 mục Choi đều được dẫn; tỉ trọng, chiều "so với trẻ Ctrl" và loại lý do (mức 51 · hình dạng 19 · chưa rõ 21) khớp
  `seq_net_phases` 91/91; 0 mã trùng giữa các phần, 0 câu lặp. Mệnh đề Board được dữ liệu ủng hộ 89 % (lượt trước 90 %;
  ngược chiều 35 → 46, đều ở gaze Lévy / hành vi — dao động LLM, không ở phần Choi; `outputs/agent_vs_data_choi_shape.html`).
  Bản báo cáo đầu (`*.v1_dircheck.json`) rơi khuôn mẫu 14/50: kiểm tra chiều đọc nhầm cụm "toward ADHD more than in
  control children" / câu hình dạng thành chiều của số đo -> `reporter.MODEL_DIR` bỏ các cụm nói về mô hình trước khi so chiều.
  Bản chính `clinical_reports_nemotron_cov_v2.json` (sau sửa, có `profile`): 50/50 đạt kiểm tra, 168/168 câu có số,
  LLM ngay · sau sửa · khuôn mẫu 4 · 40 · 6 (v1: 4 · 32 · 14), giữ nhãn 50/50; 91 mục Choi khớp 91/91, 0 trùng lặp;
  50/50 báo cáo có phần tổng kết theo dấu hiệu sinh lý (trung vị 141 chữ, 0 trích dẫn lọt vào).

Tổng kết theo dấu hiệu sinh lý đã nghiên cứu (`agents/mechanism.py`, trường `profile` của báo cáo bác sĩ). Gom các mã [E#]
báo cáo đã dẫn thành biểu hiện, xếp theo nhóm dấu hiệu (hệ arousal / nỗ lực qua đồng tử, chú ý duy trì, trí nhớ làm việc,
kiểm soát ánh nhìn, arousal cảm xúc), mỗi nhóm một câu lời thường nghiên cứu biết gì (ghi rõ mức: nhất quán / đã thấy ở ADHD /
mới là giả thuyết), một dòng đối chiếu nhóm ADHD của chính dataset, một dòng "Looks typical on". Tất định, LLM không viết,
**không trích dẫn bài báo trong báo cáo** (theo yêu cầu); nguồn từng câu ở `data/literature/mechanisms.json` (13 bài, DOI đã
đối chiếu Crossref; Wainstein 2017 và Karatekin 2009 đọc toàn văn) để dẫn trong khoá luận. Dấu hiệu y văn còn tranh cãi
(tần số chớp mắt ~ dopamine) không đưa vào. Đối chiếu nhóm (`scripts/mechanism_concordance.py` ->
`data/processed/mechanism_concordance.csv`, 28 off-ADHD vs 22 Ctrl, mô tả): 54 chỉ số, 37 cùng chiều y văn p < 0,05,
12 nghiêng cùng chiều, 5 không khác, 0 ngược chiều; phản ứng đồng tử với ảnh cảm xúc không khác nhóm (p = 0,42).

Bản đọc cho bác sĩ 4 phần (`agents/clinical_view.py`, không gọi LLM; 50 ca ở
`outputs/exp_mas_trace/nemotron35_choi_shape/clinical_reports_v2_4sections.md`): CLINICAL SUMMARY · KEY FINDINGS · UNCERTAINTY &
LIMITATIONS · RECOMMENDED NEXT STEPS + phụ lục đủ đầu vào mô hình; không in mã [E#] (bản cho bác sĩ không có bảng
bằng chứng — truy vết ở JSON báo cáo / model_inputs.json). KEY FINDINGS theo từng kênh: mô hình đánh giá trẻ ra sao (phân vị trong
tập train) -> lý do chính -> ĐỦ mọi đầu vào mô hình thật sự dùng kèm tỉ trọng SHAP của chính mô hình đã chấm trẻ
(`scripts/model_inputs.py` -> `<trace>/model_inputs.json`; fit lại theo fold, khớp điểm trace ≤ 5e-5 ở cả 3 kênh;
Behavioral chỉ 10 cột chọn trong fold; đồng tử đủ 37 đầu vào RF + đủ 6 pha Choi). Chỉ số |z| ≥ 1 có số; trong khoảng
thường nêu tên nếu ≥ 2 % hoặc báo cáo đã dẫn, còn lại ở phụ lục. Bằng chứng mô hình KHÔNG dùng (101 mục / 50 ca, vd
chỉ số rời lưới, tỉ lệ trả lời trễ khi không nằm trong 10 cột Behavioral) bị bỏ khỏi mọi phần, kể cả vế câu LLM dẫn
chúng (thay bằng mô tả tất định của mục còn lại). Kiểm tra 50 ca: 0 mã bị bỏ còn lọt, 0 mã mô hình dùng bị mất.

Báo cáo LLM v3 (`clinical_reports_nemotron_cov_v3.json`, bản 4 phần `clinical_reports_v3_4sections.md`): prompt coi
mã [E#] là nhãn ẩn (câu phải tự đủ nghĩa; bộ kiểm tra số / chiều vẫn dùng mã), viết theo khung 4 phần bằng lời thường, và
gói bằng chứng CHỈ gồm đầu vào mô hình thật sự dùng (`specialist.model_input_columns`, khớp model_inputs.json 100 %;
844 -> 743 mục). Kết quả: 50/50 đạt, 181/181 câu có số, LLM ngay · sau sửa · khuôn mẫu 4 · 39 · 7, giữ nhãn 50/50, 0 câu
nhắc mã bằng chữ, Choi 91/91 khớp, 0 trùng lặp. Sửa kiểm tra chiều: "more slowly" (DOWN thêm "slowly") và mệnh đề bị cắt
tại chữ hoa "ADHD" (MODEL_DIR) — 3 ca bị chặn nhầm chạy lại đều thành LLM. Chạy bằng 3 tiến trình song song (cache LLM
chung), gộp; bản tiến trình chính dở dang: `*_v3_main49.json`.
Nguyên nhân chậm / JSON hỏng (~38 % lời gọi, cả các lượt trước): tiền tố /no_think KHÔNG tắt suy nghĩ của Nemotron 3.5
trên NVIDIA — phản hồi hỏng dùng hết 16 000 token suy nghĩ, content rỗng (`_runs/llm_bad_json`). Thêm
`LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'`: câu thử 30 s / 764 token suy nghĩ -> 2 s / 0.
Đã thử trên 6 ca: enable_thinking=false chỉ 1/6 ca LLM qua kiểm tra, `{"reasoning_budget": 4000}` (tham số top-level,
giới hạn được suy nghĩ) 2/6 vs 4/6 khi để mặc định -> KHÔNG dùng, giữ cấu hình /no_think như v3.

Báo cáo v4 = BẢN CHÍNH (`clinical_reports_nemotron_cov_v4.json`, bản cho bác sĩ `clinical_reports_v4_doctor.md`,
`_runs/choi_shape_reports_v4.sh`): bác sĩ đọc bản 4 phần của `agents/clinical_view.py` — KEY FINDINGS dựng tất định
(không nói về mô hình / tỉ trọng / điểm từng mô hình, không phụ lục; chỉ số không đơn vị kèm thang `reporter.SCALE`;
chỉ số lệch nói theo chiều so với Ctrl); tóm tắt chỉ lời (kiểm tra + bỏ cụm số trong ngoặc); phần LLM bác sĩ đọc không
được nói "model / AI / contribution / training sample" (`MODEL_TALK`, câu mạng chuỗi lỡ chép thì thay bằng
`_say_seq_plain`). Độ phủ product khuôn 23/10: gói bằng chứng giữ mục ánh nhìn VISIBLE (rời lưới, cách tâm) dù mô hình
không dùng — v3 đã lỡ lọc mất (0 mục), v4 51 mục / 29 ca, đều hiện ở "Also shown on the screen". Kết quả: 50/50 đạt,
giữ nhãn 50/50, LLM 40 (đạt ngay 10) · khuôn mẫu 10 (phần lớn do JSON rỗng), tóm tắt có số 0/50 (v3 38), câu nói về mô
hình 0 (v3 82), Choi 91/91 được nêu. Văn khuôn mẫu ca nguy cơ thấp sửa ("look like those of control children").
Benchmark chạy lại 29/10 (`outputs/_bench_20261029`): 0,848/0,860/0,915 và 0,840/0,858/0,920 — không đổi.

Thử thêm chỉ số ánh nhìn gốc (rời lưới, độ vững, quét) vào Gaze agent bên cạnh Lévy (`outputs/exp_gaze_extra/results.md`,
cờ MASADHD_GAZE_EXTRA, mặc định tắt): không biến thể nào thắng accuracy (seed 40–44 tốt nhất 0,832 vs 0,848; 60–62
0,820 vs 0,840) -> giữ Lévy. Các chỉ số này chỉ dùng làm quan sát mô tả trong báo cáo.

| Toàn hệ, tầng luật | Accuracy | F1 | AUC |
|---|---|---|---|
| seed 40–44 (chọn cấu hình) | 0,848 ± 0,032 | 0,860 | 0,915 |
| seed 60–62 (kiểm chứng) | 0,840 ± 0,043 | 0,858 | 0,920 |

Mạng Choi cần GPU nên điểm được tính sẵn theo **tập trẻ train** ở `outputs/choi_jobs/` (`scripts/choi_jobs.py`, chạy
trên Kaggle — `kaggle/README.md`); hiện có cho `evaluate_system` seed 40–44, 60–62 và bản 50 trẻ (`full_model.pt`).
Tập train chưa có điểm (seed khác, `--holdout`, leave-one-out của `run_assessment`) thì agent cảnh báo và chỉ dùng
RF — sinh job bằng `choi_jobs.py make` rồi chạy trên Kaggle. Code trước khi chốt: `outputs/_backup/code_before_latest_*.tar.gz`.

## Ba lỗi phát hiện khi chạy thử — và cách xử lý

Ghi lại vì cả ba đều âm thầm, không gây crash, và hai trong số đó mâu thuẫn với
giả định ban đầu trong báo cáo thiết kế.

**1. RT bị cắt cụt ở 1500 ms → không dùng được ex-Gaussian.**
Cửa sổ probe dài đúng 1,5 s nên mọi phản hồi chậm hơn không được ghi. RT lớn nhất
đo được là 1497 / 1489 / 1344 ms, và độ lệch phân bố **âm** ở 2/3 phiên đầu.
Ex-Gaussian giả định đuôi phải mũ — với dữ liệu kiểm duyệt bên phải thì `tau`
không ước lượng được (method-of-moments trả về 0 vô nghĩa).
→ Thay bằng `behav_slow_rate` và `behav_lapse_rate`. Đuôi chậm ở nhiệm vụ này
biểu hiện thành **trial không trả lời**, chứ không thành RT lớn.

**2. Gaze lệch hiệu chuẩn 58–274 px → không được lấy tâm màn hình làm gốc.**
Trung vị gaze theo trục y rơi vào 690–810 px trong khi tâm màn hình là 540.
Lấy (960, 540) làm gốc thì "tỉ lệ gaze ngoài lưới" lên tới 75–100% — nó đang đo
lệch hiệu chuẩn chứ không đo mức rời nhiệm vụ, và lệch đó khác nhau giữa các phiên.
→ `estimate_task_center()` ước lượng gốc theo **từng phiên** từ trung vị gaze trong
các cửa sổ encoding (lúc trẻ buộc phải nhìn vào lưới). Sau khi sửa, tỉ lệ ngoài lưới
trong cửa sổ probe về 2–22% — hợp lý về mặt vật lý.

**3. Đệm chớp mắt quá tay → mất 30–50% dữ liệu.**
Đệm ±100 ms quanh *mọi* đoạn mất dữ liệu, kể cả dropout 1 mẫu, kéo tỉ lệ mẫu hợp lệ
từ 94% xuống 46%.
→ Chỉ đoạn ≥ 50 ms (chớp mắt thật) mới được đệm 100 ms; dropout ngắn đệm 10 ms.
Tỉ lệ hợp lệ về 62–84%.

## Kết quả (5 bucket xoay vòng, chia fold theo `Subject`, tầng luật)

Mỗi seed là một cách xáo 50 trẻ vào 5 bucket — **không phải dữ liệu khác**.
Ba bộ seed có ba vai trò khác nhau:

| Bộ seed | Vai trò | Accuracy | F1 | AUC |
|---|---|---|---|---|
| 0–9 | **dùng để chọn cấu hình** | 0,816 | 0,833 | 0,875 |
| 10–29 | kiểm chứng (có tham gia chốt sum/max) | 0,804 | 0,819 | 0,868 |
| **40–59** | **chưa dùng cho bất kỳ quyết định nào** | **0,808** | **0,824** | **0,870** |

Bộ đã dùng để chọn cao hơn 0,008 — đúng là phần lạc quan do chọn lọc.
Số báo cáo lấy từ **seed 40–59**.

Năm quyết định được chốt bằng số đo trên seed 0–9: ① có thêm đặc trưng dao động
giữa trial không · ② có nạp phiên on-medication vào train không · ③ cách chuẩn
hoá điểm · ④ luật gộp · ⑤ có giữ prior theo kênh không.

| Cấu hình | Accuracy | F1 | AUC |
|---|---|---|---|
| Một RandomForest gộp thẳng toàn bộ đặc trưng | 0,772 ± 0,041 | 0,787 ± 0,040 | 0,820 ± 0,025 |
| **Hệ MAS-ADHD** | **0,808 ± 0,026** | **0,824 ± 0,021** | **0,870 ± 0,018** |

So sánh theo cặp trên cùng bộ fold (seed 40–59):

| | Δ trung bình | Thắng | Wilcoxon |
|---|---|---|---|
| **Accuracy** | **+0,036** | **14/20 seed** | **p = 0,0026** |
| **F1** | **+0,036** | **14/20 seed** | **p = 0,0022** |
| **AUC** | **+0,050** | **20/20 seed** | **p = 0,0001** |

Từng specialist: Pupillometry 0,792 · Behavioral 0,791 · Oculomotor 0,752 (AUC).

**Giới hạn của cách này:** bộ seed giữ riêng chống được việc chọn cấu hình hợp
với một cách chia bucket cụ thể, nhưng KHÔNG chống được việc khớp quá với chính
50 trẻ này. Muốn loại trừ điều đó phải có bộ dữ liệu độc lập.

## Hai thay đổi đưa accuracy từ 0,74 lên 0,81

Cả hai đều xuất phát từ cùng một quan sát: **bài toán không nằm ở tầng gộp**.
Thử 16 luật gộp khác nhau trên bộ specialist cũ thì luật tốt nhất chỉ hơn luật
đang dùng 0,005 AUC, và trần lý thuyết của mọi cách gộp tuyến tính là 0,856 —
tức tầng gộp đã kịch. Cũng không phải ngưỡng: ngưỡng tối ưu chọn gian lận ngay
trên tập test cũng chỉ đưa accuracy lên 0,808.

**1. Đặc trưng tản mạn giữa các trial (IIV).** Mọi đặc trưng cấp phiên trước đây
đều là TRUNG BÌNH của 160 trial. Trung bình xoá đúng thứ mà tài liệu ADHD coi là
dấu hiệu cốt lõi: trẻ ADHD không phải lúc nào cũng làm kém, mà làm KHÔNG ĐỀU
(Kofler et al. 2013, tổng hợp 319 nghiên cứu, Hedges' g ≈ 0,76 — mạnh hơn hiệu
suất trung bình). Bổ sung độ lệch chuẩn / hệ số biến thiên / độ lệch phân bố /
khoảng tứ phân vị cho từng đại lượng, tính giữa các trial trong cùng một phiên.

Kết quả: Pupillometry 0,761 → 0,805 và Oculomotor 0,696 → 0,745. Quan trọng hơn,
đây là thay đổi **đầu tiên nâng được trần accuracy** (0,810 → 0,838); trước đó
mọi thứ khác đều kẹt ở 0,808.

**2. Hợp nhất trên thang phân vị thay vì xác suất thô, rồi lấy sum rule.** Ba kênh có thang xác
suất khác hẳn nhau — Oculomotor hiếm khi vượt 0,6 trong khi Behavioral trải gần
hết [0,1]. Lấy trung bình ba con số đó là cộng ba thước đo khác đơn vị. Nay mỗi
specialist quy điểm của mình về **vị trí trong nhóm tham chiếu** (tập huấn luyện,
lưu kèm model) rồi Board mới hợp nhất.

Một mình nó không đủ (+0,009 accuracy, 13/30 seed, không ý nghĩa). Một mình IIV
cũng chỉ +0,039. Đi cùng nhau thì được +0,063 — vì phân vị chỉ phát huy khi ba
kênh đã mạnh xấp xỉ nhau, mà chính IIV là thứ kéo Oculomotor lên.

### Tầng gộp: bỏ công thức tự đặt, dùng luật có trong tài liệu

Bản đầu dùng `w = prior_kênh × (0,5 + 0,5·confidence) × data_quality`. Công thức
này **do tôi tự đặt**, có ba hằng số không nguồn (prior 1,00/0,85/0,55; hệ số nền
0,5; sàn 0,1), và tệ hơn: `prior` ước lượng từ AUC đo trên **chính tập đánh giá**
— lập luận vòng tròn.

Thay bằng hai bước, cả hai đều có nguồn và **không còn hằng số nào đặt tay**:

1. **Chuẩn hoá điểm** thành phân vị trong nhóm tham chiếu (phân bố điểm
   out-of-fold của tập train, lưu kèm model nên chấm được cho từng trẻ lẻ).
   Jain, Nandakumar & Ross (2005), *Pattern Recognition* 38(12):2270–2285,
   "Score normalization in multimodal biometric systems".
2. **Sum rule**: trung bình cộng đều tay, mỗi kênh đúng 1/3. Kittler, Hatef,
   Duin & Matas (1998), *IEEE TPAMI* 20(3):226–239, "On Combining Classifiers"
   chứng minh sum rule ít nhạy nhất với sai số ước lượng posterior. Đây cũng
   đúng là luật MacDys dùng (`macdys/app/agents/board.py:185`).

Đã đo **28 tổ hợp** (4 cách chuẩn hoá × 7 luật gộp) trên 30 seed giữ riêng:
sum / product / median / max / min của Kittler; trọng số log-odds
`w_i = log(p_i/(1-p_i))` theo Nitzan & Paroush (1982) với `p_i` ước lượng trong
fold train; và Decision Templates — Kuncheva, Bezdek & Duin (2001),
*Pattern Recognition* 34(2):299-314.

Ở tầng ML, `rank + sum` thắng công thức tự đặt rõ: accuracy **0,785 → 0,819**
(23/30 seed, p < 0,001), AUC 0,853 → 0,867. Decision Templates thua ở mọi cách
chuẩn hoá (0,774-0,785).

Trung thực về cái giá: ở **toàn hệ**, công thức tự đặt vẫn nhỉnh hơn khoảng
**0,007** trên cả ba chỉ số (AUC p < 0,001; ACC p = 0,124; F1 p = 0,064). Chọn
luật trong tài liệu là chấp nhận mất 0,007 để đổi lấy việc mọi con số đều truy
được về nguồn hoặc ước lượng trong fold train.

`rank + max` (cũng là luật Kittler, cũng không hằng số) cho AUC cao hơn nhưng
accuracy thấp hơn ở **cả hai tầng đo**, nên không chọn:

| toàn hệ, seed 10-29 | Accuracy | F1 | AUC |
|---|---|---|---|
| `rank + sum` | **0,804** | 0,819 | 0,868 |
| `rank + max` | 0,789 | 0,820 | **0,888** |

`max - sum`: ACC -0,015 (p = 0,162, không ý nghĩa) · AUC +0,020 (p = 0,0001).
Đổi luật bằng biến môi trường `MASADHD_FUSION=max` nếu cần ưu tiên AUC.

`tanh` cho kết quả **trùng khít** `z-score` ở mọi luật gộp: hệ số 0,01 trong
tanh-estimator làm hàm gần như tuyến tính trong dải điểm này. Muốn dùng đúng
nghĩa thì phải cài ước lượng Hampel cho vị trí/thang, không phải mean/sd.

`confidence` và `data_quality` **không còn tham gia tính điểm** — chỉ dùng để
báo mức tin cậy và để Board diễn giải.

## Hai hướng đã thử và loại

**Thêm 17 phiên on-medication vào tập train** (chỉ cho trẻ thuộc fold train).
AUC tăng thật và rất nhất quán: 0,849 → 0,867, thắng 10/10 seed, p = 0,002.
Nhưng **trần accuracy không nhúc nhích** (0,808 → 0,806) — phần đường ROC được
cải thiện nằm ở vùng không đổi được thành quyết định đúng. Khi đã có IIV thì nó
còn làm accuracy xấu đi (0,798 → 0,759). Loại.

**RF học trực tiếp trên từng trial rồi tổng hợp phân bố xác suất.** Pupillometry
lên 0,799 nhưng Oculomotor sập còn 0,531: đặc trưng gaze đo trong một cửa sổ
1,5 s quá nhiễu để chấm điểm từng trial. Loại — nhưng chính thất bại này chỉ ra
cách dùng đúng dữ liệu cấp trial là lấy ĐỘ TẢN MẠN của nó, tức hướng IIV ở trên.

## Cạm bẫy đã tránh

**Chọn đặc trưng nhìn thấy nhãn.** Chọn 8 đặc trưng "mạnh nhất" theo kích thước
hiệu ứng đo trên **toàn bộ** dữ liệu cho AUC 0,866 — nhiễm rò rỉ, vì việc chọn
đã thấy nhãn của tập test. Làm đúng (`SelectKBest` *bên trong* fold train) chỉ
còn 0,799.

**Chọn cấu hình rồi báo p-value của chính nó.** Lưới thử 24 cấu hình cho cấu hình
tốt nhất p = 0,010 — nhưng với 24 phép so sánh thì sau Bonferroni chỉ còn ~0,24.
Mọi con số trong README này đo lại trên bộ seed 10–39, không tham gia việc chọn.

**Xếp hạng theo mẻ.** Bản đầu của tầng gộp phân vị xếp hạng một trẻ so với chính
các trẻ khác trong cùng mẻ dữ liệu — cho accuracy 0,815, nhưng ngoài đời không
có mẻ, trẻ đến khám từng em một. Bản triển khai được (xếp theo nhóm tham chiếu
cố định) cho 0,798. Con số báo cáo là 0,798.

**Nhóm tham chiếu lấy dự đoán in-sample.** RF dự đoán trên chính dữ liệu đã học
ra xác suất cực đoan hơn hẳn, nên thang phân vị sẽ lệch so với thang của một trẻ
mới. Nhóm tham chiếu dựng từ dự đoán out-of-fold.

**Trộn phiên on-med và off-med của cùng một trẻ.** Bản đầu của đặc trưng IIV gộp
theo `subject`, mà 17 trẻ có 2 phiên — và cả 17 đều là ADHD, không trẻ chứng nào
có. Gộp 2 phiên làm một sẽ cộng thêm phương sai giữa hai phiên vào độ lệch chuẩn,
tạo ra một đường rò rỉ nhãn tiềm tàng. Đã sửa thành gộp theo `(subject, group)`.

