# MAC-ADHD

**Multi-Agent Collaboration Framework for ADHD Diagnosis**: hỗ trợ chẩn đoán ADHD từ dữ liệu eye-tracking.

Nội dung README tóm tắt từ slide tổng hợp của dự án (22 slide). Lịch sử pipeline trước đây (27/10/2026) ở [`docs/README_pipeline_2710.md`](docs/README_pipeline_2710.md).

## 1. Bài toán

- **Bối cảnh.** ADHD được chẩn đoán chủ yếu dựa trên lời kể về hành vi, chưa có xét nghiệm sinh học khách quan; chỉ dựa vào hành vi dễ chẩn đoán thiếu hoặc thừa. Đồng tử và đường đi mắt trong nhiệm vụ trí nhớ làm việc là ứng viên dấu ấn khách quan.
- **Đầu vào.** Bản ghi eye-tracking của một trẻ trong một nhiệm vụ nhận thức: đường kính đồng tử, vị trí nhìn (x, y), mốc sự kiện và câu trả lời.
- **Đầu ra.** (1) Điểm rủi ro ADHD và nhãn nhị phân ADHD / đối chứng; (2) báo cáo giải thích cho bác sĩ, có bằng chứng truy được.
- **Vai trò.** Công cụ hỗ trợ; quyết định chẩn đoán thuộc về bác sĩ. Nhãn ADHD là nhãn lâm sàng do nguồn dữ liệu cung cấp.
- **Ràng buộc thiết kế.** Một pipeline duy nhất cho cả hai đầu ra; luật cố định chốt nhãn, LLM chỉ diễn giải và không được đổi nhãn.

## 2. Dữ liệu

### Bộ chính: Rojas-Líbano et al. (2019), *Sci Data* 6:25

| Mục | Nội dung |
|---|---|
| Người tham gia | 50 trẻ. ADHD 28 trẻ (10,71 ± 0,54 tuổi; 24 nam / 4 nữ), chẩn đoán bởi bác sĩ thần kinh, đều dùng methylphenidate; 17 trẻ đo cả hai phiên có / không thuốc. Chứng 22 trẻ (11,58 ± 0,50 tuổi; 18 nam / 4 nữ). |
| Tác vụ | Sternberg không gian trì hoãn: ghi nhớ 3 hoặc 6 chấm trên lưới 4×4 (ba mảng 750 ms), nhiễu 500 ms, trả lời có/không trong 1,5 s. 160 trial = 8 block × 20, khoảng 30 phút. |
| Thiết bị | EyeLink 1000, 1 kHz, mắt phải. |
| Thành phần | Đường kính đồng tử theo thời gian; vị trí nhìn x, y (px); mã sự kiện 1–10; hành vi theo trial (tải, loại nhiễu, đáp án, đúng/sai, RT); nhóm, tuổi, WISC. |

### Bộ phụ kiểm chứng: Moussaoui-2 (M2)

| Mục | Nội dung |
|---|---|
| Người tham gia | Sinh viên đại học (UTSC). ADHD 36 người (tuổi trung vị 22), chứng 53 người (tuổi trung vị 19). |
| Tác vụ | Trí nhớ làm việc không gian, tải 1 vs 3, 192 trial. Benchmark dùng điều kiện WM (90 người). |
| Thiết bị | EyeLink II, 500 Hz, hai mắt. |
| Nguồn | Moussaoui, Frost & Niemeier, *Neuropsychologia* 234:109610 (2026); *Acta Psychologica* 260:105633 (2025). |

Dữ liệu không nằm trong repo (`data/` bị bỏ qua); xem nguồn gốc ở hai bài báo trên.

## 3. Kiến trúc Full MAS

Dữ liệu tách thành ba kênh **Pupil**, **Gaze** và **Behavioral**. Mỗi Specialist xuất điểm, bằng chứng và chất lượng vào một báo cáo có cấu trúc. Sau Specialist là hai nhánh tách bạch:

```
Dữ liệu Rojas ─┬─ Pupillometry Agent ─┐                    ┌─ A · CHẨN ĐOÁN (luật)
               ├─ Oculomotor Agent  ──┼─ Report / kênh ────┤    phân vị OOF → r = (pP + pG + pB)/3 → ngưỡng Youden → nhãn
               └─ Behavioral Agent  ──┘  điểm · [E#] · QC  └─ B · GIẢI THÍCH
                                                                Board draft → Critic → Board final → Reporter v7
```

| Agent | Mô hình | Giải thích | Nguồn phương pháp |
|---|---|---|---|
| Pupillometry | Mạng chuỗi Choi: BRITS (impute hai chiều) → BiLSTM 2 lớp + Conv (k = 3…11) → P(ADHD) từng trial, trung bình theo trẻ | Shapley theo 6 pha của trial | Choi, Jang & Kim, IJAIT (2023) |
| Oculomotor | 5 số mũ Lévy (α_pdf, α_pdf_x, α_pdf_y, γ_msd, α_dfa) → Logistic Regression | SHAP tuyến tính | Papanikolaou et al., Entropy (2024) |
| Behavioral | 34 đặc trưng / phiên (accuracy, d′, RT, dao động giữa trial, lapse) → top-10 ANOVA trong fold train → Random Forest (300 cây, sâu 4) | TreeSHAP | — |

**Nhánh chẩn đoán (cố định trước khi LLM viết).** Điểm ba kênh đưa về phân vị OOF trên train (không cộng xác suất thô), gộp `r = (pP + pG + pB) / 3`, chốt nhãn theo ngưỡng Youden ước lượng trên train.

**Nhánh giải thích.** Gói bằng chứng (z, SHAP, pha Choi, chất lượng, hội tụ / mâu thuẫn, mã `[E#]`) → Board draft → Critic (rà luật, đối chứng, phát biểu quá mức; pass / revise) → Board final (tối đa một lượt sửa, giữ nhãn) → Reporter v7 viết báo cáo có câu dẫn `[E#]` (schema → retry → fallback).

**Ranh giới an toàn.** WISC chỉ là ngữ cảnh diễn giải, không là đặc trưng dự đoán; lời văn của Board / Critic / Reporter không hồi tiếp vào nhãn.

## 4. Kết quả chẩn đoán

### Rojas: 50 trẻ, 8 seed

| ID | Cấu hình | AUC [KTC 95%] | Acc | F1 | Δ AUC so Full MAS [KTC cặp] |
|---|---|---|---|---|---|
| 1 | **Full MAS** · 3 agent + Board | **0,920** [0,843; 0,979] | **0,845** | **0,857** | — |
| 2 | Chỉ Pupil (Choi) | 0,881 [0,800; 0,948] | 0,785 | 0,819 | −0,038 [−0,110; +0,024] |
| 3 | Chỉ Gaze (Lévy) | 0,768 [0,624; 0,886] | 0,738 | 0,754 | −0,154 [−0,269; −0,054] |
| 4 | Chỉ Hành vi | 0,822 [0,701; 0,926] | 0,742 | 0,746 | −0,099 [−0,181; −0,029] |
| 5 | LR gộp · không MAS | 0,806 [0,692; 0,911] | 0,745 | 0,735 | −0,114 [−0,204; −0,031] |
| 6 | RF gộp · không MAS | 0,816 [0,690; 0,931] | 0,760 | 0,746 | −0,104 [−0,194; −0,024] |
| 7 | Đối chứng: chỉ tuổi / chất lượng tín hiệu | 0,698 / 0,331 | 0,650 / 0,518 | 0,715 / 0,678 | −0,224 / −0,589 |

### Rojas: đối chiếu số công bố

| Phương pháp | Kênh | Acc | AUC |
|---|---|---|---|
| Das & Khanna (2021), đặc trưng + SVM | Pupil | 0,762 | 0,856 |
| Vimalajeewa et al. (2022), wavelet + SVM | Pupil | 0,843 | — |
| Choi et al. (2023), DL impute + BiLSTM | Pupil | 0,786 | 0,863 |
| Papanikolaou et al. (2024), Lévy + LR | Gaze | 0,765 | — |
| Sharma et al. (2025), CLAGNet | Pupil + task | 0,867 | 0,915 |
| Sharma et al. (2025), CLAGNet + RT | Pupil + hành vi | 0,889 | 0,908 |
| Nikulchev et al. (2026), AFC · pilot nội mẫu | Pupil | 0,670 | 0,788 |
| **Full MAS · 8 seed** | Ba kênh | **0,845** | **0,920** |

Các bài khác fold / giao thức, nên bảng này chỉ để đối chiếu, không phải so sánh trực tiếp.

### M2 (WM, 90 người): cùng giao thức với các baseline

| Phương pháp | Acc | F1 | AUC [KTC 95%] |
|---|---|---|---|
| Logistic Regression phẳng | 0,604 | 0,574 | 0,645 [0,508; 0,767] |
| Random Forest phẳng | 0,552 | 0,521 | 0,543 [0,421; 0,659] |
| SVM–RBF phẳng | 0,585 | 0,480 | 0,547 [0,410; 0,679] |
| Histogram Gradient Boosting | 0,563 | 0,531 | 0,589 [0,476; 0,702] |
| Choi (mạng đồng tử) | 0,604 | 0,518 | 0,654 [0,529; 0,779] |
| RT trung vị | 0,567 | 0,441 | 0,618 [0,486; 0,747] |
| **Full MAS** · ba Specialist + Board | **0,659** | **0,599** | **0,689** [0,567; 0,800] |

## 5. Đánh giá giải thích

### Ba Gate

| Gate | Câu hỏi | Cách chấm |
|---|---|---|
| 1 · Fact | Nhận định có đúng với dữ liệu nguồn không? | Tách từng nhận định rồi đối chiếu với gói bằng chứng: S khớp, NS không khớp, UK không kiểm được. Điểm = S / (S + NS + UK). |
| 2 · Faith | Bằng chứng được dẫn có thật sự ảnh hưởng điểm dự đoán không? | ERASER: thay đặc trưng được dẫn bằng trung vị nhóm chứng của fold train. Comprehensiveness (bỏ) và Sufficiency (chỉ giữ), so với chọn ngẫu nhiên cùng cỡ (100 lần). |
| 3 · Cover | Báo cáo có nói hết các bằng chứng không? | Evidence Coverage theo từng mục: A = được dẫn mã `[E#]`; X = được dẫn và nêu đúng số riêng của mục. |

Mã đánh giá đóng băng; không đặt ngưỡng PASS / FAIL.

### Kết quả: run Nemotron 120B trên 3 trẻ Rojas (#3, #18, #30)

| Gate | Phép đo | Kết quả |
|---|---|---|
| 1 · Fact | Factuality | 49 S · 1 NS · 3 UK → 0,925 |
| 2 · Faith | Comprehensiveness ↑ | 0,208 (ngẫu nhiên 0,100), Wilcoxon p = 0,25 |
| | Sufficiency ↓ | 0,063 (ngẫu nhiên 0,122), Wilcoxon p = 0,25 |
| 3 · Cover | Pupil (21 mục) / Gaze (12 mục) / Hành vi (11 mục) | A 1,000 · X 1,000 / A 1,000 · X 1,000 / A 1,000 · X 0,933 |

Với n = 3, p không thể nhỏ hơn 0,25; đây là số phát triển, không có ý nghĩa thống kê.

### Virtual Product

Mỗi câu về mắt / đồng tử trong báo cáo (nguyên văn, mã `[E#]`) được ánh xạ tới một số đo cố định và một chỗ trên hình vẽ lại từ dữ liệu gốc (bảng ô chấm + đường đi mắt 1 kHz, đồ thị đồng tử), đặt cạnh một trẻ đối chứng gần trung vị. Trial minh hoạ chọn trước theo quy tắc "điển hình", không đọc báo cáo.

| Trẻ | Hệ kết luận | Nhãn thật | Mắt | Đồng tử |
|---|---|---|---|---|
| #3 | High risk | ADHD (đúng) | 8/8 khớp | 8/8 khớp |
| #18 | Low risk | ADHD (sai) | 8/8 khớp | 6/6 khớp |
| #30 | Low risk | Đối chứng (đúng) | 9/9 khớp | 9/9 khớp |

## 6. Giới hạn và việc tiếp theo

- Giải thích và ba Gate mới chạy một lượt Nemotron 120B trên 3 trẻ; chưa Gate nào được xác thực trong miền.
- M2 được chọn sau khi thấy số, không độc lập; chỉ dùng nội bộ (OSF không có license).
- Ba ca Virtual Product chọn sẵn, không phải kiểm định ngẫu nhiên.
- Việc tiếp: reviewer độc lập cho Gate 1 v2; Gate 2 với độ nhạy năm chính sách và can thiệp theo pha Choi; Importance-weighted Coverage ngoài kênh Behavioral; dữ liệu ngoài phù hợp.
- Không dùng các số phát triển này như bằng chứng triển khai chẩn đoán độc lập.

## 7. Cấu trúc mã

```
core/       đọc Pupil_dataset.mat (MATLAB v7.3 + MCOS), mốc trial, tiền xử lý đồng tử / gaze,
            đặc trưng cấp trial và cấp phiên, đặc trưng Lévy (lit_features.py), chuỗi đồng tử cho Choi
agents/     schemas (Pydantic), llm (client + cache), specialist, board, critic, reporter,
            claim_check, decision_check, workflow (LangGraph)
scripts/    trích đặc trưng, đánh giá, chạy Reporter v7 và Gate 1–3 (*_oneb_full_v7*),
            Virtual Product (build_case_*, slide_case_*), các thí nghiệm exp_*
tests/      test cho báo cáo hình và gaze của Full MAS
external_hbn/, kaggle/   thí nghiệm HBN và huấn luyện mạng Choi trên Kaggle GPU
docs/       tài liệu pipeline cũ
```

## 8. Cài đặt và chạy

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python scripts/extract_features.py --mat ../dataset/Pupil_dataset.mat
.venv/bin/python scripts/evaluate_system.py --no-llm    # toàn hệ, không gọi LLM
.venv/bin/python scripts/run_assessment.py --limit 3    # sinh báo cáo đầy đủ (cần khoá LLM trong .env)
```

Mạng Choi của Pupil agent huấn luyện trên Kaggle GPU, xem [`kaggle/README.md`](kaggle/README.md). Khoá API đặt trong `.env` (không commit).
