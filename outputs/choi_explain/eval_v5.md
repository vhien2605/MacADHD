# Giải thích Choi theo pha — trẻ mạng chưa thấy (seed 40, 50 trẻ, 5 model)

## Tái lập điểm (model train lại vs điểm đang dùng trong hệ)

- tương quan 0.998; |chênh| trung vị 0.011, lớn nhất 0.036; cùng phía 0,5: 98%

## Độ trung thực

- cộng đúng: |sai số| lớn nhất 1.8e-07
- mốc ctrl_mean ↔ ctrl_trials (Spearman): trung vị 0.83 [p10 0.36, p90 0.94]
- mốc ctrl_mean ↔ mask (câu hỏi khác): trung vị 0.03 [p10 -0.32, p90 0.71]
- deletion: tương quan Φ↔Δ trung vị 0.99 [p10 0.96, p90 1.00]; |Δ| pha đầu / các pha còn lại trung vị 4.25 [p10 1.72, p90 6.62]; cùng dấu trên pha đáng kể 78%
- tách đôi trial: trung vị 0.94 [p10 0.77, p90 1.00]
- logit ↔ xác suất: trung vị 1.00 [p10 0.94, p90 1.00]
- mạng ngẫu nhiên ↔ mạng thật (phải thấp): trung vị -0.06 [p10 -0.66, p90 0.55]
- **qua cổng (baseline ≥ 0.6 và tách đôi ≥ 0.6): 38/50 trẻ**

## Mạng nhìn vào pha nào (Φ trung bình, mốc = trẻ chứng điển hình)

| nhóm | encoding | delay | distractor | wait | probe | feedback |
|---|---|---|---|---|---|---|
| Ctrl | +0.254 | +0.032 | +0.017 | +0.045 | -0.022 | +0.065 |
| off-ADHD | +0.325 | +0.053 | +0.027 | +0.047 | +0.018 | +0.137 |
| Ctrl / giây | +0.077 | +0.054 | +0.033 | +0.089 | -0.014 | +0.043 |
| off-ADHD / giây | +0.099 | +0.089 | +0.055 | +0.094 | +0.011 | +0.091 |

Pha đứng đầu: encoding 50

