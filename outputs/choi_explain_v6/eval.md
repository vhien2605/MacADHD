# Giải thích Choi theo pha — trẻ mạng chưa thấy (seed 40, 50 trẻ, 5 model)

Mốc chính: trial Ctrl thật của tập train cùng tải (K mốc). Φ trên xác suất ADHD.

## Tái lập điểm (model train lại vs điểm đang dùng trong hệ)

- tương quan 0.998; |chênh| trung vị 0.011, lớn nhất 0.036; cùng phía 0,5: 98%

## Độ trung thực

- cộng đúng: |sai số| lớn nhất 1.2e-07
- độ nhạy theo mốc (hai bộ K trial Ctrl rút độc lập): trung vị 1.00 [p10 0.94, p90 1.00]
- so với mốc mask (câu hỏi khác — thông tin riêng của pha): trung vị 0.09 [p10 -0.44, p90 0.66]
- deletion: tương quan Φ↔Δ trung vị 0.95 [p10 0.77, p90 0.99]; |Δ| pha đầu / các pha còn lại trung vị 1.22 [p10 0.17, p90 3.05]; cùng dấu trên pha đáng kể 55%
- tách đôi trial: trung vị 0.94 [p10 0.66, p90 1.00]
- logit ↔ xác suất: trung vị 1.00 [p10 0.94, p90 1.00]
- mạng ngẫu nhiên ↔ mạng thật (phải thấp): trung vị -0.11 [p10 -0.55, p90 0.60]
- E1↔E2 (pha đầu: chiều đóng góp khớp chiều tín hiệu so với Ctrl/ADHD của tập train): 62%
- **qua cổng (độ nhạy mốc ≥ 0.6 và tách đôi ≥ 0.6): 48/50 trẻ**

## Mạng nhìn vào pha nào

| | encoding | delay | distractor | wait | probe | feedback |
|---|---|---|---|---|---|---|
| Φ Ctrl | +0.053 | +0.017 | +0.005 | +0.010 | +0.026 | +0.024 |
| Φ off-ADHD | +0.116 | +0.040 | +0.018 | +0.018 | +0.065 | +0.094 |
| Φ/giây Ctrl | +0.016 | +0.028 | +0.010 | +0.020 | +0.016 | +0.016 |
| Φ/giây off-ADHD | +0.035 | +0.067 | +0.035 | +0.036 | +0.041 | +0.063 |
| AUC tách nhóm | 0.79 | 0.69 | 0.66 | 0.60 | 0.74 | 0.83 |

Pha đứng đầu: encoding 31, feedback 15, probe 4
Tỉ trọng pha đầu trong Σ|Φ|: trung vị 0.36 [p10 0.30, p90 0.47]

