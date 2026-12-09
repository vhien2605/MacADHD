# Hình dạng đường cong và đóng góp Shapley theo pha (mạng Choi, seed 40, 50 trẻ ngoài fold)

7128 trial, 50 trẻ. Đặc trưng tính trên đầu vào của mạng (z theo trial). Φ = đóng góp Shapley vào xác suất ADHD, mốc trial Ctrl thật (v6).

## A. Giữa trẻ: Spearman(đặc trưng trung vị, Φ pha) — 50 trẻ, q = FDR trên 30 phép thử

| pha | level | slope | peak_lat | rise | wiggle |
|---|---|---|---|---|---|
| encoding | +0.02 | -0.22 | -0.29 | -0.19 | +0.22 |
| delay | -0.03 | +0.43* | +0.13 | +0.38* | -0.19 |
| distractor | -0.18 | +0.13 | -0.01 | +0.20 | +0.15 |
| wait | +0.10 | +0.68* | +0.68* | +0.71* | -0.13 |
| probe | -0.79* | -0.55* | -0.03 | -0.58* | -0.34* |
| feedback | +0.36* | +0.41* | +0.54* | +0.70* | -0.26 |

\* q < 0,05

## B. Trong trẻ: φ trial ↔ đặc trưng (đã trừ trung bình của trẻ)

ổn định = CI bootstrap cụm không chứa 0 VÀ cùng dấu ở mốc độc lập, hai nửa trial, tải 3 và tải 6

| pha | level | slope | peak_lat | rise | wiggle |
|---|---|---|---|---|---|
| encoding | +0.08✓ | -0.15✓ | -0.16✓ | -0.12✓ | +0.24✓ |
| delay | +0.26✓ | +0.04 | +0.03 | +0.01 | +0.02 |
| distractor | -0.16✓ | +0.30✓ | +0.20✓ | +0.33✓ | -0.03 |
| wait | +0.18✓ | +0.47✓ | +0.43✓ | +0.52✓ | +0.08✓ |
| probe | -0.42✓ | -0.08✓ | +0.03 | -0.09✓ | -0.16✓ |
| feedback | +0.29✓ | +0.19✓ | +0.20✓ | +0.33✓ | -0.17✓ |

## C. Dự đoán φ (ridge, CV nhóm theo trẻ)

| pha | R² trial: level → +hình dạng | Spearman cấp trẻ: level → +hình dạng | dấu cấp trẻ đúng |
|---|---|---|---|
| encoding | -0.00 → 0.06 | -0.23 → 0.19 | 88% → 88% |
| delay | 0.04 → 0.07 | -0.15 → 0.10 | 88% → 88% |
| distractor | 0.02 → 0.17 | 0.09 → 0.37 | 78% → 78% |
| wait | 0.01 → 0.28 | -0.00 → 0.69 | 76% → 84% |
| probe | 0.19 → 0.26 | 0.79 → 0.81 | 86% → 88% |
| feedback | 0.08 → 0.20 | 0.34 → 0.67 | 80% → 80% |

## D. So với trẻ Ctrl mạng chưa thấy (Φ̃ = Φ − trung vị Φ của các trẻ Ctrl khác)

Mốc Shapley là trial Ctrl của tập train mà mạng đã học (mạng chấm 0,33; trẻ Ctrl chưa thấy 0,45), nên Φ > 0 ở 64–77 % trẻ Ctrl — dấu Φ tuyệt đối không có nghĩa 'giống ADHD hơn trẻ bình thường'. Từ đây dùng dấu Φ̃.

| pha | Φ̃ > 0 | Spearman LOCO cấp trẻ: level → +hình dạng (hoán vị hình dạng, p95) | dấu Φ̃ đúng: level → +hình dạng |
|---|---|---|---|
| encoding | 70% | -0.43 → 0.16 (0.03) | 42% → 60% |
| delay | 64% | -0.10 → 0.13 (-0.06) | 44% → 60% |
| distractor | 62% | 0.07 → 0.37 (0.16) | 54% → 56% |
| wait | 56% | -0.03 → 0.70 (0.13) | 50% → 80% |
| probe | 68% | 0.78 → 0.81 (0.79) | 80% → 82% |
| feedback | 70% | 0.33 → 0.66 (0.23) | 70% → 74% |

Đặc trưng hình dạng chọn cho mỗi pha (ổn định ở B, cùng dấu ở A): encoding → wiggle (+), distractor → rise (+), wait → rise (+), probe → wiggle (−), feedback → rise (+); pha không có: delay

## E. 91 mục 'pupil-pattern model' trong báo cáo

- Theo chiều Φ̃, mức trung bình khớp ở 54/91 mục (báo cáo hiện tại, theo dấu Φ tuyệt đối: 53/91).
- 38 mục báo cáo ghi 'không cho thấy lý do': theo chiều Φ̃ có 3 mục mức trung bình thật ra khớp; còn 35 mục mức trung bình vẫn không giải thích.

**mức trung bình không khớp (theo Φ̃): 37 mục** (32 mục ở pha có đặc trưng hình dạng ổn định)

- dấu Φ̃ đúng, model LOCO: chỉ level 76% · level + hình dạng 81%
- đặc trưng hình dạng chọn trước lệch so với trẻ Ctrl theo đúng chiều Φ̃: 23/32 (72%; xáo Φ̃ giữa trẻ: 57%, p95 69%); trong đó lệch cùng chiều ở cả hai nửa trial: 20

**mức trung bình khớp (theo Φ̃): 54 mục** (52 mục ở pha có đặc trưng hình dạng ổn định)

- dấu Φ̃ đúng, model LOCO: chỉ level 54% · level + hình dạng 80%
- đặc trưng hình dạng chọn trước lệch so với trẻ Ctrl theo đúng chiều Φ̃: 42/52 (81%; xáo Φ̃ giữa trẻ: 60%, p95 69%); trong đó lệch cùng chiều ở cả hai nửa trial: 36

