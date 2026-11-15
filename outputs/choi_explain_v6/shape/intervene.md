# Can thiệp lên đầu vào mạng Choi (giữ mức trung bình pha, a = 0,5 z)

Δ = xác suất ADHD sau sửa − trước sửa, trung bình theo trial rồi theo trẻ (50 trẻ, model ngoài fold seed 40). '+' = tăng đặc trưng, '−' = giảm. Chiều dự đoán lấy từ phân tích tương quan (choi_shape_explain.py).

| pha · đặc trưng | chiều dự đoán | Δ(+) | Δ(−) | Δ(+) − Δ(−) [CI 95 % bootstrap trẻ] | trẻ đúng chiều |
|---|---|---|---|---|---|
| encoding · wiggle | + | +0.237 | -0.043 | +0.280 [+0.251, +0.310] | 100% |
| distractor · rise | + | +0.042 | +0.020 | +0.022 [+0.010, +0.034] | 76% |
| wait · rise | + | +0.098 | -0.032 | +0.131 [+0.115, +0.145] | 100% |
| probe · wiggle | − | +0.013 | +0.026 | -0.013 [-0.031, +0.005] | 68% |
| feedback · rise | + | +0.022 | -0.011 | +0.034 [+0.027, +0.040] | 90% |
| probe · level | − | -0.042 | +0.072 | -0.114 [-0.132, -0.096] | 100% |

'trẻ đúng chiều' = tỉ lệ trẻ mà hiệu Δ(+) − Δ(−) cùng dấu với chiều dự đoán.

