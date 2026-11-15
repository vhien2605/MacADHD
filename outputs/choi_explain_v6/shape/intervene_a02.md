# Can thiệp lên đầu vào mạng Choi (giữ mức trung bình pha, a = 0.2 z, wiggle = phần dư ×1,5 / ×0,5)

Δ = xác suất ADHD sau sửa − trước sửa, trung bình theo trial rồi theo trẻ (50 trẻ, model ngoài fold seed 40). '+' = tăng đặc trưng, '−' = giảm. Chiều dự đoán lấy từ phân tích tương quan (choi_shape_explain.py).

| pha · đặc trưng | chiều dự đoán | Δ(+) | Δ(−) | Δ(+) − Δ(−) [CI 95 % bootstrap trẻ] | trẻ đúng chiều |
|---|---|---|---|---|---|
| encoding · wiggle | + | +0.075 | -0.043 | +0.118 [+0.106, +0.129] | 100% |
| distractor · rise | + | +0.012 | +0.003 | +0.008 [+0.002, +0.015] | 60% |
| wait · rise | + | +0.043 | -0.027 | +0.071 [+0.062, +0.079] | 100% |
| probe · wiggle | − | +0.041 | +0.026 | +0.015 [+0.005, +0.026] | 34% |
| feedback · rise | + | +0.008 | -0.006 | +0.014 [+0.011, +0.017] | 90% |
| probe · level | − | -0.022 | +0.028 | -0.050 [-0.059, -0.041] | 100% |

'trẻ đúng chiều' = tỉ lệ trẻ mà hiệu Δ(+) − Δ(−) cùng dấu với chiều dự đoán.

