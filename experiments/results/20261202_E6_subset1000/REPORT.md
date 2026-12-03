# E6 — Ba biến đổi ánh sáng tổng hợp trên FER2013

Mỗi model được đánh giá trên cùng 1000 ảnh × 4 trạng thái. Không train lại; không thay E1–E4 hoặc ảnh thật.

Lấy mẫu phân tầng 1.000/7.178 ảnh test, seed 42; đây là tập con bổ sung, không phải đánh giá toàn bộ test. Phân bố lớp: anger 133, disgust 15, fear 143, happiness 247, neutral 172, sadness 174, surprise 116. Hoàn tất ngày 02/12/2026 với 8.000 dự đoán, không có lỗi xử lý. Dự đoán original của cả hai model đều khớp benchmark cũ trên cùng 1.000 ảnh.

| Model | Trạng thái | N | Lỗi | Accuracy | Macro F1 | Δ F1 so ảnh gốc (điểm %) |
|---|---|---:|---:|---:|---:|---:|
| lbp | original | 1000 | 0 | 57.00% | 57.55% | +0.00 |
| lbp | uniform_dim | 1000 | 0 | 56.40% | 56.94% | -0.61 |
| lbp | soft_side_light | 1000 | 0 | 57.00% | 57.79% | +0.23 |
| lbp | backlight_proxy | 1000 | 0 | 55.80% | 56.94% | -0.61 |
| hog | original | 1000 | 0 | 60.30% | 60.92% | +0.00 |
| hog | uniform_dim | 1000 | 0 | 60.30% | 61.25% | +0.33 |
| hog | soft_side_light | 1000 | 0 | 57.40% | 59.05% | -1.87 |
| hog | backlight_proxy | 1000 | 0 | 54.20% | 53.25% | -7.67 |

![So sánh chỉ số](lighting_metrics.png)

![Ví dụ cố định: ảnh đầu tiên theo tên file của từng lớp](lighting_examples.png)

## Giao thức

- Công thức, thời gian, model/source/dataset hash và môi trường: [protocol.json](protocol.json).
- Chỉ số tính từ toàn bộ dự đoán đã ghép, không trung bình điểm các chunk.
- Các ảnh đọc lỗi tính sai trong accuracy và false negative của lớp thật.
- Ảnh đã cắt mặt được đưa về xám 128×128; không dùng Haar. Hai model dùng cùng biến đổi.
- Backlight proxy chỉ là nhiễu cường độ nhân tạo; không phải mô phỏng vật lý ngược sáng.
- Ảnh gốc không được xác nhận là sáng đều; tên original chỉ nghĩa không thêm biến đổi.
- Hệ số chốt trước khi đo; không suy ra lux hoặc chỉnh tham số để tăng điểm test.
- FER2013 test đã được xem trước; đây là đánh giá bổ sung, không phải holdout mới.
- Không dùng kết quả này để tuyên bố ba điều kiện ánh sáng thật đã được kiểm chứng trên FER2013.
- Không sửa ngược báo cáo cũ: thời gian của lượt đo mới được ghi riêng.

## Nhận xét

- HOG có điểm cao hơn LBP trên original, uniform_dim và soft_side_light; LBP cao hơn trên backlight_proxy của mẫu này.
- Với backlight_proxy, Macro F1 giảm 7,67 điểm phần trăm ở HOG và 0,61 điểm phần trăm ở LBP so với original. Chưa tách riêng tác dụng chuẩn hóa ánh sáng khỏi đặc trưng và bộ phân loại.
- Có chỉ số giữ nguyên/nhích lên sau biến đổi; không khẳng định mọi mức suy giảm đều làm mọi chỉ số giảm, hoặc mức tăng nhỏ có ý nghĩa thống kê.
- Có 15 ảnh disgust; đây là một mẫu/seed, chưa có kiểm định hoặc lặp nhiều mẫu. Không suy rộng sang ngược sáng thật.
