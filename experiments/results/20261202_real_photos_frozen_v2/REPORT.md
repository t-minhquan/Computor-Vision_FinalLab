# Bổ sung ảnh thật cho nghiên cứu FER

Đánh giá hai model đóng băng; không train, không chọn tham số và không thay E2 cũ.

Đầu vào: 90 ảnh; đánh giá 89 ảnh unique; loại 1 bản trùng SHA-256.

| Model | Điều kiện | N | Tìm thấy đúng một mặt | Accuracy toàn hệ thống | Macro F1 (7 lớp) |
|---|---|---:|---:|---:|---:|
| lbp | all | 89 | 75.28% | 30.34% | 26.58% |
| lbp | even_light | 29 | 86.21% | 41.38% | 39.25% |
| lbp | side_light | 30 | 83.33% | 30.00% | 20.91% |
| lbp | backlight | 30 | 56.67% | 20.00% | 16.95% |
| hog | all | 89 | 75.28% | 24.72% | 21.91% |
| hog | even_light | 29 | 86.21% | 34.48% | 29.59% |
| hog | side_light | 30 | 83.33% | 26.67% | 21.43% |
| hog | backlight | 30 | 56.67% | 13.33% | 13.61% |

## Giao thức và giới hạn

Xem [phân tích lỗi và các ca đã kiểm tra trực quan](ERROR_ANALYSIS.md). Tỷ lệ “tìm thấy đúng một mặt” ở bảng là tỷ lệ Haar trả đúng một box; chưa xác minh mọi box đúng vị trí, không phải recall detector. Đã xác nhận một ca crop chỉ chứa mũi–miệng.

- EXIF được áp dụng trước detector; ảnh gốc không bị sửa. Không dùng toàn ảnh khi Haar thất bại.
- Hai model dùng cùng ROI; lỗi xử lý tính sai/false negative trong chỉ số toàn hệ thống.
- JSON báo thêm kết quả có điều kiện trên các ảnh tìm được mặt; không đánh đồng với toàn hệ thống.
- Điều kiện sáng và nhãn biểu cảm lấy từ folder/tên file, chưa xác minh độc lập.
- Chỉ vài người, một bộ thu thập nhỏ; điều kiện còn có thể khác pose, thiết bị, biểu cảm.
- Không suy ra quan hệ nhân quả ánh sáng hoặc khả năng tổng quát cho mọi người.
- Macro F1 luôn tính đủ 7 lớp; xem support khi tập con thiếu lớp.
- Xem manifest.csv cho bản trùng/chuẩn hóa subject; preparation.csv cho lỗi và tọa độ mặt.
- Không xuất bản sao ảnh cá nhân vào thư mục báo cáo; không tự gán đây là test chưa từng quan sát.
- Source/model hash và môi trường nằm trong protocol.json; không so trực tiếp với E2 validation FER2013.
