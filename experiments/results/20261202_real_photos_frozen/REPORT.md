# Bổ sung ảnh thật cho nghiên cứu FER

Đánh giá hai model đóng băng; không train, không chọn tham số và không thay E2 cũ.

Đầu vào: 90 ảnh; đánh giá 89 ảnh unique; loại 1 bản trùng SHA-256.

| Model | Điều kiện | N | Tìm thấy đúng một mặt | Accuracy toàn hệ thống | Macro F1 (7 lớp) |
|---|---|---:|---:|---:|---:|
| lbp | all | 89 | 50.56% | 20.22% | 17.91% |
| lbp | even_light | 29 | 62.07% | 24.14% | 20.00% |
| lbp | side_light | 30 | 56.67% | 20.00% | 16.67% |
| lbp | backlight | 30 | 33.33% | 16.67% | 17.10% |
| hog | all | 89 | 50.56% | 15.73% | 15.88% |
| hog | even_light | 29 | 62.07% | 20.69% | 17.86% |
| hog | side_light | 30 | 56.67% | 16.67% | 16.67% |
| hog | backlight | 30 | 33.33% | 10.00% | 10.43% |

## Giao thức và giới hạn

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
