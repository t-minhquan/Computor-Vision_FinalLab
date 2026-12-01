# Phân tích lỗi ảnh thật — hai model triển khai

Ngày 02/12/2026. Dùng đúng [summary.json](summary.json), [preparation.csv](preparation.csv), [LBP](predictions_lbp.csv), [HOG](predictions_hog.csv) của lượt v2. Không train hoặc thay đổi dự đoán sau khi xem ảnh.

## 1. Kết quả chính và cách đọc

| Nội dung | Giá trị |
|---|---:|
| File đầu vào | 90 |
| File unique được đánh giá | 89 |
| Haar trả đúng một box | 67 |
| Haar không trả box | 11 |
| Haar trả hai box | 10 |
| Haar trả ba box | 1 |
| LBP đúng / toàn bộ | 27/89 = 30,34% |
| HOG đúng / toàn bộ | 22/89 = 24,72% |
| LBP đúng / ảnh được Haar chấp nhận | 27/67 = 40,30% |
| HOG đúng / ảnh được Haar chấp nhận | 22/67 = 32,84% |

**67 là số ảnh được detector chấp nhận, không phải 67 ROI đã được xác minh đúng.** Đã nhìn thấy một ROI sai ở mục 3. Không gọi 75,28% là recall phát hiện mặt vì chưa có bounding box ground truth cho toàn bộ ảnh.

Trong 67 ảnh được chấp nhận, LBP sai 40 ảnh. 36/40 ca sai đó được dự đoán neutral. Trong cả 89 ảnh, LBP trả neutral 47 lần. Trên bộ này, hiện tượng chủ đạo là dồn neutral, không phải dồn sadness.

## 2. Thống kê theo nhóm mã người

Mã Pxx lấy từ tên file, không suy ra hoặc xác minh danh tính qua ảnh.

| Mã | N unique | Lỗi do Haar không trả đúng một box | LBP đúng / toàn bộ |
|---|---:|---:|---:|
| P01 | 29 | 14 | 3/29 |
| P02 | 30 | 8 | 9/30 |
| P03 | 30 | 0 | 15/30 |

Sự khác biệt giữa các nhóm có thể liên quan thiết bị, khung hình, pose, biểu cảm và ánh sáng. Chưa tách được từng nguyên nhân nên không diễn giải thành chất lượng theo đặc điểm cá nhân hoặc nhân quả ánh sáng.

## 3. Các ca đã xem trực quan

Đã xem một montage gồm 15 ảnh: mỗi điều kiện có ba ca lỗi phát hiện và hai ca phân loại sai, chọn theo thứ tự tên file. Ảnh chuẩn bị bằng EXIF/resize như lượt đánh giá; khung của các ca được chấp nhận lấy từ preparation.csv. Montage riêng nằm trong `.tmp`, không chép ảnh cá nhân vào thư mục báo cáo.

| File gốc | Điều đã đo/nhìn thấy | Diễn giải có giới hạn |
|---|---|---|
| `side_light/P01_anger_02.JPG` | Box `[532, 890, 314, 314]` trên bản chuẩn bị chỉ bao vùng mũi–miệng, thiếu mắt; LBP neutral, HOG anger | Xác nhận được một lỗi định vị dù detector trả một box. HOG trùng nhãn ở đây không chứng minh ROI đúng |
| `even_light/P01_anger_01.JPG` | Box `[282, 658, 872, 872]` bao mặt trong ảnh xem; cả hai trả neutral thay nhãn anger | Lỗi phân loại vẫn xuất hiện khi ROI có vẻ hợp lý. Chưa xác minh độc lập nhãn biểu cảm |
| `even_light/P01_disgust_01.JPG` | Trong ảnh xem có một khuôn mặt chính rõ; Haar trả hai ứng viên nên pipeline từ chối | Detector có ứng viên thừa; chưa gán ground-truth box cho từng ứng viên |
| `side_light/P01_happiness_01.JPG` | Haar trả hai ứng viên nên không có dự đoán biểu cảm | Không tính đây là lỗi SVM hoặc tự chọn một box để làm đẹp chỉ số |
| `backlight/P01_anger_01.JPG` | Đèn sáng ở phía sau, mặt tối hơn; Haar trả 0 box | Một ca phù hợp giả thuyết khó do ngược sáng, nhưng chưa cô lập ánh sáng khỏi pose/khung hình |
| `backlight/P02_disgust_1.jpg` | ROI bao mặt trong ảnh xem; LBP anger, HOG neutral, nhãn file disgust | Hai bộ phân loại đều không khớp nhãn, chưa quy lỗi cho một bước xử lý cụ thể |

Tọa độ thuộc ảnh đã xoay theo EXIF và thu nhỏ, không phải trực tiếp tọa độ của file gốc chưa xoay. Không đổi nhãn ảnh dựa trên dự đoán hoặc quan sát tùy ý sau khi chấm điểm.

## 4. Thứ tự cải thiện hợp lý

1. **Xác minh ROI trước.** Rà soát đủ 89 ảnh, ghi bounding box mặt đúng và trạng thái phát hiện độc lập với nhãn dự đoán. Phân biệt bỏ sót, ứng viên thừa và định vị sai. Hiện mới rà 15 ảnh minh họa, chưa có bộ annotation đầy đủ.
2. **Đánh giá lại riêng bộ phân loại trên cùng ROI đã xác minh.** Giữ model đóng băng; công bố đây là thí nghiệm có crop được kiểm tra, không thay kết quả end-to-end gốc. Không chọn ROI chỉ vì nó cho nhãn đúng.
3. **Kiểm tra nhãn theo quy trình độc lập.** Nhãn hiện là biểu cảm được yêu cầu trong tên file. Có thể nhờ người gán nhãn khác rà mức rõ ràng; giữ lịch sử nhãn và không sửa dựa vào output model.
4. **Sau đó mới đặt giả thuyết cải tiến cụ thể:** đổi detector/căn chỉnh ROI, hoặc thử thay đổi biểu diễn trên dữ liệu phát triển. Không thêm luật cấm neutral/sadness hoặc đổi tham số inference riêng khi vẫn dùng weights cũ.
5. Nếu dùng bộ ảnh này để điều chỉnh phương pháp, cần thêm người/phiên hoặc tập mới để kiểm chứng sau điều chỉnh. Không gọi 89 ảnh đã xem là holdout mới chưa quan sát.

Không thay detector, cắt lại dữ liệu hoặc train thêm trong lượt phân tích này. Bằng chứng hiện có cho thấy cả đầu vào ROI và phân loại đều cần xem xét; chưa chứng minh thay một tham số E2 sẽ giải quyết được chúng.
