# E2 — Khảo sát tham số Gamma, DoG và Spatial LBP

- **Motivation/Background**: Cần kiểm tra độ nhạy tham số của pipeline FER.
- **Purpose**: So sánh từng yếu tố trên validation, giữ cố định SVM và split.
- **Overview Pipeline**: Split phát triển → trích đặc trưng từng cấu hình → fit SVM riêng → validation → ảnh trung gian.
- **Detailed Plan**: Giao thức, bảng kết quả, chỉ số theo tầng và giới hạn.
- **References**: [Giao thức và môi trường](protocol.json), [split và hash ảnh](split.csv), [dự đoán từng cấu hình](.), [đề cương](../../../DE_TAI_FACEID_EMOTION.md).
- **Created**: 2026-11-25T19:40:12+07:00
- **Last Updated**: 2026-11-25T19:42:14+07:00

> **5W1H**
> - **What**: Accuracy và Macro-F1 validation của 9 cấu hình, mỗi lần thay một yếu tố so với reference.
> - **Why**: Khảo sát tham số trên tập phát triển, không dùng test để chọn cấu hình.
> - **When**: 2026-11-25T19:18:02+07:00 đến 2026-11-25T19:40:12+07:00; seed 42.
> - **Where**: CPU local; kết quả và ảnh trung gian nằm cùng báo cáo.
> - **Who**: Script E2 của dự án FER, phục vụ BTL.
> - **How**: Mẫu phân tầng theo lớp từ thư mục train; split 80/20 cố định, bỏ file trùng byte trước split; fit SVM riêng, không dùng hai model đã fit toàn train.

Dữ liệu: **2800 train / 700 validation**. Khảo sát trên tập con: **True**. Loại 1275 file trùng byte hoặc trùng byte nhưng nhãn mâu thuẫn, xem [excluded.csv](excluded.csv). Không đọc thư mục test.

Reference: Gamma=0.2, DoG=(1,4), uniform LBP P=8/R=1, grid 8×8, L1 toàn vector. SVM RBF C=10, gamma=scale, class_weight=balanced ở mọi lượt. Gamma khảo sát 0.1/0.2/0.5/1; sigma1 1/1.5/2 với sigma2=4; sigma2 2/4/8 với sigma1=1; LBP (8,1)/(16,2). Reference được dùng chung cho các đường khảo sát.

Accuracy = số dự đoán đúng / tổng ảnh validation. Macro-F1 = trung bình F1 đủ bảy lớp, zero_division=0. Thời gian fit chỉ gồm SVC.fit trên CPU, không gồm trích đặc trưng hoặc dự đoán.

| Cấu hình | Số đặc trưng | Accuracy | Macro-F1 | Fit (s) |
| :--- | ---: | ---: | ---: | ---: |
| reference | 3776 | 43.86% | 36.77% | 44.76 |
| gamma_0.1 | 3776 | 43.71% | 36.49% | 44.63 |
| gamma_0.5 | 3776 | 45.00% | 37.74% | 42.81 |
| gamma_1 | 3776 | 43.43% | 36.09% | 54.84 |
| sigma1_1.5 | 3776 | 44.43% | 37.02% | 43.17 |
| sigma1_2 | 3776 | 44.29% | 36.36% | 45.46 |
| sigma2_2 | 3776 | 43.00% | 33.37% | 44.62 |
| sigma2_8 | 3776 | 44.86% | 36.46% | 43.63 |
| lbp16_r2 | 15552 | 42.29% | 35.20% | 603.72 |

![So sánh tham số](parameter_metrics.png)

Cấu hình có Macro-F1 validation cao nhất trong các lượt đã thử: **gamma_0.5**. Không ghép các giá trị thắng từng nhóm để tuyên bố tối ưu tổ hợp; chưa đo độ biến thiên qua nhiều seed và chưa thay model chạy ứng dụng.

## Nhận xét theo từng yếu tố

- **gamma**: tốt nhất trong nhóm là `gamma_0.5`, Macro-F1 37.74%, chênh +0.97 điểm phần trăm so với reference. Đây là quan sát trên cùng một split, chưa có kiểm định ý nghĩa thống kê.
- **sigma1**: tốt nhất trong nhóm là `sigma1_1.5`, Macro-F1 37.02%, chênh +0.25 điểm phần trăm so với reference. Đây là quan sát trên cùng một split, chưa có kiểm định ý nghĩa thống kê.
- **sigma2**: tốt nhất trong nhóm là `reference`, Macro-F1 36.77%, chênh +0.00 điểm phần trăm so với reference. Đây là quan sát trên cùng một split, chưa có kiểm định ý nghĩa thống kê.
- **lbp**: tốt nhất trong nhóm là `reference`, Macro-F1 36.77%, chênh +0.00 điểm phần trăm so với reference. Đây là quan sát trên cùng một split, chưa có kiểm định ý nghĩa thống kê.

## Phân bố lớp trong split phát triển

Số lượng lấy từ split cố định, dùng chung cho mọi cấu hình. Lớp ít mẫu có thể khiến Macro-F1 dao động lớn.

| Nhãn | Train | Validation |
| :--- | ---: | ---: |
| neutral | 497 | 124 |
| happiness | 723 | 181 |
| sadness | 482 | 120 |
| surprise | 272 | 68 |
| anger | 391 | 98 |
| disgust | 38 | 10 |
| fear | 397 | 99 |

## Ảnh trung gian

Dùng cùng ảnh validation `angry/Training_11185740.jpg`, chọn theo thứ tự tên file trước khi xem dự đoán. DoG hiển thị thang đối xứng quanh 0, tự co giãn theo max tuyệt đối của từng ảnh nên không so sánh biên độ giữa các hình bằng màu. LBP là chỉ số bin, không phải cường độ sáng. Màu giữa hai cấu hình LBP có số bin khác nhau không so sánh trực tiếp.

### reference

![Các bước reference](intermediate_reference.png)

### gamma_0.1

![Các bước gamma_0.1](intermediate_gamma_0.1.png)

### gamma_0.5

![Các bước gamma_0.5](intermediate_gamma_0.5.png)

### gamma_1

![Các bước gamma_1](intermediate_gamma_1.png)

### sigma1_1.5

![Các bước sigma1_1.5](intermediate_sigma1_1.5.png)

### sigma1_2

![Các bước sigma1_2](intermediate_sigma1_2.png)

### sigma2_2

![Các bước sigma2_2](intermediate_sigma2_2.png)

### sigma2_8

![Các bước sigma2_8](intermediate_sigma2_8.png)

### lbp16_r2

![Các bước lbp16_r2](intermediate_lbp16_r2.png)

## Validation theo tầng E1

Dùng đúng chỉ báo và ngưỡng E1 trên ảnh xám trước chuẩn hóa. Tầng nhỏ/thiếu lớp không đủ để kết luận; đây vẫn là validation, không so ngang với chỉ số test của E1.

| Tầng validation | Số ảnh | Số lớp có mẫu |
| :--- | ---: | ---: |
| C1 | 6 | 3 |
| C2 | 297 | 7 |
| C3 | 397 | 7 |

| Cấu hình | Tầng | Số ảnh | Accuracy | Macro-F1 |
| :--- | :--- | ---: | ---: | ---: |
| reference | C1 | 6 | 66.67% | 33.33% |
| reference | C2 | 297 | 42.76% | 31.97% |
| reference | C3 | 397 | 44.33% | 40.78% |
| gamma_0.1 | C1 | 6 | 66.67% | 33.33% |
| gamma_0.1 | C2 | 297 | 43.10% | 32.66% |
| gamma_0.1 | C3 | 397 | 43.83% | 40.11% |
| gamma_0.5 | C1 | 6 | 66.67% | 33.33% |
| gamma_0.5 | C2 | 297 | 44.44% | 33.56% |
| gamma_0.5 | C3 | 397 | 45.09% | 41.59% |
| gamma_1 | C1 | 6 | 66.67% | 33.33% |
| gamma_1 | C2 | 297 | 45.45% | 34.64% |
| gamma_1 | C3 | 397 | 41.56% | 37.90% |
| sigma1_1.5 | C1 | 6 | 66.67% | 33.33% |
| sigma1_1.5 | C2 | 297 | 43.77% | 33.04% |
| sigma1_1.5 | C3 | 397 | 44.58% | 40.60% |
| sigma1_2 | C1 | 6 | 66.67% | 33.33% |
| sigma1_2 | C2 | 297 | 46.13% | 34.39% |
| sigma1_2 | C3 | 397 | 42.57% | 38.38% |
| sigma2_2 | C1 | 6 | 50.00% | 23.81% |
| sigma2_2 | C2 | 297 | 43.10% | 33.31% |
| sigma2_2 | C3 | 397 | 42.82% | 33.44% |
| sigma2_8 | C1 | 6 | 66.67% | 33.33% |
| sigma2_8 | C2 | 297 | 43.43% | 31.90% |
| sigma2_8 | C3 | 397 | 45.59% | 40.87% |
| lbp16_r2 | C1 | 6 | 66.67% | 33.33% |
| lbp16_r2 | C2 | 297 | 42.76% | 31.15% |
| lbp16_r2 | C3 | 397 | 41.56% | 38.50% |

## Giới hạn và bước tiếp theo

- Lượt local mặc định chỉ là khảo sát tập con 3.500 ảnh; có thể chạy toàn bộ dữ liệu phát triển bằng `--max-samples 0`, sẽ cần train lại cả 9 cấu hình.
- Không có subject ID nên không bảo đảm tách người giữa train và validation. Chỉ loại được file giống hệt byte, không phát hiện ảnh gần trùng hoặc ảnh cùng người.
- P=16/R=2 có 15.552 đặc trưng so với 3.776 của P=8/R=1; kết quả còn phản ánh kích thước biểu diễn và gamma=scale tự tính theo dữ liệu fit.
- Kết quả một split và một lượt chọn tham số có thể lạc quan; không coi là độ chính xác tổng quát hóa cuối cùng.
- C1/C2/C3 là chỉ báo gần đúng, chưa có nhãn ánh sáng hoặc kiểm soát tóc/nền/góc mặt.
- Có checkpoint sau từng cấu hình. Nếu ngắt giữa SVC.fit, chỉ cấu hình đang chạy phải làm lại; các cấu hình đã hoàn tất được kiểm tra và dùng lại với `--resume`.

[CSV chỉ số](metrics.csv) · [Tóm tắt](summary.json)
