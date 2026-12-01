# E3 — Ablation pipeline nhận diện biểu cảm

- **Motivation/Background**: Cần đo đóng góp của DoG, chuẩn hóa ánh sáng và chia ô LBP.
- **Purpose**: Bỏ từng thành phần, giữ split và quy tắc SVM cố định.
- **Overview Pipeline**: Kiểm tra hash E2 → fit ba biến thể → validation → chênh lệch so với full.
- **Detailed Plan**: Giao thức, chỉ số tổng thể/theo tầng và ảnh trung gian.
- **References**: [E2](../20261125_191312_E2/REPORT.md), [giao thức](protocol.json), [split](split.csv), [CSV](metrics.csv).
- **Created**: 2026-11-25T20:00:34+07:00
- **Last Updated**: 2026-11-25T20:02:18+07:00

> **5W1H**
> - **What**: Accuracy/Macro-F1 của full và ba ablation trên validation E2.
> - **Why**: Xác định thành phần nào giúp hoặc làm giảm kết quả trên split này.
> - **When**: 2026-11-25T19:57:26+07:00 đến 2026-11-25T20:00:34+07:00; seed và split kế thừa E2, thời gian full lấy từ E2.
> - **Where**: CPU local; artifacts cùng báo cáo.
> - **Who**: Script E3 của dự án FER, phục vụ BTL.
> - **How**: Hash ảnh và dự đoán tham chiếu được kiểm tra; fit SVM riêng cho từng biểu diễn, chỉ dùng ảnh train để fit.

**2800 train / 700 validation**, cùng split đã loại file trùng của E2. Không dùng test. Đây là ablation trên split phát triển đã dùng cho E2, không phải kiểm chứng độc lập.

Mốc full giữ Gamma=0.2, DoG=(1,4), Spatial uniform LBP P=8/R=1, 8×8 ô, L1 toàn vector. Không thay bằng Gamma=0.5 từ E2 để đo đúng pipeline gốc. Mọi lượt dùng SVM RBF C=10, gamma=scale, class_weight=balanced. Quy tắc gamma=scale giữ nguyên nhưng giá trị số tự tính từ features train có thể khác giữa các biểu diễn.

- `full`: Gamma → DoG → contrast → Spatial LBP; dùng lại dự đoán E2 đã kiểm tra.
- `no_dog`: Gamma → contrast → Spatial LBP; các bước còn lại giữ nguyên, kể cả lượng tử hóa contrast.
- `no_illumination`: ảnh xám gốc → Spatial LBP; bỏ cả Gamma, DoG và contrast.
- `global_lbp`: giữ chuỗi chuẩn hóa, thay 64 histogram ô bằng một histogram toàn ảnh 59 bins, L1.

Accuracy = số đúng / tổng validation; Macro-F1 = trung bình F1 đủ bảy nhãn, zero_division=0. Δ tính bằng điểm phần trăm so với full; Δ dương nghĩa là biến thể bỏ thành phần tốt hơn full trên split này. Fit (s) chỉ tính SVC.fit, không gồm trích đặc trưng hoặc dự đoán.

| Biến thể | Số đặc trưng | Accuracy | Macro-F1 | Δ Acc (điểm %) | Δ F1 (điểm %) | Fit (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 3776 | 43.86% | 36.77% | +0.00 | +0.00 | 44.76 |
| no_dog | 3776 | 34.86% | 29.64% | -9.00 | -7.14 | 40.30 |
| no_illumination | 3776 | 45.00% | 36.97% | +1.14 | +0.20 | 55.13 |
| global_lbp | 59 | 24.86% | 22.30% | -19.00 | -14.47 | 1.04 |

![Chỉ số ablation](ablation_metrics.png)

## Nhận xét

- `no_dog` có Macro-F1 thấp hơn full 7.14 điểm phần trăm. Đây là quan sát trên một split; chưa có kiểm định ý nghĩa thống kê hoặc xác nhận trên dữ liệu độc lập.
- `no_illumination` có Macro-F1 cao hơn full 0.20 điểm phần trăm. Đây là quan sát trên một split; chưa có kiểm định ý nghĩa thống kê hoặc xác nhận trên dữ liệu độc lập.
- `global_lbp` có Macro-F1 thấp hơn full 14.47 điểm phần trăm. Đây là quan sát trên một split; chưa có kiểm định ý nghĩa thống kê hoặc xác nhận trên dữ liệu độc lập.

## Ảnh và đặc trưng trung gian

Cùng ảnh validation `angry/Training_11185740.jpg`, chọn theo tên file trước khi xem dự đoán. Hai cột ảnh dùng thang xám 0–255; cột cuối là vector đặc trưng, không phải xác suất. Global LBP có số chiều và thang histogram khác Spatial LBP.

![Ảnh và đặc trưng](ablation_intermediates.png)

## Chỉ số theo tầng E1

Tầng là chỉ báo độ lệch chuẩn/tỷ lệ pixel tối trước chuẩn hóa. Macro-F1 luôn dùng bảy nhãn; tầng thiếu lớp/ít mẫu dễ dao động.

| Biến thể | Tầng | Số ảnh | Số lớp có mẫu | Accuracy | Macro-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| full | C1 | 6 | 3 | 66.67% | 33.33% |
| full | C2 | 297 | 7 | 42.76% | 31.97% |
| full | C3 | 397 | 7 | 44.33% | 40.78% |
| no_dog | C1 | 6 | 3 | 50.00% | 23.81% |
| no_dog | C2 | 297 | 7 | 36.03% | 31.60% |
| no_dog | C3 | 397 | 7 | 33.75% | 27.69% |
| no_illumination | C1 | 6 | 3 | 66.67% | 33.33% |
| no_illumination | C2 | 297 | 7 | 46.46% | 35.16% |
| no_illumination | C3 | 397 | 7 | 43.58% | 39.20% |
| global_lbp | C1 | 6 | 3 | 33.33% | 15.24% |
| global_lbp | C2 | 297 | 7 | 22.90% | 20.70% |
| global_lbp | C3 | 397 | 7 | 26.20% | 23.40% |

[Nhận xét và chẩn đoán ảnh mẫu](OBSERVATIONS.md)

## Giới hạn

- Kế thừa split phát triển của E2, một split/seed; không so trực tiếp với test E1 của model fit toàn train.
- Không có subject ID, chỉ kiểm tra trùng byte; chưa loại được ảnh gần trùng hoặc cùng người giữa hai phần.
- Tầng ánh sáng chưa có nhãn kiểm chứng; tóc, nền, góc mặt và mờ có thể ảnh hưởng.
- Ablation thay biểu diễn nên cần fit lại; chênh lệch phản ánh cả lượng thông tin, lượng tử hóa và gamma=scale tự tính của SVM, không chứng minh cơ chế ánh sáng đơn lẻ.
- Checkpoint sau từng biến thể; ngắt giữa SVC.fit phải fit lại riêng lượt đó. Không xuất model phục vụ ứng dụng từ khảo sát này.
