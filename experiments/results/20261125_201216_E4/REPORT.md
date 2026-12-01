# E4 — Kiểm tra giới hạn khi giảm sáng và tăng vùng tối

- **Motivation/Background**: E1–E3 chưa xác nhận lợi ích ánh sáng trong mọi tình huống.
- **Purpose**: Đo độ suy giảm của hai pipeline đóng băng trên cùng ảnh khi thay đổi pixel có kiểm soát.
- **Overview Pipeline**: Lấy mẫu test cố định → biến đổi ảnh xám → features/SVM hiện có → đường cong và ca lỗi.
- **Detailed Plan**: Giao thức, chỉ số, ảnh minh họa và giới hạn diễn giải.
- **References**: [Giao thức/model hash](protocol.json), [ảnh và hash](samples.csv), [CSV chỉ số](metrics.csv), [ca lỗi](failure_cases.json).
- **Created**: 2026-11-25T20:21:53+07:00
- **Last Updated**: 2026-11-25T20:25:37+07:00

> **5W1H**
> - **What**: Accuracy/Macro-F1 HOG và LBP ở ảnh gốc và 11 điều kiện suy giảm, hai chuỗi khảo sát riêng.
> - **Why**: Kiểm tra giới hạn giữ thông tin và độ nhạy của pipeline, không đặt trước ngưỡng gãy.
> - **When**: 2026-11-25T20:12:23+07:00 đến 2026-11-25T20:21:53+07:00; seed 42, checkpoint từng model/điều kiện.
> - **Where**: CPU local; model, môi trường và hash nằm trong protocol.json.
> - **Who**: Script E4 của dự án FER, phục vụ BTL.
> - **How**: Mẫu phân tầng theo nhãn từ test, giữ cùng ảnh ở mọi mức; không fit, không chỉnh tham số, không chọn ảnh theo dự đoán đúng/sai. Ảnh gốc được dự đoán lại mới.

**350/7178 ảnh test**; khảo sát tập con: **True**. Cơ cấu nhãn: `{"anger": 47, "disgust": 5, "fear": 50, "happiness": 86, "neutral": 60, "sadness": 61, "surprise": 41}`. Model LBP vẫn dùng Gamma=0.2/DoG=(1,4)/Spatial LBP; HOG dùng ảnh xám thô. Đây là kiểm tra model đã đóng băng, không dùng để chọn tham số từ test.

Giảm sáng: scale toàn ảnh để mean **không vượt** mức yêu cầu rồi floor về uint8; ảnh vốn tối hơn giữ nguyên, ảnh đen giữ đen. Mean thực đo có thể thấp hơn cap khoảng một mức do lượng tử hóa. Vùng che đen: mask cứng bên trái, chiều rộng round(128×tỷ lệ); mức 90% thực tế che 115/128 cột. Hai biến đổi được đo riêng, sau resize128 và trước features, không mã hóa JPEG lại.

Accuracy = số đúng / tổng ảnh; Macro-F1 = trung bình F1 đủ bảy nhãn, zero_division=0. Δ là điểm phần trăm so với ảnh gốc của cùng model. Mean là trung bình mức xám thực đo của tập ở điều kiện đó; không phải lux. Mức original trong biểu đồ mask tương ứng 0% che.

![Đường cong suy giảm](failure_curves.png)

| Model | Điều kiện | Accuracy | Macro-F1 | Δ Acc (điểm %) | Δ F1 (điểm %) | Mean thực đo |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| hog | original | 62.29% | 61.76% | +0.00 | +0.00 | 129.17 |
| hog | mean_20 | 57.43% | 55.36% | -4.86 | -6.40 | 19.50 |
| hog | mean_15 | 56.00% | 54.27% | -6.29 | -7.49 | 14.50 |
| hog | mean_10 | 52.57% | 48.29% | -9.71 | -13.47 | 9.50 |
| hog | mean_5 | 35.71% | 28.76% | -26.57 | -33.00 | 4.51 |
| hog | mean_2 | 23.71% | 13.36% | -38.57 | -48.39 | 1.51 |
| hog | mean_0 | 13.43% | 3.38% | -48.86 | -58.37 | 0.00 |
| hog | shadow_25 | 49.71% | 45.79% | -12.57 | -15.97 | 100.11 |
| hog | shadow_50 | 19.14% | 7.56% | -43.14 | -54.19 | 65.27 |
| hog | shadow_75 | 17.43% | 4.24% | -44.86 | -57.51 | 30.37 |
| hog | shadow_90 | 13.43% | 3.38% | -48.86 | -58.37 | 11.81 |
| hog | shadow_100 | 13.43% | 3.38% | -48.86 | -58.37 | 0.00 |
| lbp | original | 60.29% | 58.50% | +0.00 | +0.00 | 129.17 |
| lbp | mean_20 | 59.14% | 56.77% | -1.14 | -1.73 | 19.50 |
| lbp | mean_15 | 59.43% | 57.89% | -0.86 | -0.61 | 14.50 |
| lbp | mean_10 | 54.86% | 52.59% | -5.43 | -5.91 | 9.50 |
| lbp | mean_5 | 43.43% | 40.23% | -16.86 | -18.27 | 4.51 |
| lbp | mean_2 | 29.43% | 22.30% | -30.86 | -36.20 | 1.51 |
| lbp | mean_0 | 13.43% | 3.38% | -46.86 | -55.12 | 0.00 |
| lbp | shadow_25 | 17.43% | 4.24% | -42.86 | -54.26 | 100.11 |
| lbp | shadow_50 | 14.29% | 4.60% | -46.00 | -53.90 | 65.27 |
| lbp | shadow_75 | 13.71% | 3.95% | -46.57 | -54.56 | 30.37 |
| lbp | shadow_90 | 13.43% | 3.38% | -46.86 | -55.12 | 11.81 |
| lbp | shadow_100 | 13.43% | 3.38% | -46.86 | -55.12 | 0.00 |

## Quan sát kết quả

- `hog`: Macro-F1 thấp nhất trong các mức đã thử ở `mean_0` (3.38%), chênh -58.37 điểm phần trăm so với ảnh gốc. Đây là mức thấp nhất quan sát được, không phải ngưỡng lux hoặc ngưỡng thất bại phổ quát.
- `lbp`: Macro-F1 thấp nhất trong các mức đã thử ở `mean_0` (3.38%), chênh -55.12 điểm phần trăm so với ảnh gốc. Đây là mức thấp nhất quan sát được, không phải ngưỡng lux hoặc ngưỡng thất bại phổ quát.
- LBP có Macro-F1 cao hơn HOG tại: `mean_20, mean_15, mean_10, mean_5, mean_2`. Chỉ mô tả các mức trên mẫu này, chưa có kiểm định hoặc nhiều seed.

**Ảnh đen hoàn toàn không còn thông tin khuôn mặt.** Với mean_0 và shadow_100, mọi ảnh có cùng pixel; pipeline dự đoán một nhãn cố định. Accuracy còn lại là tỷ lệ nhãn đó trong tập, không phải khả năng nhận ra biểu cảm trên ảnh đen. Hai điều kiện cùng đầu vào đen được dùng chung một dự đoán/model để tránh tính lặp; nhãn tham chiếu vẫn giữ cho từng ảnh.

## Ảnh minh họa

![Các mức suy giảm](degradation_examples.png)

## Ca dự đoán từ đúng thành sai

![Các ca lỗi](failure_examples.png)

Các ví dụ minh họa được chọn sau khi đánh giá theo quy tắc trong failure_cases.json để có cả hai model, không dùng để ước lượng tần suất hoặc kết luận đại diện cho toàn tập. Mất chi tiết do lượng tử hóa hoặc che khuất có thể làm thay đổi biểu hiện nhìn thấy, trong khi nhãn dataset vẫn giữ nguyên.

- `angry/PrivateTest_51716447.jpg`: hog/mean_20, nhãn dataset `anger`, ảnh gốc `anger` → ảnh suy giảm `fear`; mean=19.50, số mức xám=34.
- `disgust/PrivateTest_79216084.jpg`: hog/shadow_50, nhãn dataset `disgust`, ảnh gốc `disgust` → ảnh suy giảm `sadness`; mean=52.20, số mức xám=234.
- `fear/PrivateTest_14639804.jpg`: lbp/shadow_25, nhãn dataset `fear`, ảnh gốc `fear` → ảnh suy giảm `sadness`; mean=111.69, số mức xám=240.

## Giới hạn

- Lượt local mặc định lấy 350 ảnh test, chưa đo toàn bộ test hoặc nhiều seed; chọn --max-samples 0 để chạy toàn bộ, sẽ lâu hơn.
- Không hiệu chỉnh model từ kết quả này; không so trực tiếp các số test này với validation E2/E3.
- Không mô phỏng cảm biến, noise, phơi sáng, bóng mềm hoặc hướng sáng thực tế. Mask có biên cứng và che luôn nội dung, không chỉ thay đổi chiếu sáng.
- Dữ liệu không có subject ID; chưa kiểm tra ảnh gần trùng, trùng byte hoặc cùng người giữa train/test, nên không khẳng định tính độc lập theo người.
- Mức xám không phải lux, không đặt ngưỡng sinh lý hay ngưỡng nhận dạng phổ quát. Chênh lệch có thể không đơn điệu do lượng tử hóa và nhãn/đặc trưng.
- LBP/HOG là hai pipeline khác biểu diễn và chuẩn hóa; so sánh này không tách riêng đóng góp của DoG/Gamma như một yếu tố duy nhất.
- Có checkpoint từng model/điều kiện; --resume kiểm tra ảnh, model và môi trường. Lượt đang chạy khi ngắt phải dự đoán lại, các lượt hoàn tất được dùng lại.

[Nhận xét bổ sung](OBSERVATIONS.md)
