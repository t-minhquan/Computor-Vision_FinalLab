# E1 — Phân tầng ánh sáng và kiểm chứng baseline

- **Motivation/Background**: Kiểm tra liệu baseline suy giảm khi các chỉ báo ánh sáng khó tăng.
- **Purpose**: Tổng hợp hai bộ dự đoán đã có theo tiêu chí phân tầng định trước.
- **Overview Pipeline**: Ảnh xám gốc → đo chỉ báo → phân tầng → ghép dự đoán → tính chỉ số và xuất hình.
- **Detailed Plan**: Nguồn và quy trình, chỉ số theo tầng, phân bố lớp, ảnh kiểm tra và ca lỗi.
- **References**: [HOG evaluation](../20261125_183000_hog_eval/summary.json), [LBP evaluation](../20261125_165436_fer_eval/summary.json), [strata](strata.csv), [summary](summary.json).
- **Created**: 2026-11-25T19:05:36+07:00
- **Last Updated**: 2026-11-25T19:06:41+07:00

---

> **5W1H**
> - **What**: E1 trên tập ảnh test đã được hai model dự đoán trước đó.
> - **Why**: Kiểm tra xu hướng suy giảm baseline và tìm ví dụ để phân tích cơ chế.
> - **When**: Phân tầng 2026-11-25T19:05:04+07:00 đến 2026-11-25T19:05:36+07:00; thời điểm dự đoán gốc được giữ trong [summary](summary.json).
> - **Where**: CPU local; hình và CSV được lưu cùng báo cáo.
> - **Who**: Script E1 của dự án FER, phục vụ báo cáo BTL.
> - **How**: Dùng cùng file/nhãn và chế độ cropped_faces. Không fit model, không chỉnh tham số hoặc ngưỡng theo kết quả test.

## Tiêu chí cố định

Đo trên ảnh xám 128×128 trước chuẩn hóa ánh sáng. Pixel tối có giá trị < 40. C1: std ≤ 25 và tỷ lệ tối ≤ 5%; C3: std > 50 hoặc tỷ lệ tối > 25%; C2: phần còn lại.

Tổng 7178 ảnh; 0 ảnh không đo được và được ghi rõ trong [strata.csv](strata.csv). Không mặc định tên C3 đồng nghĩa ngược sáng/bóng đổ thật.

## Chỉ số theo tầng

Accuracy = số dự đoán đúng / số ảnh trong tầng. Macro-F1 trung bình trên đủ bảy nhãn, zero_division=0. Lỗi xử lý của dự đoán gốc vẫn tính là sai. Tầng rỗng có N/A.

| Tầng | Số ảnh | Số lớp có mẫu | HOG Accuracy | HOG Macro-F1 | LBP Accuracy | LBP Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 60 | 7 | 71.67% | 64.36% | 66.67% | 61.53% |
| C2 | 2836 | 7 | 61.00% | 59.78% | 58.18% | 55.79% |
| C3 | 4282 | 7 | 58.78% | 60.05% | 57.50% | 57.88% |

![Chỉ số theo tầng](tier_metrics.png)

## Kiểm tra phân bố lớp và cách phân tầng

![Phân bố lớp](class_distribution.png)

![Ảnh mẫu từng tầng](tier_examples.png)

Ảnh mẫu được chọn bằng seed 42, không dựa vào đúng/sai. Cần rà mắt, tóc, nền, góc mặt và mờ; chúng có thể làm chỉ báo tăng mà không phải ánh sáng. Chưa có nhãn ánh sáng do người kiểm tra.

## Các ca baseline sai để rà soát

![Các ca lỗi](failure_examples.png)

Các ví dụ được ưu tiên C3 rồi C2/C1, lấy lớp thật khác nhau trước. Mask pixel tối không phải ground-truth bóng đổ; gradient mạnh cũng có thể là biên biểu cảm thật.

1. [angry/PrivateTest_10131363.jpg](../../../data/raw/test/angry/PrivateTest_10131363.jpg): C3, nhãn thật `anger`, HOG `sadness`, LBP `sadness`; std=52.37, pixel tối=6.26%. Cần đối chiếu trực quan để phân biệt ánh sáng với góc nhìn/mờ/biểu cảm.
2. [disgust/PrivateTest_19671520.jpg](../../../data/raw/test/disgust/PrivateTest_19671520.jpg): C3, nhãn thật `disgust`, HOG `happiness`, LBP `happiness`; std=50.27, pixel tối=13.67%. Cần đối chiếu trực quan để phân biệt ánh sáng với góc nhìn/mờ/biểu cảm.
3. [fear/PrivateTest_10153550.jpg](../../../data/raw/test/fear/PrivateTest_10153550.jpg): C3, nhãn thật `fear`, HOG `neutral`, LBP `fear`; std=76.84, pixel tối=12.76%. Cần đối chiếu trực quan để phân biệt ánh sáng với góc nhìn/mờ/biểu cảm.

## Kết luận và giới hạn

HOG Accuracy không tăng qua C1→C2→C3: **True**; HOG Macro-F1 không tăng: **False**. Đây chỉ là mô tả các số đo, không phải kiểm định nhân quả hoặc ý nghĩa thống kê.

Accuracy HOG giảm 12,89 điểm phần trăm từ C1 đến C3. Tuy nhiên C1 chỉ có 60 ảnh, gồm 2 ảnh disgust; C2 có 2.836 ảnh và C3 có 4.282 ảnh. Tất cả tầng có đủ bảy lớp nhưng số mẫu và cơ cấu lớp khác nhau. Macro-F1 HOG tăng nhẹ từ C2 (59,78%) sang C3 (60,05%). LBP thấp hơn HOG ở cả Accuracy lẫn Macro-F1 trong cả ba tầng; E1 này chưa cho thấy pipeline đề xuất cải thiện trên baseline.

### Quan sát trực quan trên mẫu đã xuất

Đã xem 12 ảnh mẫu trong `tier_examples.png` và ba ca trong `failure_examples.png`; đây là rà soát mẫu, không phải gán nhãn ánh sáng toàn bộ tập. Nhãn cảm xúc trong hình lấy từ dataset, không được xác nhận lại bằng quan sát.

- Mẫu C1 vẫn có ảnh quay nghiêng và ảnh tương phản thấp. Trong C2 có ảnh nghiêng gần mặt bên; C3 có tóc/nền tối và một ảnh chèn chữ. Các yếu tố này cho thấy phân tầng hiện tại không tách riêng độ khó ánh sáng.
- Ca `angry/PrivateTest_10131363.jpg`: kính, vật thể cạnh miệng và râu tạo nhiều biên mạnh. HOG và LBP đều dự đoán sadness; bản đồ gradient không xác định được phần biên nào do bóng đổ.
- Ca `disgust/PrivateTest_19671520.jpg`: mask tối tập trung ở tóc, vùng mắt và miệng; biên tóc/miệng nổi rõ trên gradient. Cả hai dự đoán happiness; chưa có bằng chứng tách biệt nguyên nhân ánh sáng với đặc điểm biểu cảm/nhãn.
- Ca `fear/PrivateTest_10153550.jpg`: góc mặt nghiêng lên và tóc tạo tương phản lớn. HOG dự đoán neutral, LBP khớp nhãn fear. Đây là một trường hợp LBP đúng khi HOG sai, chưa chứng minh khả năng xử lý bóng đổ nói chung.

**Chưa đủ bằng chứng khẳng định ánh sáng làm gãy baseline.** Cần xác minh tầng bằng ảnh thực tế và kiểm soát phân bố lớp/góc nhìn/mờ. Nếu kết quả không theo giả thuyết, giữ nguyên báo cáo; không đổi ngưỡng để ép baseline giảm.

- Global gray standard deviation and dark-pixel fraction are proxies, not measured illumination or ground-truth shadows.
- Thresholds were copied unchanged from the project proposal; they have not been calibrated or independently validated on development data.
- Class mix, pose, blur, skin/hair/background and annotation ambiguity can confound tier comparisons.
- Original prediction CSVs contain no image hashes; reuse assumes the source images have not changed since evaluation.
- Selected failures and gradient maps illustrate associations; they do not establish shadow-caused errors.

Tệp bổ sung: [chỉ số](tier_metrics.csv), [phân bố lớp](class_distribution.csv), [danh sách ảnh mẫu](tier_examples.csv), [các ca lỗi](failure_cases.csv).
