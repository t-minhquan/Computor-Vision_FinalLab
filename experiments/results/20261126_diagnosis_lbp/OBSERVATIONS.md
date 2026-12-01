# Chẩn đoán LBP — nhãn sadness lặp lại

- **Motivation/Background**: Người dùng gặp nhiều ảnh bị dự đoán Buồn bã.
- **Purpose**: Kiểm tra ROI, đầu vào đặc trưng và hiện tượng dồn nhãn, không đo accuracy bằng vài ảnh mẫu.
- **Overview Pipeline**: Bảy ảnh FE cố định → whole-image/Haar → pipeline thật → probe mask trái 25%.
- **Detailed Plan**: Đối chiếu ảnh trung gian LBP/HOG và phân biệt quan sát với nguyên nhân đã chứng minh.
- **References**: [LBP](summary.json), [HOG](../20261126_diagnosis_hog/summary.json), [E4](../20261125_201216_E4/OBSERVATIONS.md).
- **Created**: 2026-11-26T00:58:24+07:00
- **Last Updated**: 2026-11-26T00:58:24+07:00

> **5W1H**: What: tần suất nhãn dự đoán trên 7 ảnh FE có sẵn, không phải accuracy; Why: tái hiện dồn sadness; When: timestamp trong hai summary ngày 26/11/2026; Where: CPU local và các file cùng thư mục; Who: dự án FER; How: hai model gốc, cùng 7 JPEG 48×48, chuyển xám/resize128 theo hàm dùng chung, không fit và không chọn lại ảnh theo kết quả. Probe xóa đen 32/128 cột trái; hash model và input có trong summary.

## Điều đã quan sát

- Whole-image nguyên bản: LBP ra sadness cho 1/7 ảnh, HOG cũng 1/7; cả hai trả nhiều nhãn. Không tái hiện khóa cứng nhãn trên mọi ảnh nguyên bản.
- Whole-image với mask trái 25%: LBP ra sadness cho 7/7 ảnh; HOG ra sadness cho 1/7 và các nhãn khác cho những ảnh còn lại. Kết quả này phù hợp failure mode E4, không phải một lần train hay một bản model mới.
- Haar không tìm được mặt cho 6/7 ảnh nhỏ này. Một ảnh neutral.jpg được Haar cắt lại cho dự đoán LBP sadness, trong khi whole-image của cùng ảnh ra neutral. Điều này minh họa ROI khác nhau có thể thay đổi kết quả, không chứng minh chế độ tự cắt luôn tốt hơn.

## Ảnh trung gian gợi ý gì

Đã xem trực quan cặp ảnh anger.jpg nguyên bản và mask: DoG của ảnh mask có cạnh dọc mạnh tại biên mask; ảnh contrast/descriptor input của ảnh mask có nhiều vùng đen/trắng gắt, khác rõ ảnh nguyên bản. Đây là dấu hiệu chuỗi xử lý tương tác với biên che khuất và dải cường độ đầu vào. Chưa tách riêng vai trò Gamma, DoG, chuẩn hóa tương phản và bộ phân loại bằng ablation trên cùng điều kiện, nên chưa khẳng định bước nào là nguyên nhân duy nhất.

Không sửa bằng luật cấm sadness hoặc ép nhãn phân bố đều. Lượt model-selection so sánh pipeline gốc, Gamma0.5 và raw LBP trên validation trước khi chọn bất kỳ bản thay thế nào.

## Giới hạn

Ảnh minh họa được chọn trước cho FE, quy mô rất nhỏ; không dùng tần suất này để suy ra accuracy hoặc tần suất lỗi thực tế. Mask đen là che khuất có biên cứng, không phải bóng đổ mềm. File local không tái hiện chính xác JPEG mà FE có thể mã hóa lại. Chưa có chính ảnh người dùng gây lỗi để kết luận nguyên nhân trường hợp đó.
