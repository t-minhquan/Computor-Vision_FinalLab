# E4 — Diễn giải kết quả và giới hạn sử dụng

- **Motivation/Background**: Hai chuỗi suy giảm cho kết quả khác nhau, cần phân biệt giảm sáng với che khuất.
- **Purpose**: Tóm tắt điều đã đo và điều chưa được chứng minh.
- **Overview Pipeline**: Đối chiếu 24 CSV, xem đường cong và ba ca lỗi của hai model.
- **Detailed Plan**: Giảm sáng đồng đều, mask trái, ảnh đen và phạm vi kết luận.
- **References**: [Báo cáo](REPORT.md), [CSV chỉ số](metrics.csv), [giao thức/model hash](protocol.json), [nhãn và số lượng ảnh](summary.json), [ca lỗi](failure_cases.json).
- **Created**: 2026-11-25T20:25:37+07:00
- **Last Updated**: 2026-11-25T20:25:37+07:00

> **5W1H**
> - **What**: Kết quả HOG/LBP đóng băng trên 350/7.178 ảnh test, cùng ảnh ở mọi mức.
> - **Why**: Xác định giới hạn của pipeline mà không đổi tham số để ép kết quả.
> - **When**: Thời điểm đo trong [summary.json](summary.json); seed 42, mọi mức suy giảm đã định trước.
> - **Where**: CPU local; dữ liệu số và hình trong cùng thư mục.
> - **Who**: Dự án FER, phục vụ BTL.
> - **How**: Lấy mẫu phân tầng theo nhãn, dự đoán lại ảnh gốc, kiểm tra hash ảnh/model và đối chiếu đủ 24 CSV; không fit.

## Giảm sáng toàn ảnh

Ảnh gốc có Macro-F1 HOG 61,76%, LBP 58,50%. Khi mean bị chặn ở tối đa 5, HOG còn 28,76%, LBP còn 40,23%; ở cap 2, hai giá trị lần lượt là 13,36% và 22,30%. LBP cao hơn HOG ở cả năm mức cap dương đã thử (20/15/10/5/2).

Đây là bằng chứng quan sát rằng pipeline LBP hiện tại giữ kết quả tốt hơn HOG trong phép giảm sáng đồng đều bằng pixel trên mẫu này. Chưa tách riêng tác dụng Gamma/DoG/contrast khỏi bản thân đặc trưng LBP, chưa kiểm định hoặc lặp nhiều seed. Không suy ra mức lux hay khả năng chụp thiếu sáng của camera thật; phép biến đổi không mô phỏng noise cảm biến.

## Mask đen cứng bên trái

Ở che 25%, Macro-F1 HOG là 45,79%, LBP chỉ 4,24%. [CSV LBP mức này](predictions_lbp_shadow_25.csv) cho thấy **350/350 ảnh đều bị dự đoán sadness**. Accuracy 17,43% chính là 61 ảnh sadness trong tập, không cho thấy model còn phân biệt được các lớp trên điều kiện này.

Đây là một failure mode rõ của pipeline LBP với kiểu che trái đã thử. Mask vừa xóa nội dung vừa thêm biên cứng, nên kết quả chưa chứng minh riêng nguyên nhân nằm ở DoG, contrast hay histogram; muốn tách cơ chế cần ablation trên điều kiện tương ứng. Không gọi mask này là bóng đổ mềm hay ánh sáng thực tế.

## Khi ảnh đen hoàn toàn

Tại mean=0 hoặc che=100%, cả hai model dự đoán anger cho mọi ảnh. Accuracy 13,43% là 47 ảnh anger trên tổng 350, Macro-F1 3,38%. Mọi đầu vào đều giống nhau và không còn thông tin khuôn mặt; các số khác 0 này không phải khả năng nhận ra biểu cảm.

## Kết luận trong phạm vi E4

Kết quả có ích cho giả thuyết về **giảm sáng đồng đều**, nhưng **chưa xác nhận ưu thế với ánh sáng không đều hoặc bóng đổ thực**. Kết hợp E3, chưa đủ cơ sở khẳng định toàn bộ chuỗi chuẩn hóa tốt hơn LBP ảnh thô trong mọi điều kiện.

Đã xem đường cong và ba ví dụ từ đúng thành sai: một HOG/mean20, một HOG/shadow50 và một LBP/shadow25. Chọn ví dụ sau khi đo để minh họa các tình huống, không dùng chúng làm ước lượng tần suất hoặc chọn lại mẫu test. Nhãn cảm xúc là nhãn dataset, không phải xác nhận lại trạng thái của người trong ảnh.

Chưa chạy toàn bộ test hoặc nhiều seed; chỉ đo phân loại trên mặt cắt sẵn, chưa đo bộ phát hiện mặt hay webcam. Model gốc không bị thay đổi, đã kiểm tra lại hash sau đánh giá.
