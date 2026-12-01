# Demo phân tích pipeline và so sánh model

- **Motivation/Background**: Cần nhìn thấy ROI và các bước xử lý để giải thích kết quả khi bảo vệ bài.
- **Purpose**: Phân tích một ảnh tĩnh bằng pipeline thật và đối chiếu HOG, không nâng accuracy bằng thay đổi model.
- **Overview Pipeline**: Ảnh chuẩn bị ở FE → một lần decode/crop → hai model cùng ROI → ảnh trung gian và nhãn.
- **Detailed Plan**: Cách dùng, hợp đồng API, thời gian, giới hạn và kiểm chứng.
- **References**: [README](../README.md), [pipeline](../src/pipeline.py), [API](../src/api/main.py), [analysis](../src/analysis.py).
- **Created**: 2026-11-26T14:39:01+07:00
- **Last Updated**: 2026-11-26T14:48:10+07:00

## Cách dùng

Khởi động lại backend sau cập nhật, tải lại trang. Tại tab **Nhận diện**, chọn ảnh và chế độ ảnh thường/đã cắt mặt rồi nhấn **Phân tích & so sánh**. Ảnh chụp từ Camera cũng dùng được sau khi chuyển về tab Nhận diện. Dự đoán thường và camera realtime vẫn dùng endpoint cũ, không tải thêm model hoặc tạo ảnh phân tích.

Ảnh đầu tiên là mặt xám 128×128 thực sự đưa vào thuật toán. Với ảnh đã cắt mặt, đây là toàn ảnh sau resize, nên có thể thấy rõ biến dạng hoặc nền thừa. Ba bước Gamma/DoG/contrast chỉ hiện ảnh nếu preset chính thực sự dùng chúng; raw LBP và HOG không bị gắn thêm các bước chưa dùng. Bản đồ LBP biểu diễn mã mẫu 0–58 bằng màu; model dùng histogram lưới 8×8, không dùng ảnh màu để suy luận.

Ảnh Gamma được chuyển uint8 để hiển thị. Riêng DoG có giá trị âm/dương: bản PNG đổi thang quanh xám trung tính, còn thuật toán giữ nguyên số thực có dấu. Không dùng PNG hiển thị thay đầu vào đặc trưng. Hai model có thể cùng sai hoặc khác nhãn; giao diện không chọn model thắng từ một ảnh, không hiện xác suất chưa hiệu chỉnh.

## API

`POST /api/v1/analyze?cropped_faces=true` nhận multipart `file`, cùng giới hạn JPEG/PNG, 5 MiB và 12 megapixel như `/predict`. Ảnh thường phải có đúng một mặt; cropped mode bỏ detector có chủ đích. Không tự bỏ detector khi không tìm thấy mặt.

| Trường | Ý nghĩa |
|---|---|
| `face_box` | x/y/width/height trên ảnh gửi đến API, dùng chung cho cả hai model |
| `input_mode`, `feature_type` | Chế độ ảnh và preset thực tế của model chính |
| `preparation_ms` | Giải mã và chuẩn bị ROI, chỉ thực hiện một lần |
| `main_result` | Preset, emotion và latency_ms của model chính |
| `baseline_result` | HOG: available, emotion/latency_ms khi có, error khi thiếu hoặc sai version |
| `stages` | Thứ tự gray/gamma/dog/contrast/lbp; mỗi bước có id/title/description/applied/image |
| `total_ms` | Tổng phân tích, gồm cả nạp baseline lần đầu và tạo PNG |

`image` là data URL PNG base64 128×128 hoặc null khi bước bị bỏ qua. Không trả vector đặc trưng lớn. Ảnh và response được tạo trong bộ nhớ, không ghi upload ra đĩa.

Model chính chưa sẵn sàng trả 503; upload quá lớn trả 413; ảnh lỗi/không mặt/nhiều mặt trả 422. Baseline thiếu hoặc sai artifact trả 200 với `baseline_result.available=false`: vẫn có kết quả chính và ảnh trung gian. Mặc định baseline là `models/hog_baseline.joblib`; có thể chọn một artifact HOG tin cậy bằng `FER_HOG_MODEL_PATH`. Nếu model chính đã là HOG, giao diện nói rõ không có model LBP để so sánh, không giả vờ có hai phương pháp khác nhau.

HOG được nạp lười, khóa lúc nạp để tránh nhân bản weights khi có request đồng thời, rồi giữ lại cho các lần phân tích sau. Thay file đã nạp cần khởi động lại backend. Lỗi nạp không được cache thành công, có thể sửa file rồi thử lại.

## Diễn giải thời gian và tài nguyên

Latency của từng model chỉ gồm trích đặc trưng + predict, không gồm decode/crop chung hoặc nạp weights. Tổng phân tích có thể lớn hơn nhiều ở lần đầu. Bảng so sánh không phải benchmark và không nói model nhanh hơn trên mọi máy. Các ảnh không phục hồi được chi tiết đã mất vì cháy sáng/che khuất; thêm phần phân tích không tự làm accuracy tăng lên.

Nạp cả hai model cần thêm RAM. Kiểm tra trình duyệt nên chạy riêng với kiểm thử Python nếu máy ít RAM; lần kiểm tra song song đã gặp lỗi cấp phát OpenBLAS, sau khi dừng server preview thì kiểm tra import riêng chạy qua. Các model gốc và dữ liệu thực nghiệm được giữ nguyên.

## Bảo toàn báo cáo đã hoàn thành

Không cập nhật nội dung báo cáo, slides hoặc manifest số liệu. Hai bản mã nguồn tại thời điểm lập báo cáo được giữ nguyên bytes trong `docs/source_snapshots/<SHA-256>.txt`, đối chiếu đúng hash lịch sử từ manifest. Kiểm thử báo cáo kiểm tra bản nguồn đóng băng này cho code, còn dữ liệu/số liệu/ảnh vẫn phải khớp file gốc hiện có. Không thay hash lịch sử bằng hash code demo mới chỉ để làm test qua.

## Kiểm chứng

28 vector đặc trưng của 7 ảnh cố định × 4 preset khớp SHA-256 trước/sau tách hàm tiền xử lý. Kiểm thử API xác nhận detector chạy một lần, hai model dùng cùng ROI, cropped mode không gọi detector, PNG giải mã được, xử lý thiếu/sai baseline và giới hạn upload. Kiểm thử FE kiểm tra dữ liệu hiển thị, các bước bỏ qua, hủy request và phản hồi cũ. Các ảnh trình duyệt nếu có là minh họa bố cục, không phải bằng chứng tăng accuracy.

Lượt cuối: 109 test Python và 38 test FE qua, Ruff qua. Đã kiểm tra endpoint bằng hai model gốc và ảnh PNG chuyển từ mẫu happiness.jpg: nhãn model chính khớp `/predict`, baseline khả dụng, 5 PNG giải mã được 128×128. Đây là kiểm tra tích hợp một ảnh, không phải đánh giá accuracy. Lượt test cuối giới hạn OpenBLAS/OMP một thread để giảm áp lực bộ nhớ trên máy.

Kiểm tra browser desktop đã thử nhưng công cụ chụp không hoàn tất, không xuất được screenshot. Server preview đã dừng; chưa xác nhận trực quan desktop/mobile. Trạng thái checker của skill: `GATE: OFF (no build active)`. Không coi kiểm thử DOM giả lập là kiểm thử browser thật.
