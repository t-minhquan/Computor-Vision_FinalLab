# Báo cáo FER Lab

Bản báo cáo hiện tại là [main.pdf](main.pdf). Mục 8.8 có sơ đồ ca lỗi định vị và kết quả đánh giá hai mô hình với khung theo quan sát trên đủ 89 ảnh. Có thể tái tạo dự đoán bằng cách chạy `scripts/evaluate_report_rois.py` trong môi trường Python của dự án trước khi dựng bảng.

`main.tex` là điểm vào, biên dịch bằng **XeLaTeX + BibTeX**. Toàn bộ hình, bảng, font Times New Roman và khung UTH đã có trong thư mục này; không cần repo Data Mining khi biên dịch. Source lấy định dạng từ mẫu, nội dung hoàn toàn dành cho FER.

Từ gốc dự án, tái tạo hình/bảng và manifest:

```powershell
.venv\Scripts\python scripts/build_fer_report.py
.venv\Scripts\python report/compile.py
```

Bộ Tectonic portable được tải theo đồng ý của người dùng tại `.tools/tectonic/tectonic.exe` trong gốc dự án. Biên dịch bằng cache đã có, không truy cập mạng:

```powershell
.venv\Scripts\python report/compile.py --tectonic .tools/tectonic/tectonic.exe
```

Chỉ thêm `--allow-downloads` khi đã đồng ý tải các gói TeX còn thiếu. Tectonic tự chạy các lượt LaTeX/BibTeX cần thiết; cache nằm trong `.tools/tex-cache`. Portable và cache không được đưa vào ZIP source.

Có thể truyền `--engine đường_dẫn_xelatex.exe`. Script biên dịch chỉ dùng công cụ đã cài, không cài gói hay yêu cầu nâng quyền. `BUILD_VALIDATION.json` ghi trạng thái thực; không xem source là PDF đã kiểm tra.

## Đóng gói bản báo cáo hiện tại

```powershell
.venv\Scripts\python report/package.py
```

Lệnh tạo lại `fer_report_source.zip` ở gốc project từ source và `report/main.pdf` hiện có. ZIP bỏ cache, log biên dịch, preview và các bản PDF cũ ở cấp gốc report; chỉ thay gói trước sau khi ghi xong gói mới. Script không biên dịch hoặc tự sửa báo cáo.

Để build thủ công từ thư mục report: XeLaTeX main.tex → BibTeX main → XeLaTeX hai lần. Không bật tính năng tự cài package nếu chưa cho phép internet. Có thể tải ZIP lên Overleaf **do người dùng thực hiện** và chọn XeLaTeX; tác vụ hiện tại không tự upload.

## Cần nhóm xác nhận

- Giảng viên, tên nhóm, thành viên/MSSV và nhiệm vụ thực tế trong `config/metadata.tex` và phụ lục.
- Ngày nộp chính thức.
- Bản dài ưu tiên chi tiết theo yêu cầu, có thể vượt giới hạn 6–15 trang văn bản của hướng dẫn môn học.

Không có chữ ký/cam đoan hay tỷ lệ đóng góp được tự tạo. Không dùng thông tin nhóm của mẫu Data Mining.

## Bằng chứng

Các bảng tạo từ JSON/CSV, ảnh gốc giữ nguyên, biểu đồ mới là PDF vector. `evidence/manifest.json` chứa hash nguồn; `evidence/snapshot.json` lưu số liệu trình bày. Không huấn luyện lại model và không tạo thêm kết quả test. Kết quả chọn model mới dùng validation 8.000/2.000, tách khỏi E2/E3 và toàn test cũ.

Danh mục có ba bài báo từ đề cương, một nguồn dữ liệu cục bộ và tài liệu SVC. Chưa kiểm tra nguồn online; không ghi ngày truy cập giả. Cần kiểm tra PDF bằng mắt trước khi nộp, đặc biệt bảng dài, header và dấu tiếng Việt.
