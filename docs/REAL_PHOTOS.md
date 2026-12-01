# Đánh giá hai model trên ảnh thật

Cập nhật ngày 02/12/2026. Bộ ảnh local nằm ở `data/real_photos`, gồm ba folder `even_light`, `side_light`, `backlight`. Nhãn lấy từ tên `Pxx_emotion_take.jpg`; không dùng dự đoán model làm nhãn.

## Mục đích

Chạy hai model triển khai đã đóng băng, LBP và HOG, trên ảnh thật sau kiểm tra đầu vào. Không fit lại, không chọn tham số hoặc đổi weights bằng bộ ảnh này. Nếu sau khi xem kết quả dùng chúng để sửa/chọn phương pháp, đây trở thành dữ liệu phát triển đã quan sát và cần một tập đánh giá mới.

E1–E4 đã hoàn tất trước đó vẫn được giữ làm thí nghiệm chính. Lượt E2 mở rộng không hoàn tất đã được xóa theo yêu cầu; đánh giá ảnh thật là phần bổ sung riêng, không thay thế E2. Xem [hướng dẫn trình bày E1–E4](TRINH_BAY_E1_E4.md).

## Kiểm tra đầu vào và cách tính

- 90 file, mỗi điều kiện 30 ảnh, ba mã người P01/P02/P03.
- Hai file `even_light/P01_surprise_01.JPG` và `even_light/P01_surprise_02.JPG` trùng SHA-256. Giữ bản đầu trong thứ tự tên file, còn 89 ảnh unique; không xóa file gốc.
- `backlight/Po2_neutral_1.jpg` dùng chữ o trong mã người. Manifest giữ nguyên tên và `source_subject=Po2`, chuẩn hóa mã phân nhóm thành P02. Đây là quy ước từ tên file, không phải xác minh danh tính người trong ảnh.
- 50 file có EXIF orientation khác 1. Áp dụng EXIF trước khi tìm mặt để không đưa ảnh nằm ngang vào detector.
- 29 file có đuôi `.jpg` nhưng Pillow nhận dạng container MPO. Luồng offline lấy khung JPEG chính, không dùng các khung phụ. Đây là bổ sung của công cụ đánh giá, chưa phải thay đổi decoder API chung.
- Sau đổi chiều, chuyển RGB, thu nhỏ giữ tỷ lệ về cạnh dài tối đa 1.920 bằng LANCZOS. Không mã hóa lại JPEG; khác nhẹ với luồng FE có thể nén JPEG. Ảnh gốc không bị sửa.
- Haar yêu cầu đúng một mặt; cùng một ROI 128×128 được dùng cho hai model. Không có fallback ép toàn ảnh thành mặt khi detector thất bại.
- Lỗi ảnh/không mặt/nhiều mặt tính sai trong accuracy và false negative trong Macro F1 toàn hệ thống. Kết quả trên phần ảnh tìm được mặt được ghi riêng trong JSON, không thay thế chỉ số toàn hệ thống.
- Macro F1 luôn tính đủ bảy lớp. Chỉ số theo người/điều kiện có thể thiếu lớp hoặc rất ít mẫu; đọc cùng support và số ảnh.

## Lệnh chạy hai model hiện có

```powershell
.venv\Scripts\python -m src.evaluation.real_photos --data-dir data/real_photos --output-dir experiments/results/TEN_LUOT_MOI
```

Thay `TEN_LUOT_MOI` bằng tên chưa tồn tại. Chương trình từ chối ghi đè thư mục kết quả.

Các file đầu ra:

- `protocol.json`: model/source SHA-256, môi trường và giao thức chuẩn bị ảnh.
- `manifest.csv`: tên ảnh, nhãn, điều kiện, mã người, hash và bản trùng.
- `preparation.csv`: EXIF, định dạng nguồn, kích thước chuẩn bị, face box và lỗi.
- `predictions_lbp.csv`, `predictions_hog.csv`: dự đoán từng ảnh.
- `confusion_lbp.csv`, `confusion_hog.csv`: ma trận nhầm lẫn có cột lỗi xử lý.
- `summary.json`, `REPORT.md`: chỉ số tổng thể, theo điều kiện; JSON có thêm theo người và từng lớp.

Không có thay đổi công thức đặc trưng hoặc ghi đè `models/fer.joblib`, `models/hog_baseline.joblib`. Kết quả E1–E5 và báo cáo đã hoàn thành trước đó được giữ nguyên.

## Cách diễn giải khi đưa vào báo cáo

Đây là bộ ảnh thật bổ sung quy mô nhỏ, không phải benchmark đại diện mọi người. Điều kiện sáng lấy từ folder do người chụp cung cấp; chưa đo lux và chưa kiểm soát hết góc mặt, thiết bị, biểu cảm. Không suy ra nhân quả ánh sáng chỉ từ khác biệt điểm số giữa các folder.

Báo cáo cả lỗi đầu vào/phát hiện mặt và lỗi phân loại. Không âm thầm bỏ các ảnh khó khỏi mẫu số hoặc chọn riêng những ảnh model đoán đúng. Hai ảnh trùng được công khai loại vì trùng byte, không vì dự đoán.

## Các lượt đo ngày 02/12/2026

- `experiments/results/20261202_real_photos_frozen`: lượt chẩn đoán ban đầu, 29 MPO bị từ chối. **Không dùng làm kết quả chính.**
- [Đánh giá sau chuẩn bị MPO/EXIF](../experiments/results/20261202_real_photos_frozen_v2/REPORT.md): lượt đánh giá hai model đóng băng.
- E2 chính vẫn là [lượt cũ đã hoàn tất](../experiments/results/20261125_191312_E2/REPORT.md).
- [Phân tích lỗi ảnh thật](../experiments/results/20261202_real_photos_frozen_v2/ERROR_ANALYSIS.md): phân biệt lỗi không/nhiều box, ROI sai và nhầm lớp; có ca đã xem trực quan và thứ tự cải thiện.

### Kết quả hai model đóng băng (lượt v2)

| Điều kiện | N unique | Tìm được đúng một mặt | LBP accuracy | LBP Macro F1 | HOG accuracy | HOG Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Tất cả | 89 | 67 (75,28%) | 30,34% | 26,58% | 24,72% | 21,91% |
| Sáng đều | 29 | 25 (86,21%) | 41,38% | 39,25% | 34,48% | 29,59% |
| Sáng lệch | 30 | 25 (83,33%) | 30,00% | 20,91% | 26,67% | 21,43% |
| Ngược sáng | 30 | 17 (56,67%) | 20,00% | 16,95% | 13,33% | 13,61% |

22 lỗi detector gồm 11 ảnh không thấy mặt, 10 ảnh tìm ra hai mặt và một ảnh tìm ra ba mặt. Không suy ra ảnh thật có đúng hai/ba người chỉ từ output detector: đây có thể là phát hiện nhầm, cần xem ROI/ảnh để xác nhận.

67 ảnh được chấp nhận chỉ có nghĩa Haar trả một box; chưa xác minh toàn bộ box đúng mặt. Đã xem một ca box chỉ bao mũi–miệng, vì vậy không gọi 75,28% là recall phát hiện mặt hoặc coi toàn bộ 67 ROI là ground truth.

Trên riêng 67 ảnh detector chấp nhận, accuracy LBP là 40,30%, HOG là 32,84%. Đây là chỉ số có điều kiện trên tập con, không thay thế accuracy toàn hệ thống trong bảng.

Hai giới hạn đều rõ: detector bỏ/lọc sai nhiều ảnh, và bộ phân loại vẫn sai trên nhiều ảnh đã có ROI. LBP dự đoán neutral ở 47/89 ảnh; chưa có cơ sở kết luận nó “luôn buồn”. Trên bộ ảnh thật này LBP cao hơn HOG về tổng thể, nhưng HOG nhỉnh hơn Macro F1 ở nhóm sáng lệch; không mô tả LBP thắng mọi điều kiện hoặc mọi dữ liệu.
