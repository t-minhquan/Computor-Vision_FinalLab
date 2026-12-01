# Refactor FER — giữ nguyên kết quả và tài liệu minh họa

- **Motivation/Background**: Helper nghiên cứu nằm rải rác trong các CLI, ảnh báo cáo nằm trong thư mục tạm.
- **Purpose**: Dọn phụ thuộc và file thử một lần mà không đổi nội dung bài làm.
- **Overview Pipeline**: Lưu mốc hash/đặc trưng → tách helper → bảo toàn ảnh → kiểm thử → dọn cache.
- **Detailed Plan**: Thay đổi, danh sách xóa, tính tương thích và kiểm chứng bên dưới.
- **References**: [README](../README.md), [kiến trúc](../PIPELINE_ARCHITECTURE.md), [ảnh demo](images/demo/README.md).
- **Created**: 2026-11-26T09:10:00+07:00
- **Last Updated**: 2026-11-26T09:19:49+07:00

## Thay đổi

- `src/experiment_utils.py` chứa đọc ảnh có kiểm tra đường dẫn, phân tầng ánh sáng, chia train/validation, tính chỉ số, hash và JSON/CSV. Các hàm được chuyển nguyên logic; không đổi seed/nhãn/ngưỡng/cách loại trùng.
- E1–E5 và chẩn đoán import helper trực tiếp; không còn mượn helper từ CLI thí nghiệm khác. Mô-đun chung và model selection không import Matplotlib.
- Giữ riêng `write_csv` tạo file độc quyền và `save_csv` thay file nguyên tử. Giữ kiểm tra dữ liệu, checksum, checkpoint và chống ghi đè.
- Ba notebook train truyền `MPLBACKEND=Agg` cho subprocess. Backend của kernel không bị thay đổi; notebook gán nhãn giữ nguyên.
- Thêm ignore cho cache `features_*.npy` dung lượng lớn trong kết quả; không bỏ qua vector chẩn đoán có tên `*_features.npy`.

## Bảo toàn ảnh và các file xóa

38 ảnh PNG/JPEG/WebP ở cấp đầu của `.tmp` đã chuyển sang `docs/images/demo`, có mục lục phân biệt screenshot và ảnh đầu vào. SHA-256 khớp trước/sau, không nén lại hoặc resize. Ảnh trong thư mục con của `.tmp` và toàn bộ ảnh/biểu đồ trong kết quả thí nghiệm giữ nguyên.

Đã bỏ đúng các script một lần:

- `download_data.py`: tải dữ liệu với đường dẫn máy cố định; nguồn và cách đặt FER2013 được ghi trong README.
- `.tmp/build_label_notebook.py`: sản phẩm `notebooks/03_label_fer_test.ipynb` được giữ.
- `.tmp/fix_selection_notebook.py`: notebook chọn cấu hình đã hoàn chỉnh, được giữ.
- `.tmp/create_playful_assets.py`: SVG đã tạo vẫn giữ trong FE và có kiểm thử.
- `.tmp/run_selection_smoke.py`: luồng chọn cấu hình được kiểm tra bằng test; kết quả smoke trong `.tmp/selection_smoke` vẫn giữ.

Cache Python/pytest/ruff có thể tạo lại được được dọn sau kiểm chứng. Không xóa `.tmp` nguyên thư mục, ZIP Colab, profile trình duyệt, `.venv`, dữ liệu, model, kết quả, script kiểm tra trình duyệt hoặc quy tắc agent.

## Tương thích

API, giao diện, camera/realtime, preset và lệnh CLI giữ nguyên. Các import nội bộ của helper chuyển sang `src.experiment_utils`; không giữ wrapper trùng chỉ để re-export từ CLI cũ.

Ba ZIP Colab hiện có là snapshot của code trước refactor, được bảo toàn. Khi cần code mới, tạo ZIP tên mới. Không ghi đè ZIP hoặc protocol cũ. E5 từ chối resume nếu hash source khác; đây là cơ chế bảo vệ được giữ nguyên. Kết quả hoàn tất, gồm `fer_selection_v1` không có ứng viên tốt hơn, vẫn đọc được và dùng cho báo cáo.

## Kiểm chứng

> **5W1H**: What: tính bất biến của file và đặc trưng; Why: chứng minh refactor không đổi bài toán; When: 26/11/2026, mốc lưu trước sửa; Where: máy local, `.tmp/refactor_before.json` và `.tmp/refactor_verified.json`; Who: dự án FER; How: so SHA-256 file và bytes của vector trên 7 ảnh cố định × 4 preset, so trực tiếp phân tầng và split của fixture cố định. Đây là kiểm tra hồi quy, không phải đo accuracy mới.

Đã đối chiếu hai lần 361 file được bảo vệ (model, kết quả, FE, ZIP và cấu hình/index được ghi nhận), 28 vector đặc trưng và 38 ảnh chuyển chỗ: tất cả khớp mốc ban đầu. Phân tầng và split cố định cũng giống nhau. Không train lại hoặc ghi đè model.

- `python -m pytest -q`: 91 passed; còn một warning deprecation httpx/Starlette đã có từ trước.
- `node --test tests/frontend.test.cjs tests/evidence.test.cjs`: 34 passed.
- `python -m ruff check src tests`: passed.
- 10 CLI train/package/evaluate/diagnose/export-labels/E1–E5 chạy `--help` thành công với backend Agg.
- Toàn bộ notebook biên dịch được; test đóng gói dữ liệu nhỏ xác nhận ZIP có module chung.
- Liên kết local của bốn tài liệu cập nhật đều trỏ tới file/thư mục tồn tại.

Các script kiểm tra trình duyệt còn giữ được sửa đường dẫn đọc ảnh ngang/dọc sang nơi mới; đường dẫn ảnh dự phòng của script dựng slide cũng được cập nhật. Không chạy lại script chụp để ghi đè ảnh đã lưu cho báo cáo. Không tải dữ liệu, cài dependency hoặc truy cập mạng ngoài trong lần refactor.
