# FER Lab — Nhận diện biểu cảm khuôn mặt

Ứng dụng phân loại bảy biểu cảm bằng **Spatial Uniform LBP–SVM RBF**, so sánh với **HOG–SVM RBF**. Backend FastAPI phục vụ giao diện HTML/CSS/JavaScript, upload ảnh, camera và phân tích hai model trên cùng vùng mặt.

## 1. Chạy ứng dụng

Dùng Python 3.12, chạy trong PowerShell tại thư mục gốc project:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**[Tải hai model đã huấn luyện từ Google Drive](https://drive.google.com/drive/folders/1_mXlAjPgEFiLA6ckQ1wx76UzfQm7UhkH?usp=drive_link)**, đặt đúng tên trong `models/`:

```text
models/
├── fer.joblib              # Gamma–DoG–contrast–LBP–SVM: model chính
└── hog_baseline.joblib     # HOG–SVM: model đối chứng
```

```powershell
.venv\Scripts\python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Mở [giao diện](http://127.0.0.1:8000/) hoặc [Swagger API](http://127.0.0.1:8000/docs). Dừng server bằng `Ctrl+C`. FE dùng cùng cổng backend, không cần npm hoặc server riêng.

Model không được lưu trong Git. Dùng model tải sẵn thì **không cần dataset hoặc train lại để chạy demo**. Thiếu `fer.joblib` chỉ mở được giao diện, API dự đoán trả 503. Thiếu HOG vẫn dự đoán LBP được nhưng không có baseline để so sánh. Chỉ nạp artifact joblib từ nguồn tin cậy.

Mặc định backend dùng LBP. Các biến `FER_MODEL_PATH`, `FER_FEATURE_TYPE` có thể chọn artifact/preset khác nhưng phải khớp nhau; `FER_HOG_MODEL_PATH` chỉ định baseline khi phân tích. Khởi động lại server sau khi thay model.

## 2. Sử dụng

- **Ảnh thông thường:** Haar phát hiện đúng một ứng viên mặt, cắt ROI rồi dự đoán bằng model chính. Không tìm thấy hoặc có nhiều ứng viên thì báo lỗi, không tự bỏ detector.
- **Ảnh đã cắt mặt / FER2013:** dùng toàn ảnh, bỏ Haar, chuyển xám và resize 128×128. Chỉ dùng cho ảnh đã cắt sát mặt; ảnh chữ nhật có thể bị méo khi ép vuông.
- **Dự đoán biểu cảm:** chạy model chính, không hợp nhất kết quả hai model.
- **Phân tích & so sánh:** hiện vùng mặt 128×128 thực sự dùng, các bước Gamma/DoG/contrast/LBP và kết quả LBP/HOG trên cùng ROI. HOG nạp khi cần và cache cho lần sau; thiếu baseline không làm mất kết quả chính.
- **Camera:** chụp ảnh hoặc gửi khung hình định kỳ. Realtime dùng model chính, cạnh dài tối đa 640 pixel, tối đa bốn request/giây, chỉ một request đang chờ. Đây không phải tracker 30–60 fps. Camera cần localhost hoặc HTTPS và quyền trình duyệt.

FE nhận JPEG/PNG tới 30 MiB, chuẩn bị ảnh giữ tỷ lệ với cạnh dài tối đa 1.920 pixel trước khi gửi. API trực tiếp giới hạn 5 MiB và 12 megapixel. Ảnh upload được xử lý trong bộ nhớ, không lưu vào dataset; file gốc trên máy không bị thay đổi.

Kết quả là nhãn biểu cảm, không khẳng định cảm xúc thật của người trong ảnh. Hệ thống không cung cấp xác suất tin cậy đã hiệu chuẩn.

## 3. API và thử nhanh

| Method | Endpoint | Công dụng |
|---|---|---|
| GET | `/health` | Trạng thái backend và `model_ready` |
| GET | `/api/v1/emotions` | Bảy nhãn biểu cảm |
| POST | `/api/v1/predict` | Nhận multipart `file`; trả `emotion`, `face_box`, `latency_ms` |
| POST | `/api/v1/analyze` | Cùng đầu vào, trả thêm kết quả hai model và ảnh trung gian |

Thử bằng ảnh mẫu đã có trong repo; dùng `cropped_faces=true` vì đây là mặt FER2013 48×48:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/predict?cropped_faces=true" -F "file=@src/api/static/evidence/happiness.jpg"
.venv\Scripts\python -m src.pipeline --input src/api/static/evidence/happiness.jpg --cropped-faces
```

`face_box` là tọa độ trên ảnh gửi tới backend, không nhất thiết là ảnh gốc trước khi FE chuẩn bị. Lỗi 413: vượt dung lượng; 422: ảnh không hợp lệ hoặc số ứng viên mặt khác một; 503: model chính chưa sẵn sàng.

## 4. Cấu trúc hiện tại

```text
src/                    # Tiền xử lý, LBP/HOG, SVM, API, train, đánh giá, thí nghiệm
scripts/                # Dựng/kiểm tra slides và đánh giá ROI đã kiểm tra
tests/                  # Kiểm thử Python và JavaScript
notebooks/              # Huấn luyện/chọn model trên Colab, xuất nhãn
models/                 # Hai artifact tải riêng
data/
├── raw/
│   ├── train/          # 28.709 ảnh FER2013
│   └── test/           # 7.178 ảnh FER2013
└── real_photos/        # 90 ảnh tự chụp, 89 ảnh unique
experiments/results/    # CSV, JSON, biểu đồ và báo cáo các lượt đo
report/evidence/        # Manifest và snapshot bằng chứng của báo cáo
docs/
├── main.pdf            # Báo cáo cuối
├── fer_lab_slides.html # Slides offline, ảnh nhúng trong HTML
├── images/             # Ảnh nguồn để dựng lại slides
└── source_snapshots/   # Mã nguồn lịch sử được manifest tham chiếu
```

Chỉ `raw/` và `real_photos/` đang chứa dữ liệu ảnh phục vụ nghiên cứu. Các thư mục rỗng `processed/`, `stratified/`, `sample_test/` đã được bỏ; ứng dụng không cần chúng và không tự ghi ảnh upload vào dữ liệu.

## 5. Báo cáo và kết quả đã có

| Nội dung | Nơi xem |
|---|---|
| Báo cáo cuối | [docs/main.pdf](docs/main.pdf) |
| Slides offline | [docs/fer_lab_slides.html](docs/fer_lab_slides.html) |
| LBP trên toàn bộ FER2013 test | [Báo cáo](experiments/results/20261125_165436_fer_eval/REPORT.md) |
| HOG trên cùng test | [Báo cáo](experiments/results/20261125_183000_hog_eval/REPORT.md) |
| E1 — phân tầng mức xám | [Báo cáo](experiments/results/20261125_190458_E1/REPORT.md) |
| E2 — khảo sát tham số | [Báo cáo](experiments/results/20261125_191312_E2/REPORT.md) |
| E3 — ablation | [Báo cáo](experiments/results/20261125_195717_E3/REPORT.md) |
| E4 — giảm sáng và che khuất | [Báo cáo](experiments/results/20261125_201216_E4/REPORT.md) |
| E5 — chọn cấu hình, không có ứng viên cải thiện đạt tiêu chí | [Báo cáo](experiments/results/fer_selection_v1/REPORT.md) |
| E6 — ba biến đổi ánh sáng tổng hợp | [Báo cáo 1.000 ảnh](experiments/results/20261202_E6_subset1000/REPORT.md) |
| Ảnh thật qua Haar | [Báo cáo](experiments/results/20261202_real_photos_frozen_v2/REPORT.md), [phân tích lỗi](experiments/results/20261202_real_photos_frozen_v2/ERROR_ANALYSIS.md) |
| Khung mặt đã kiểm tra | [Khung và dự đoán](experiments/results/20261203_real_photos_reviewed_roi/) |

Không cần chạy lại thí nghiệm để xem hoặc trình bày. Trên toàn bộ 7.178 test đã đo: LBP accuracy **57,84%**, Macro F1 **56,96%**; HOG accuracy **59,77%**, Macro F1 **59,85%**. Đây không phải chỉ số của E2/E3 validation hoặc E6 tập con.

E1 có C1/C2/C3 theo chỉ báo mức xám, không tương đương sáng đều/sáng lệch/ngược sáng. E4 dùng giảm sáng số và mask đen; E6 dùng ảnh gốc, giảm sáng đều, tối lệch mềm và backlight proxy trên cùng 1.000 ảnh phân tầng seed 42. Các phép tổng hợp không mô phỏng đầy đủ chiếu sáng vật lý; bộ ảnh thật là phép kiểm tra riêng. Haar có thể bỏ sót hoặc định vị sai, dù chỉ trả một box.

PDF và slides là bản trình bày đã xuất. Source LaTeX/công cụ biên dịch đã được bỏ; giữ `report/evidence/` và `docs/source_snapshots/` để đối chiếu nguồn số liệu. Muốn dựng lại slides, giữ ảnh nguồn, các file trong `scripts/` và CSV ROI hiện tại:

```powershell
.venv\Scripts\python scripts/build_fer_slides.py --output docs/fer_lab_slides.html --replace
```

## 6. Train và tái lập thí nghiệm khi cần

Nguồn FER2013 đã dùng là [phân phối Kaggle của msambare](https://www.kaggle.com/datasets/msambare/fer2013), gồm 28.709 ảnh train và 7.178 ảnh test, kích thước gốc 48×48 pixel. Giải nén vào `data/raw/train/<nhãn>/` và `data/raw/test/<nhãn>/`, giữ riêng train/test. Code chấp nhận bảy nhãn chuẩn và alias FER2013 `angry`, `happy`, `sad`.

Không phải train lại để chạy demo. Nếu chủ động tạo model mới, dùng tên output mới để giữ model gốc:

```powershell
.venv\Scripts\python -m src.training.train --data-dir data/raw/train --cropped-faces --feature-type lbp --output models/fer_new.joblib
.venv\Scripts\python -m src.training.train --data-dir data/raw/train --cropped-faces --feature-type hog --output models/hog_new.joblib
```

Đánh giá model hiện có trên cùng test:

```powershell
.venv\Scripts\python -m src.evaluation.evaluate --model models/fer.joblib --feature-type lbp --data-dir data/raw/test --cropped-faces
.venv\Scripts\python -m src.evaluation.evaluate --model models/hog_baseline.joblib --feature-type hog --data-dir data/raw/test --cropped-faces
.venv\Scripts\python -m src.evaluation.real_photos --data-dir data/real_photos
```

Các lệnh từ chối ghi đè output đã tồn tại. Lỗi xử lý được tính sai trong accuracy và false negative trong Macro F1. Chỉ số độ trễ không bao gồm mọi chi phí upload hoặc nạp model; đọc phạm vi đo trong từng báo cáo.

CLI E1–E5 có trong `src/experiments/`. E2/E3 dùng 2.800 train và 700 validation từ tập con 3.500 ảnh đã lọc trùng; không dùng test để fit. Chỉ resume đúng source/dữ liệu/môi trường/tham số, không sửa checksum để ép chạy tiếp.

Lệnh E6 tương ứng bộ kết quả đã có, **chỉ dùng nếu quá trình chưa hoàn tất hoặc cần kiểm tra checkpoint**:

```powershell
.venv\Scripts\python -m src.experiments.exp_06_synthetic_lighting --data-dir data/raw/test --max-samples 1000 --chunk-size 250 --output-dir experiments/results/20261202_E6_subset1000 --resume
```

Nếu muốn một lượt mới, đổi output sang tên chưa tồn tại và bỏ `--resume`. Không thay model hoặc số chiều đặc trưng giữa chừng.

### Google Colab

[Train LBP](notebooks/01_train_fer_colab.ipynb) · [Train HOG](notebooks/02_train_hog_baseline_colab.ipynb) · [Chọn cấu hình](notebooks/02_select_fer_colab.ipynb) · [Xuất nhãn test](notebooks/03_label_fer_test.ipynb).

```powershell
.venv\Scripts\python -m src.training.package_colab --output .tmp/fer_colab_current.zip
```

Notebook nhận ZIP code + ảnh train, tạo môi trường Python riêng theo manifest và lưu model hoàn tất vào Drive. SVM chạy CPU, chọn GPU không tự tăng tốc; ngắt giữa SVC.fit không có checkpoint nội bộ. Cài Python/dependency trên Colab cần mạng; ứng dụng local không tự tải dữ liệu hoặc model.

## 7. Kiểm thử

```powershell
.venv\Scripts\python -m pytest tests/ -q
node --test tests/frontend.test.cjs tests/evidence.test.cjs
.venv\Scripts\python -m ruff check src tests
.venv\Scripts\python -m pip check
```

Test dùng dữ liệu tổng hợp để kiểm tra code, không thay thế benchmark biểu cảm. Kiểm thử JavaScript dùng DOM giả lập; camera và bố cục cần kiểm tra trong trình duyệt thật. Các thư mục agent, môi trường, cache và dữ liệu/model cá nhân không cần đóng gói vào ZIP source ứng dụng.
