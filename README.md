# Ứng dụng nhận diện cảm xúc khuôn mặt

- **Motivation/Background**: Xây dựng backend cho đề tài FER dưới ánh sáng không đồng đều.
- **Purpose**: Hướng dẫn chạy giao diện thử ảnh, huấn luyện và gọi API nhận diện 7 cảm xúc.
- **Overview Pipeline**: JPEG/PNG → Haar Cascade → Gamma → DoG → chuẩn hóa tương phản → Spatial-LBP → SVM.
- **Detailed Plan**: Cài đặt, API, dữ liệu huấn luyện, kiểm thử và giới hạn hiện tại.
- **References**: [Đề tài](DE_TAI_FACEID_EMOTION.md), [kiến trúc](PIPELINE_ARCHITECTURE.md), [FastAPI upload](https://fastapi.tiangolo.com/tutorial/request-files/), [giới hạn request](https://fastapi.tiangolo.com/advanced/request-body-limits/).
- **Created**: 2026-11-23T23:23:17+07:00
- **Last Updated**: 2026-12-02

---

**Ảnh cho báo cáo:** xem [mục lục ảnh giao diện](docs/images/demo/README.md). 38 ảnh trước đây nằm trực tiếp trong `.tmp` đã chuyển sang đó, giữ nguyên tên và chất lượng. Biểu đồ, ảnh trung gian và kết quả trong `experiments/results` không thay đổi.

**Sau refactor:** các hàm nghiên cứu dùng chung nằm trong [experiment_utils.py](src/experiment_utils.py); các lệnh CLI và thuật toán giữ nguyên. Các ZIP Colab hiện có được giữ làm snapshot code cũ. Muốn đóng gói code refactor, dùng tên mới như `.tmp/fer2013_refactored_colab.zip`, không ghi đè gói trước. E5 kiểm tra hash source nên không resume lượt cũ bằng code đã thay đổi; vẫn đọc được kết quả cũ và không sửa protocol để bỏ qua kiểm tra. Xem [ghi nhận refactor](docs/REFACTOR.md).

## 1. Cài đặt và chạy

### Tải model đã huấn luyện

**[Tải hai model từ Google Drive](https://drive.google.com/drive/folders/1_mXlAjPgEFiLA6ckQ1wx76UzfQm7UhkH?usp=drive_link)** rồi đặt trực tiếp vào thư mục `models/` ở gốc project, giữ đúng tên:

```text
models/
├── fer.joblib
└── hog_baseline.joblib
```

| File | Vai trò |
|---|---|
| `fer.joblib` | Model chính LBP–SVM, cần cho dự đoán ảnh và camera/realtime |
| `hog_baseline.joblib` | Baseline HOG–SVM, cần để dùng đầy đủ chức năng **Phân tích & so sánh** |

Các file model không được theo dõi trong Git; clone repo chưa bao gồm model. **Dùng model tải sẵn thì không cần huấn luyện lại hoặc tải dataset để chạy demo.** Nếu thiếu model chính, backend vẫn mở được giao diện nhưng không dự đoán được; thiếu HOG thì dự đoán LBP vẫn dùng được. Chỉ nạp artifact từ nguồn tin cậy.

### Cài môi trường và khởi động

Dùng Python 3.12, chạy lệnh từ thư mục gốc dự án trên PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Mở [giao diện thử ảnh](http://127.0.0.1:8000/) để chọn JPEG/PNG, xem trước và nhận diện cảm xúc. Frontend dùng HTML/CSS/JavaScript thuần, chạy cùng backend; không cần npm hoặc cổng riêng. Nếu server đang chạy từ trước khi cập nhật, dừng bằng Ctrl+C rồi chạy lại lệnh uvicorn trên.

Giao diện hiển thị trạng thái model, kết quả tiếng Việt, thời gian xử lý và vùng mặt. Khi chưa có model, bạn vẫn xem trước ảnh được nhưng nút nhận diện bị khóa; tải model theo hướng dẫn trên (hoặc tự huấn luyện), khởi động lại backend rồi nhấn **Kiểm tra lại**. Backend thiếu model trả HTTP 503. [Swagger UI](http://127.0.0.1:8000/docs) vẫn dùng được để thử API. Chỉ cần [requirements.txt](requirements.txt) khi chạy ứng dụng, [requirements-dev.txt](requirements-dev.txt) thêm công cụ kiểm thử.

**Phân tích & so sánh:** chọn ảnh hoặc chụp ảnh rồi quay về tab Nhận diện, chọn đúng loại ảnh và nhấn nút này. Giao diện hiện mặt 128×128 thực sự dùng để dự đoán, Gamma/DoG/contrast/bản đồ LBP và kết quả model chính cạnh HOG trên cùng ROI. Các bước không dùng trong preset được ghi rõ là bỏ qua. HOG được nạp một lần khi phân tích đầu tiên; thiếu/sai baseline vẫn xem được pipeline chính. Không áp dụng phần phân tích này cho realtime. Xem [API và giới hạn](docs/ANALYSIS_DEMO.md).

Chọn hoặc kéo thả một ảnh, chọn **Ảnh thông thường** (phát hiện mặt) hoặc **Ảnh đã cắt khuôn mặt / FER2013** (dùng toàn ảnh), rồi nhấn **Dự đoán biểu cảm**. Nút **Xóa ảnh** đưa về trạng thái ban đầu; có thể chọn ảnh khác ngay cả khi đang xử lý. Đổi ảnh hoặc loại ảnh sẽ hủy chờ yêu cầu cũ và bỏ qua phản hồi cũ. Lỗi từ backend được giữ nguyên cùng hướng dẫn tiếng Việt; lỗi kết nối cho phép thử lại. Chỉ hiện thời gian và vùng xử lý khi phản hồi có dữ liệu, không hiển thị xác suất tự suy diễn.

**Chụp bằng camera:** nhấn nút tương ứng, cấp quyền trình duyệt rồi chọn **Chụp và dùng ảnh**. Ảnh chụp tự chọn chế độ ảnh thông thường; nhấn **Dự đoán biểu cảm** để gửi ảnh. Không gửi video hoặc âm thanh. Camera tắt sau khi chụp, đóng camera, chọn ảnh khác, chuyển tab ứng dụng hoặc ẩn/rời trang. Camera cần localhost/127.0.0.1 hoặc HTTPS; truy cập bằng IP mạng LAN qua HTTP có thể không dùng được.

**Camera realtime:** khi mô hình sẵn sàng, nhấn **Camera realtime** để mở camera và tự gửi các khung hình JPEG đến API nhận diện. Khung hình giữ tỉ lệ, cạnh dài tối đa 640 px, tối đa 4 lần/giây và chỉ có một request đang chờ. Khung quanh mặt, nhãn tiếng Việt và bảng kết quả tự cập nhật. Không thu âm hoặc lưu video/ảnh. Mất mặt hoặc nhiều mặt sẽ ẩn kết quả và tiếp tục tìm; lỗi mạng/timeout/model sẽ dừng gửi, giữ camera mở để chụp hoặc nhấn **Thử lại realtime**. **Chụp và dùng ảnh** dừng realtime và chuyển về luồng ảnh tĩnh. Đóng/chuyển tab/ẩn trang/chọn ảnh khác dừng cả camera và vòng nhận diện. Khung/nhãn quá 1 giây được ẩn để tránh bám vị trí cũ. Đây là nhận diện định kỳ có độ trễ theo máy, không phải theo dõi 30–60 fps; Haar vẫn có thể mất mặt khi quay nghiêng, che mặt hoặc thiếu sáng.

**Tự chuẩn bị ảnh:** FE nhận JPEG/PNG tối đa 30 MiB, thu nhỏ ảnh lớn với cạnh dài tối đa 1920 px và giữ tỉ lệ, không phóng lớn ảnh nhỏ. Ảnh cần thu nhỏ/nén được chuyển JPEG; JPEG được chuẩn hóa chiều xoay EXIF trước khi gửi, PNG nhỏ trong giới hạn được giữ nguyên. Giao diện hiển thị kích thước và dung lượng của bản gửi; preview và khung mặt cùng dùng bản này. File gốc trên máy không thay đổi. API trực tiếp vẫn giới hạn 5 MiB và 12 megapixel.

## 2. API

**Chẩn đoán và cải thiện accuracy:** xem [đối chiếu PDF/quy trình](docs/PDF_ALIGNMENT_AND_IMPROVEMENT.md). CLI `python -m src.evaluation.diagnose --input anh.jpg` xuất mặt 128×128, ảnh trung gian và dự đoán theo hai chế độ. [Notebook chọn model](notebooks/02_select_fer_colab.ipynb) gọi `src.experiments.exp_05_model_selection`, so sánh 9 cấu hình LBP/SVM và một HOG trên cùng validation; checkpoint theo cấu hình, không thay model ứng dụng. Cần tạo ZIP mới bằng `python -m src.training.package_colab --output .tmp/fer2013_selection_colab.zip`; ZIP train cũ thiếu preset/script mới.

| Method | Endpoint | Kết quả |
| :--- | :--- | :--- |
| GET | `/` | Giao diện thử nhận diện từ ảnh |
| GET | `/health` | `status` và `model_ready` |
| GET | `/api/v1/emotions` | Danh sách 7 nhãn cảm xúc |
| POST | `/api/v1/predict` | Multipart có trường `file`; trả `emotion`, `face_box`, `latency_ms` |
| POST | `/api/v1/analyze` | Cùng input/chế độ cropped; trả ảnh pipeline PNG base64 và kết quả model chính/HOG trên cùng ROI |
| GET | `/api/v1/system` | Tên CPU/GPU, thiết bị xử lý, RAM/VRAM tiến trình đang chiếm, phiên bản thư viện |
| POST | `/api/v1/benchmark?runs=20` | Chạy dự đoán N lần (1–100) trên một ảnh; trả mean/median/p95/min/max ms, thời gian từng bước, ảnh/giây, RAM/VRAM |

**Phần cứng & tài nguyên:** `/predict` và `/analyze` trả thêm `resources` (thiết bị xử lý, `server_ms`, RAM tiến trình và thay đổi sau request, RAM đỉnh, VRAM riêng/chia sẻ); `/predict` có thêm `timings_ms` (giải mã, tìm mặt, đặc trưng, SVM). Tab **Hệ thống** trên web (hoặc `/?tab=system`) hiển thị các số liệu này, lịch sử request và benchmark. Khi khởi động, server in một dòng `[FER] Thiết bị xử lý: ...` (tắt bằng `FER_LOG_HARDWARE=0`); xem báo cáo ở terminal bằng `python -m src.hardware` (thêm `--json` nếu cần). Pipeline chạy trên CPU (OpenCV + scikit-learn), nên VRAM tiến trình ≈ 0 MB; VRAM được đo qua bộ đếm *GPU Process Memory* của Windows, không cần cài thêm thư viện.

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/predict -F "file=@data/sample_test/face.jpg"
```

Ví dụ cấu trúc phản hồi, không phải kết quả đã đo:

```json
{
  "emotion": "happiness",
  "face_box": {"x": 120, "y": 80, "width": 160, "height": 160},
  "latency_ms": 25.0
}
```

`face_box` dùng tọa độ pixel trên ảnh gửi đến API (bản đã chuẩn bị nếu dùng FE); `latency_ms` đo giải mã ảnh, phát hiện mặt, trích đặc trưng và dự đoán, không gồm thời gian upload. Không xuất xác suất chưa được hiệu chuẩn.

**Khi thử ảnh FER2013 hoặc ảnh mặt đã cắt sẵn:** bật **Ảnh đã cắt mặt (FER2013)** trên giao diện. API tương ứng là `POST /api/v1/predict?cropped_faces=true`. Chế độ này dùng nguyên vùng ảnh, chuyển xám và resize giống lúc train; không chạy Haar hoặc xác minh ảnh có đúng một mặt. `face_box` khi đó là toàn ảnh. Không bật cho ảnh toàn cảnh hoặc ảnh có nhiều người. Ảnh upload thông thường vẫn dùng chế độ mặc định để phát hiện và cắt mặt; không tự động bỏ qua detector khi không tìm thấy mặt.

CLI cũng hỗ trợ ảnh đã cắt:

```powershell
.venv\Scripts\python -m src.pipeline --input data/sample_test/face.jpg --cropped-faces
```

- 413: ảnh lớn hơn 5 MiB hoặc request lớn hơn 5 MiB + 64 KiB cho multipart.
- 422: thiếu trường `file`, ảnh lỗi, không phải JPEG/PNG, trên 12 megapixel, không có mặt hoặc nhiều mặt.
- 503: chưa có model đã huấn luyện. Trạng thái này được kiểm tra trước khi giải mã ảnh.
- Request chỉ nhận một file, không có trường văn bản. Backend không lưu ảnh upload và tên file không dùng để tạo đường dẫn.

## 3. Chuẩn bị dữ liệu và huấn luyện

Nguồn dữ liệu đang dùng: FER2013 trên Kaggle, dataset ID `msambare/fer2013`. Tải và giải nén thủ công để có `data/raw/train/<nhãn>/` và `data/raw/test/<nhãn>/`, giữ riêng hai tập. Script tải một lần `download_data.py` với đường dẫn máy cố định đã được bỏ; ứng dụng không tự tải dữ liệu, không cần thêm KaggleHub vào thư viện runtime. Lần refactor không thay đổi ảnh đang có.

**Với FER2013 đã giải nén vào thư mục dữ liệu thô:** giữ nguyên hai thư mục `train` và `test`, chạy trực tiếp:

```powershell
.venv\Scripts\python -m src.training.train --data-dir data/raw/train --cropped-faces
```

Script chấp nhận tên lớp FER2013 `angry`, `happy`, `sad` và map về nhãn ứng dụng `anger`, `happiness`, `sadness`; các nhãn còn lại giữ nguyên. Cờ `--cropped-faces` dùng ảnh mặt đã cắt sẵn, chuyển xám và resize về 128×128, bỏ Haar trong lúc train. Không dùng cờ này cho ảnh toàn cảnh chưa cắt mặt. API dùng cùng bước chuẩn bị ảnh với train khi chọn chế độ ảnh đã cắt; chế độ ảnh upload thông thường vẫn dùng Haar.

Lệnh không sửa hoặc sao chép dữ liệu thô, chỉ huấn luyện từ phần train. Giữ phần test để đánh giá sau, không trộn vào train. Đây là cấu hình mặc định để chạy demo; dùng E2 bên dưới để khảo sát tham số trên split phát triển. Việc resize ảnh 48×48 không khôi phục chi tiết đã mất.

Thư mục [dữ liệu thô](data/raw/) giữ nguyên ảnh gốc. Chuẩn bị [tập train](data/processed/train/) với đúng 7 thư mục con:

```text
train/
├── neutral/
├── happiness/
├── sadness/
├── surprise/
├── anger/
├── disgust/
└── fear/
```

Mỗi lớp cần ít nhất hai ảnh JPEG/PNG có đúng một mặt phát hiện được. Đây chỉ là điều kiện chạy thuật toán, không đủ để bảo đảm chất lượng model. Nhãn lấy từ tên thư mục; ảnh lỗi hoặc không đúng số mặt khiến lệnh dừng và nêu tên ảnh để sửa, không âm thầm bỏ mẫu.

Chia người/phiên chụp trước khi tạo biến thể ánh sáng. Chỉ đưa phần huấn luyện của tập phát triển vào lệnh dưới; giữ [validation](data/processed/validation/) để chọn tham số và [evaluation](data/processed/evaluation/) để đánh giá cuối. Backend chưa tự chia tập hoặc tải RAF-DB.

```powershell
.venv\Scripts\python -m src.training.train --data-dir data/processed/train
.venv\Scripts\python -m src.pipeline --input data/sample_test/face.jpg
```

Model mặc định lưu cục bộ trong [thư mục model](models/), tên `fer.joblib`. Lệnh từ chối ghi đè model cũ. Muốn lưu lần chạy khác, dùng `--output models/fer_run2.joblib`. Chọn model khác cho API rồi khởi động lại:

```powershell
$env:FER_MODEL_PATH = (Resolve-Path models/fer_run2.joblib).Path
.venv\Scripts\python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Chỉ nạp model joblib do mình huấn luyện hoặc tin cậy: định dạng này có thể thực thi mã khi đọc. API không nhận upload model. Model sai định dạng hoặc sai phiên bản đặc trưng khiến startup thất bại; đường dẫn `FER_MODEL_PATH` không tồn tại cũng báo lỗi.

Lệnh huấn luyện dùng SVM RBF với `C=10`, `gamma=scale`, trọng số lớp cân bằng. E2 khảo sát tham số tiền xử lý/LBP bằng CLI riêng bên dưới; không tự đổi cấu hình mặc định của lệnh train. Model lưu phiên bản đặc trưng để kiểm tra tương thích khi nạp. Lệnh in số mẫu mỗi lớp, không tuyên bố độ chính xác từ dữ liệu train.

## 4. Đánh giá toàn bộ tập test

Dùng model đã train để chạy mọi ảnh trong thư mục test, không huấn luyện hoặc tinh chỉnh tham số:

```powershell
.venv\Scripts\python -m src.evaluation.evaluate --model models/fer.joblib --data-dir data/raw/test --cropped-faces
```

Cần giữ `--cropped-faces` với FER2013 để xử lý ảnh giống lúc train. Script [đánh giá](src/evaluation/evaluate.py) in tiến độ mỗi 50 ảnh và tạo thư mục kết quả riêng theo thời gian trong [experiments/results](experiments/results/). Có thể chỉ định thư mục mới bằng `--output-dir`; lệnh từ chối ghi đè kết quả cũ.

- `summary.json`: Accuracy, Macro-F1, Weighted-F1, số ảnh lỗi, thời gian xử lý và thông tin môi trường/model.
- `classification_report.csv`: Precision, Recall, F1 và số ảnh từng lớp.
- `confusion_matrix.csv`: Hàng là nhãn thật, cột là dự đoán; có thêm cột lỗi xử lý nếu cần.
- `predictions.csv`: Tên ảnh, nhãn thật/dự đoán, đúng/sai, độ trễ hoặc lỗi; ghi dần khi chạy.
- `REPORT.md`: Báo cáo đọc trực tiếp với bảng chỉ số và ma trận nhầm lẫn.

Accuracy tính trên **toàn bộ ảnh**, gồm cả ảnh không xử lý được như một dự đoán sai. Macro-F1 dùng đủ bảy lớp; ảnh lỗi vẫn tạo false negative cho lớp thật. Độ trễ chỉ tính các lần pipeline thành công, không gồm đọc file hoặc nạp model. Đây là đánh giá tổng thể trên thư mục được chỉ định, chưa phải baseline hoặc E1–E4 phân tầng ánh sáng. Không dùng ảnh train để kết luận khả năng tổng quát hóa.

## 5. Baseline HOG + SVM

Baseline dùng ảnh xám 128×128 trực tiếp, không chạy Gamma, DoG hoặc chuẩn hóa tương phản của phương pháp đề xuất. HOG dùng cell 16×16, block 32×32, stride 16×16, 9 hướng, L2-Hys và tắt gamma của OpenCV; tổng 1.764 đặc trưng. Cấu hình này được cố định trước khi đánh giá, không chọn theo điểm test. SVM giữ cùng chính sách với LBP: kernel RBF, `C=10`, `gamma=scale`, trọng số lớp cân bằng. [HOG OpenCV](https://docs.opencv.org/4.12.0/d5/d33/structcv_1_1HOGDescriptor.html).

**Train trên máy:**

```powershell
.venv\Scripts\python -m src.training.train --data-dir data/raw/train --cropped-faces --feature-type hog --output models/hog_baseline.joblib
```

**Đánh giá trên cùng tập test:**

```powershell
.venv\Scripts\python -m src.evaluation.evaluate --model models/hog_baseline.joblib --feature-type hog --data-dir data/raw/test --cropped-faces
```

Train mặc định với `--feature-type hog` cũng lưu tên model riêng `hog_baseline.joblib`; không ghi đè model LBP. Trích đặc trưng báo tiến độ mỗi 500 ảnh và SVM in log LIBSVM. Log không phải phần trăm fit hoặc khả năng resume. Train toàn bộ vẫn có thể lâu; chọn GPU không tự tăng tốc SVC.

**Train trên Colab:** mở [notebook baseline](notebooks/02_train_hog_baseline_colab.ipynb), upload gói baseline mới rồi chạy từng ô. Gói ZIP LBP cũ không chứa code HOG, nên cần gói mới; tạo lại bằng lệnh sau nếu cần:

```powershell
.venv\Scripts\python -m src.training.package_colab --output .tmp/fer2013_hog_colab.zip
```

Notebook dùng thư mục Colab riêng và lưu model hoàn tất vào `MyDrive/FER_Lab/HOG_Baseline`. Tải model về thư mục model local với tên `hog_baseline.joblib`, rồi dùng lệnh đánh giá trên. Nếu gói ZIP đã tồn tại, đổi tên `--output` để giữ bản cũ.

So sánh `summary.json` và báo cáo từng lớp của hai lần đánh giá: cùng danh sách ảnh, nhãn và chế độ `--cropped-faces`, không điều chỉnh tham số từ kết quả test. Báo cáo mới ghi cả loại/phiên bản đặc trưng và tham số SVM. Baseline HOG là mốc so sánh toàn pipeline; để khẳng định đóng góp riêng của chuẩn hóa ánh sáng vẫn cần ablation LBP có/không chuẩn hóa và E1–E4 theo tầng ánh sáng.

Baseline hiện phục vụ CLI train/đánh giá. Backend FE giữ model LBP; không đổi `FER_MODEL_PATH` sang HOG vì backend mặc định dùng đặc trưng LBP và sẽ từ chối model không khớp.

### E1: đánh giá theo ba tầng ánh sáng

Cài thư viện phân tích bằng `.venv\Scripts\python -m pip install -r requirements-dev.txt`, rồi chạy:

```powershell
.venv\Scripts\python -m src.experiments.exp_01_illumination --data-dir data/raw/test --hog-results experiments/results/20261125_183000_hog_eval --lbp-results experiments/results/20261125_165436_fer_eval
```

[Script E1](src/experiments/exp_01_illumination.py) dùng lại `predictions.csv` và `summary.json` của hai lần đánh giá, không train hoặc nạp model. Giữ nguyên ảnh test từ lúc đánh giá; script kiểm tra danh sách file, nhãn và số liệu nhưng các CSV cũ không có hash ảnh để xác minh nội dung ảnh chưa đổi.

Kết quả nằm trong thư mục mới `experiments/results/<timestamp>_E1`: `REPORT.md`, chỉ số Accuracy/Macro-F1 theo tầng, phân bố lớp, CSV từng ảnh, biểu đồ, ảnh mẫu và tối đa ba ca HOG sai. Ngưỡng lấy nguyên từ đề cương: C1 có std ≤ 25 và pixel tối < 40 chiếm ≤ 5%; C3 có std > 50 hoặc pixel tối chiếm > 25%; C2 là phần còn lại. Đo trước chuẩn hóa ánh sáng trên ảnh xám 128×128.

Đây là phân tầng bằng chỉ báo gần đúng. Tóc, nền, góc mặt và mờ cũng ảnh hưởng chỉ báo; cần kiểm tra ảnh mẫu trước khi quy lỗi cho ánh sáng. Tầng rỗng hoặc thiếu lớp được báo rõ, không đổi ngưỡng để ép kết quả giảm.

### E2: khảo sát tham số trên validation

**Xem và trình bày E1–E4:** [mục lục báo cáo, biểu đồ, ảnh minh họa và ý chính](docs/TRINH_BAY_E1_E4.md). **Ảnh thật bổ sung (02/12/2026):** đánh giá hai model hiện có chạy riêng bằng `python -m src.evaluation.real_photos`, không cần train lại; xem [giao thức, kết quả và lệnh chạy](docs/REAL_PHOTOS.md). Phần E2 mở rộng đã được gỡ, E2 cũ giữ nguyên.

```powershell
.venv\Scripts\python -m src.experiments.exp_02_parameters --train-dir data/raw/train --max-samples 3500
```

[Script E2](src/experiments/exp_02_parameters.py) khảo sát **9 cấu hình**, mỗi lần thay một yếu tố so với reference: Gamma 0.1/0.2/0.5/1; DoG sigma1 1/1.5/2 với sigma2=4; DoG sigma2 2/4/8 với sigma1=1; uniform Spatial LBP (P=8,R=1)/(P=16,R=2). Giữ SVM RBF C=10, gamma=scale, class_weight=balanced. Mỗi cấu hình fit một SVM riêng; không dùng model đã train toàn bộ dữ liệu để đánh giá validation tách từ chính tập đó.

Mặc định chọn mẫu phân tầng 3.500 ảnh từ thư mục train, rồi chia train/validation 80/20 với seed 42. Loại file trùng byte và file trùng byte nhưng nhãn mâu thuẫn trước khi chia; lưu split, hash ảnh và danh sách loại để kiểm tra. Không đọc thư mục test. Dùng `--max-samples 0` để khảo sát toàn bộ dữ liệu phát triển; lượt này sẽ lâu hơn đáng kể. Không có subject ID nên chưa bảo đảm tách người giữa hai phần.

Thư mục kết quả mới `experiments/results/<timestamp>_E2` chứa `REPORT.md`, `metrics.csv`, dự đoán và checkpoint từng cấu hình, biểu đồ Accuracy/Macro-F1, kết quả validation theo tầng E1 và ảnh trung gian của cùng một ảnh validation. DoG giữ dấu khi hiển thị; bản đồ LBP biểu diễn chỉ số bin.

Có thể dừng và chạy tiếp bằng đường dẫn thư mục kết quả đã tạo:

```powershell
.venv\Scripts\python -m src.experiments.exp_02_parameters --train-dir data/raw/train --max-samples 3500 --output-dir experiments/results/<timestamp>_E2 --resume
```

Giữ nguyên `--max-samples`, dữ liệu và môi trường khi resume. Cấu hình hoàn tất được dùng lại sau kiểm tra; cấu hình đang fit lúc ngắt phải chạy lại. Hai model phục vụ ứng dụng không bị ghi đè. Kết quả tập con là khảo sát ban đầu, chưa phải kết quả test cuối hoặc cấu hình tối ưu tổ hợp.

Lượt khảo sát local đã hoàn tất cả 9 cấu hình: [báo cáo E2](experiments/results/20261125_191312_E2/REPORT.md), [CSV chỉ số](experiments/results/20261125_191312_E2/metrics.csv). Giao thức, seed, split và giới hạn được ghi trong báo cáo; các số validation này không so trực tiếp với test E1 của model train toàn bộ dữ liệu.

### E3: đo đóng góp từng thành phần

```powershell
.venv\Scripts\python -m src.experiments.exp_03_ablation --e2-results experiments/results/20261125_191312_E2
```

[Script E3](src/experiments/exp_03_ablation.py) lấy nguyên split phát triển của E2 và kiểm tra hash từng ảnh. Mốc `full` giữ Gamma=0.2, DoG=(1,4), Spatial LBP P=8/R=1; dùng lại dự đoán tham chiếu E2 sau khi kiểm tra danh sách ảnh, nhãn, checksum và chỉ số. Không thay mốc bằng cấu hình thắng validation E2.

Ba lượt mới fit SVM riêng với cùng C=10, gamma=scale, class_weight=balanced: `no_dog` bỏ riêng DoG; `no_illumination` bỏ Gamma/DoG/contrast; `global_lbp` giữ chuẩn hóa nhưng dùng histogram LBP toàn ảnh 59 bins thay cho 64 ô. SVM tự tính giá trị số gamma=scale theo từng biểu diễn, được ghi rõ trong giới hạn thực nghiệm.

Thư mục `experiments/results/<timestamp>_E3` chứa báo cáo, biểu đồ, ảnh/đặc trưng trung gian, chỉ số theo tầng E1, CSV dự đoán, chênh lệch Accuracy/Macro-F1 so với full và checkpoint từng biến thể. Chạy tiếp bằng cùng `--e2-results` và `--resume --output-dir <thư_mục_E3>`. Nếu ngắt giữa fit, chỉ lượt chưa hoàn tất cần chạy lại. Đây là ablation trên split phát triển đã dùng trong E2, chưa phải đánh giá test độc lập.

[Lượt E3 local đã hoàn tất](experiments/results/20261125_195717_E3/REPORT.md): đủ full và ba ablation trên cùng 2.800 train / 700 validation, có ảnh trung gian và phân tích tương tác của Gamma/DoG/contrast.

### E4: kiểm tra giới hạn khi giảm sáng và tăng vùng tối

```powershell
.venv\Scripts\python -m src.experiments.exp_04_failure --data-dir data/raw/test --max-samples 350
```

[Script E4](src/experiments/exp_04_failure.py) lấy mẫu test phân tầng với seed 42, giữ cùng ảnh cho HOG/LBP và mọi mức suy giảm. Dùng model `models/hog_baseline.joblib` và `models/fer.joblib`, không fit hoặc chỉnh tham số từ test. Mỗi model được nạp riêng để giảm bộ nhớ. Ảnh được chuẩn bị theo chế độ cropped_faces trước khi biến đổi.

Hai chuỗi khảo sát độc lập: (1) hạ mean grayscale xuống **không vượt** 20/15/10/5/2/0 bằng nhân hệ số ≤1 rồi floor về uint8; (2) che đen bên trái 25/50/75/90/100% diện tích, so với gốc 0%. Không tăng sáng ảnh vốn tối hơn cap. Vùng che dùng số cột làm tròn, nên 90% tương ứng 115/128 cột. Đây là biến đổi pixel có kiểm soát, không phải lux hoặc mô phỏng cảm biến/phơi sáng thực.

Kết quả `experiments/results/<timestamp>_E4` có báo cáo, hai đường suy giảm cho Accuracy/Macro-F1, ảnh minh họa, ca từ đúng thành sai, CSV từng ảnh, mức xám thực đo và checkpoint từng model/điều kiện. Mean=0 và che=100% cho cùng ảnh đen; nhãn dự đoán cố định được dùng chung, nhưng mọi ảnh và nhãn tham chiếu vẫn được tính trong chỉ số. Accuracy còn lại ở ảnh đen phản ánh cơ cấu nhãn, không chứng minh nhận diện được biểu cảm.

Dùng `--max-samples 0` để đánh giá toàn bộ test; sẽ lâu hơn. Có thể chạy tiếp bằng cùng tham số và `--resume --output-dir <thư_mục_E4>`. Resume kiểm tra hash ảnh/model và môi trường, chỉ dùng lại các lượt hoàn tất hợp lệ. Kết quả test này không dùng để chọn cấu hình huấn luyện hoặc so trực tiếp với validation E2/E3.

[Lượt E4 local đã hoàn tất](experiments/results/20261125_201216_E4/REPORT.md): 350 ảnh test, hai model đóng băng, 24 bộ kết quả; [diễn giải kết quả](experiments/results/20261125_201216_E4/OBSERVATIONS.md) phân biệt khả năng chịu giảm sáng đồng đều với giới hạn khi che đen cứng.

## 6. Huấn luyện trên Google Colab

Để máy local rảnh làm việc khác, dùng [notebook Colab](notebooks/01_train_fer_colab.ipynb). SVM hiện tại chạy CPU, chọn GPU không tự tăng tốc và Colab không bảo đảm nhanh hơn máy local.

1. Tạo gói code + ảnh train bằng lệnh bên dưới. File ZIP nằm trong thư mục tạm được Git bỏ qua, không chứa ảnh test, model hoặc thông tin đăng nhập.
2. Mở [Google Colab](https://colab.research.google.com/), upload notebook và chạy các ô theo thứ tự. Ở ô đầu, chọn file ZIP vừa tạo.
3. Cho phép notebook kết nối Drive. Model hoàn tất và log được lưu trong thư mục lần chạy riêng dưới `MyDrive/FER_Lab`.
4. Tải model từ ô cuối, đặt vào thư mục model local với tên `fer_colab.joblib`, rồi dùng biến `FER_MODEL_PATH` như bên dưới.

```powershell
.venv\Scripts\python -m src.training.package_colab
# Upload file .tmp/fer2013_colab.zip khi notebook yêu cầu
```

Gói chốt phiên bản NumPy, SciPy, scikit-learn, joblib, Pillow và OpenCV đang cài local. Notebook chạy được với kernel Colab Python 3.13: ô cài đặt dùng uv để tạo môi trường Python 3.12 riêng theo gói local, và mọi lệnh train/kiểm tra model đều chạy bằng môi trường đó. Không cần đổi kernel hoặc tự bỏ kiểm tra phiên bản. Cần mạng để tải Python và các thư viện; nếu cài thất bại thì dừng trước khi train. Môi trường thực tế được ghi vào `training_environment.json` cùng model trên Drive.

Notebook tự hỏi upload khi chưa thấy ZIP, dùng lại thư mục đã giải nén hợp lệ nếu chạy lại ô đầu. File ZIP cũ vẫn dùng được với notebook mới, không cần đóng gói lại. Chạy lại đóng gói với `--output .tmp/fer2013_colab_v2.zip` nếu muốn giữ gói cũ. [Quản lý Python bằng uv](https://docs.astral.sh/uv/guides/install-python/).

```powershell
$env:FER_MODEL_PATH = (Resolve-Path models/fer_colab.joblib).Path
.venv\Scripts\python -m uvicorn src.api.main:app --port 8000
```

Colab có giới hạn phiên và có thể ngắt kết nối. Lưu Drive giữ được model **đã train và ghi file xong**, không tạo khả năng resume giữa chừng cho SVM. Nếu fit bị dừng trước khi hoàn tất thì vẫn cần train lại. [Colab FAQ](https://research.google.com/colaboratory/faq.html), [tương thích model scikit-learn](https://scikit-learn.org/stable/model_persistence.html).

## 7. Cấu trúc và kiểm thử

- [API](src/api/main.py), [pipeline dùng chung](src/pipeline.py), [tiền xử lý](src/preprocessing/), [LBP](src/feature_extraction/lbp_descriptor.py), [SVM](src/emotion_recognition/svm_fer_classifier.py) và [huấn luyện](src/training/train.py).
- [Frontend](src/api/static/index.html) được phục vụ tại `/`, tài nguyên tĩnh tại `/static/`. [Kiểm thử JavaScript](tests/frontend.test.cjs) dùng Node có sẵn, chạy `node --test tests/frontend.test.cjs`; đây là kiểm thử logic với DOM giả lập, chưa thay thế kiểm thử trực quan trên trình duyệt.
- [Tests](tests/): kiểm tra phép biến đổi, 59 bins LBP, lỗi đầu vào, số mặt, giới hạn upload, trạng thái thiếu model, lưu/nạp SVM và train → API bằng dữ liệu tổng hợp.
- [Notebook Colab](notebooks/01_train_fer_colab.ipynb) gọi CLI huấn luyện; [E1](src/experiments/exp_01_illumination.py), [E2](src/experiments/exp_02_parameters.py), [E3](src/experiments/exp_03_ablation.py) và [E4](src/experiments/exp_04_failure.py) đã có CLI và kiểm thử.

```powershell
.venv\Scripts\python -m pytest tests/ -q
.venv\Scripts\python -m ruff check src tests
.venv\Scripts\python -m pip check
```

## 8. Trạng thái hiện tại

Đã có backend, giao diện thử ảnh, pipeline cổ điển và hỗ trợ chuyển huấn luyện sang Colab. FER2013, hai model LBP/HOG và kết quả đánh giá thực tế đã có; xem [báo cáo E1](experiments/results/20261125_190458_E1/REPORT.md). E2 khảo sát tham số và E3 ablation chạy trên split phát triển; E4 kiểm tra model đóng băng trên ảnh test suy giảm nhân tạo. Tests kiểm tra tính đúng của code bằng ảnh tổng hợp, không thay thế kết quả FER thực tế. Chạy ứng dụng cục bộ để phát triển; chưa triển khai dịch vụ công khai. Nhãn chỉ mô tả biểu cảm quan sát được.
