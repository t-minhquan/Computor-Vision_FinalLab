# Đối chiếu PDF và quy trình cải thiện FER

- **Motivation/Background**: Demo có thể chạy nhưng chưa chứng minh đầy đủ giả thuyết về ánh sáng không đều.
- **Purpose**: Phân biệt yêu cầu đã đáp ứng, bằng chứng còn thiếu và quy trình chọn model mới.
- **Overview Pipeline**: Chẩn đoán ROI/đặc trưng → validation cố định → chọn cấu hình → refit → đánh giá.
- **Detailed Plan**: Đối chiếu PDF, nguồn kết quả, chẩn đoán và lệnh chạy dưới đây.
- **References**: [PDF](<Computer_Vision 32.pdf>), [README](../README.md), [E4](../experiments/results/20261125_201216_E4/OBSERVATIONS.md).
- **Created**: 2026-11-26T00:51:50+07:00
- **Last Updated**: 2026-11-26T00:51:50+07:00

## 1. Đúng hướng nhưng chưa xác nhận toàn bộ giả thuyết

PDF trang 3–8 yêu cầu xử lý thách thức chính bằng kỹ thuật truyền thống. Gamma/DoG/contrast/Spatial LBP/SVM phù hợp hướng đó; Haar được dùng làm tiện ích cắt ROI, không phải đóng góp xử lý ánh sáng. Không bắt buộc đạt một mức accuracy; trang 7 cho phép kết quả không vượt baseline nếu lý thuyết và chẩn đoán thất bại được trình bày nghiêm túc.

| Yêu cầu | Bằng chứng hiện có | Phần cần bổ sung |
|---|---|---|
| Dữ liệu thực, có thách thức C | FER2013 train/test, nguồn sử dụng trong README | Xác nhận ánh sáng không đều thật ở các ca/tầng; ghi nguồn và điều kiện sử dụng dataset |
| E1, ≥3 tầng và ≥3 ca lỗi | Có CSV/ảnh, phân tầng theo độ lệch chuẩn xám và tỉ lệ pixel tối | Tách ảnh hưởng tóc, nền, pose; tầng C1 chỉ có 60 ảnh |
| E2, ≥3 giá trị tham số chính và ảnh trung gian | Gamma/DoG có ≥3 giá trị và ảnh trung gian | Contrast đang cố định; LBP có hai cấu hình thay đồng thời P/R. Cần khảo sát một tham số LBP với ≥3 giá trị và contrast nếu coi đây là kỹ thuật chính |
| E3 loại thành phần xử lý C | Có full/no_DoG/no_illumination/global_LBP | Full chưa tốt hơn raw LBP trên split nhỏ; chưa chứng minh lợi ích chuẩn hóa ánh sáng thực |
| E4 điểm gãy | Có giảm sáng đồng đều và hard-mask | Hard-mask là che khuất; bổ sung dữ liệu ánh sáng không đều thực, không gọi mask đen là bóng đổ mềm |
| Mã nguồn tái lập | Baseline, phương pháp, E1–E4, README và Colab | Kiểm tra lại từ môi trường mới trước đóng gói nộp |
| Báo cáo cuối | Có đề xuất và báo cáo từng thí nghiệm | Tổng hợp 12 mục, 6–15 trang văn bản, ≥3 công trình liên quan và ≥5 nguồn IEEE; slide/Q&A |

RAF-DB, 70/30 và số người tự chụp là lựa chọn trong đề xuất, không phải yêu cầu bắt buộc của PDF. Dữ liệu thực tế đã chạy là FER2013; không mô tả RAF-DB hay tập tự chụp như dữ liệu đã thu thập.

## 2. Kết quả làm mốc

> **5W1H**: What: accuracy/Macro F1 trên cùng 7.178 ảnh FER2013 test; Why: so sánh hai pipeline; When: 25/11/2026; Where: CPU local, hai thư mục kết quả liên kết dưới đây; Who: nhóm FER; How: ảnh đã cắt mặt, toàn bộ test, SVM RBF C=10, gamma=scale, class_weight=balanced, không chọn tham số trong lượt đánh giá này. Nguồn chia tập và quan hệ cùng người chưa được xác minh.

| Pipeline | Accuracy | Macro F1 | Nguồn |
|---|---:|---:|---|
| Gamma0.2–DoG–contrast–LBP–SVM | 57,84% | 56,96% | [LBP summary](../experiments/results/20261125_165436_fer_eval/summary.json) |
| HOG–SVM | 59,77% | 59,85% | [HOG summary](../experiments/results/20261125_183000_hog_eval/summary.json) |

E2 Gamma=0,5 và E3 raw LBP chỉ nhỉnh hơn mốc trên 700 validation, một seed. Không so trực tiếp các số validation đó với full-test ở bảng này; chưa có bản model mới được xác nhận tốt hơn.

## 3. Chẩn đoán “luôn Buồn bã”

```powershell
.venv\Scripts\python -m src.evaluation.diagnose --input "duong/dan/anh.jpg"
```

CLI giữ nguyên file gốc, xuất mỗi chế độ whole-image/Haar: ảnh mặt 128×128 thật, ảnh trung gian, vector đặc trưng, thống kê pixel và dự đoán. Haar không tìm thấy mặt được ghi là lỗi; không âm thầm bỏ qua detector. Với whole-image, công cụ thêm probe che đen trái 25% để đối chiếu E4. Đây không phải mô phỏng ánh sáng thực.

Có thể dùng model HOG bằng `--model models/hog_baseline.joblib --feature-type hog`, hoặc preset mới bằng `--feature-type lbp_gamma05` / `lbp_raw` với artifact đúng version. Điểm decision_function là điểm SVM chưa hiệu chỉnh, không phải phần trăm tin cậy.

Trong FE, so Response `emotion` của request gây lỗi với nhãn trên màn hình. CLI chẩn đoán file local; bản JPEG FE chuẩn bị có thể khác nhẹ, nên không suy ra lỗi FE chỉ từ dự đoán khác nhau. Cần chính ảnh gây lỗi của người dùng trước khi kết luận nguyên nhân.

## 4. Lượt chọn model mới

```powershell
.venv\Scripts\python -m src.experiments.exp_05_model_selection --train-dir data/raw/train --max-samples 10000 --output-dir experiments/results/fer_selection_v1
# Chạy lại khi bị ngắt, giữ nguyên source/dataset/tham số/môi trường:
.venv\Scripts\python -m src.experiments.exp_05_model_selection --train-dir data/raw/train --max-samples 10000 --output-dir experiments/results/fer_selection_v1 --resume
```

Lọc file trùng cùng nhãn và bỏ nhóm file giống hệt nhưng khác nhãn trước khi chia. Chọn 10.000 ảnh unique, chia phân tầng 80/20 seed 42, dùng cùng 8.000/2.000 ảnh cho mọi cấu hình:

- `lbp`, `lbp_gamma05`, `lbp_raw`, mỗi preset SVM C=1/10/100.
- `hog` C=10 làm control; RBF/gamma=scale/class_weight=balanced giống nhau.
- Giữ đúng feature version; không sửa công thức inference riêng mà dùng weights cũ.
- Chỉ ứng viên LBP có Macro F1 cao hơn `lbp_C10` và accuracy không thấp hơn mới đủ điều kiện. Xếp theo F1, accuracy, C nhỏ hơn. Nếu không có, ghi nhận không cải thiện.

Các file `protocol.json`, `split.csv`, `metrics.csv`, `predictions_*.csv`, `result_*.json`, `train.log`, `REPORT.md` lưu tự động. Result JSON có F1 từng lớp, confusion matrix theo thứ tự EMOTIONS, phân bố nhãn dự đoán và chỉ số theo tầng heuristic. Cache đặc trưng có checksum; resume kiểm tra ảnh, source, môi trường, CSV và chỉ số. Checkpoint giữ cấu hình hoàn tất, không giữ trạng thái bên trong SVC.fit. Chỉ chạy một tiến trình trên mỗi thư mục output.

Chạy nặng trên [notebook Colab](../notebooks/02_select_fer_colab.ipynb): tạo ZIP mới theo notebook. Dùng Drive để giữ cả cache/checkpoint; notebook dùng Python riêng theo manifest, không phụ thuộc kernel web đang là 3.13. GPU không tăng tốc SVC này.

## 5. Refit và đánh giá, không thay model ứng dụng tự động

Sau khi khóa cấu hình, thêm `--resume --refit` vào đúng lệnh trên để fit ứng viên trên toàn bộ train unique. Nếu không có ứng viên đủ điều kiện, không refit. Model mới ở `candidate_full_train.joblib`; preset/C/hash nằm trong `refit.json`. Giữ nguyên `models/fer.joblib` và baseline.

Đánh giá trên máy sau khi tải kết quả Colab:

```powershell
# Thay preset bằng giá trị feature_type trong refit.json, không đoán theo tên file:
.venv\Scripts\python -m src.evaluation.evaluate --model DUONG_DAN/candidate_full_train.joblib --feature-type lbp_gamma05 --data-dir data/raw/test --cropped-faces
```

FER2013 test đã được xem trong các lượt trước; đây là đánh giá lại benchmark, không phải tập holdout mới chưa từng dùng. Việc lọc trùng trong train không tự chứng minh độc lập người hoặc không trùng gần với test. Không bảo đảm cải thiện trên ảnh mạng/webcam.

Khi chủ động muốn thử model ứng viên trên server, đặt **cả hai** biến `FER_MODEL_PATH` và `FER_FEATURE_TYPE` trước khi chạy uvicorn. Mặc định vẫn dùng `lbp` và model cũ; artifact sai preset bị từ chối.

## 6. Phần dữ liệu thực còn phải thu thập

Giữ người gần trực diện, khoảng cách và nền gần cố định; chụp dưới ít nhất ba điều kiện ánh sáng thực (trực diện, chiếu lệch một phía, ngược sáng). Ghi thiết bị, phiên/người chụp, nhãn biểu cảm và điều kiện; không suy ra lux từ pixel. Tách người/phiên giữa phát triển và đánh giá trước khi tạo biến thể. Đây là việc thu thập thực tế chưa thực hiện, không thể thay bằng thêm nút trên FE hoặc tạo nhãn giả.
