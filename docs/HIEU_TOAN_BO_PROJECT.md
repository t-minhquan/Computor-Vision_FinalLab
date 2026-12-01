# Hiểu toàn bộ project nhận diện biểu cảm khuôn mặt

Tài liệu dành cho người muốn hiểu từ đầu: project giải quyết việc gì, dữ liệu đi đâu, model học gì, hai model khác nhau thế nào và cần làm gì tiếp theo.

Nội dung đối chiếu với mã nguồn và kết quả đã lưu tại ngày **01/12/2026**. Các chỉ số dưới đây là kết quả thí nghiệm cũ, không phải một lượt đánh giá mới.

**Cập nhật 02/12/2026:** đã có bộ 90 ảnh thật trong `data/real_photos` (89 unique sau kiểm tra trùng), đã đánh giá hai model hiện có; xem [giao thức và kết quả mới](REAL_PHOTOS.md). E2 mở rộng đã được gỡ, E1–E4 cũ giữ nguyên; xem [hướng dẫn trình bày](TRINH_BAY_E1_E4.md). Các đoạn phía dưới về ảnh thật “chưa thu thập” mô tả trạng thái trước cập nhật; các chỉ số FER2013 cũ vẫn được giữ đúng nguồn.

**Mục lục theo cách đọc:**

- [Hiểu bài toán và dữ liệu — mục 1–4](#bai-toan).
- [Hiểu thuật toán, hai model và huấn luyện — mục 5–8](#thuat-toan).
- [Hiểu ứng dụng, API và lỗi — mục 9–10](#ung-dung).
- [Hiểu chỉ số, E1–E5 và hướng phát triển — mục 11–16](#danh-gia).
- [Đọc sâu công thức, thách thức và bằng chứng — mục 17](#ky-thuat).
- [Cách trình bày ngắn và tài liệu liên quan — mục 18–19](#trinh-bay).
- [Theo một ảnh đi hết pipeline — mục 20](#ca-minh-hoa).
- [Vì sao chọn các cấu hình hiện tại? — mục 21](#lua-chon).
- [Tái lập trên máy mới — mục 22](#tai-lap).
- [Nguồn học thuật và ranh giới kế thừa — mục 23](#nguon-hoc-thuat).

Nếu mới đọc, đi qua mục 1–12 rồi xem mục 20. Nếu chuẩn bị bảo vệ, tập trung mục 17, 20, 21 và 23. Nếu cần bàn giao cho người khác chạy, đọc mục 22.

<a id="bai-toan"></a>

## 1. Project này làm gì?

Bạn đưa một ảnh có mặt người vào, hệ thống tìm vùng mặt và dự đoán một trong bảy nhãn:

| Nhãn trong code | Hiển thị tiếng Việt |
|---|---|
| `neutral` | Bình thường |
| `happiness` | Vui vẻ |
| `sadness` | Buồn bã |
| `surprise` | Ngạc nhiên |
| `anger` | Giận dữ |
| `disgust` | Ghê tởm |
| `fear` | Sợ hãi |

Tên đề tài dùng từ “cảm xúc”, nhưng kết quả thực chất là **phân loại biểu cảm nhìn thấy trên khuôn mặt**. Một người không cười chưa chắc đang buồn; hệ thống không biết suy nghĩ hay cảm xúc thật của họ.

Thách thức nghiên cứu chính là **ảnh hưởng của ánh sáng đến nhận diện biểu cảm**, đặc biệt khi các vùng mặt sáng tối khác nhau. Vì vậy, project có cả ứng dụng demo và các thí nghiệm đánh giá phương pháp.

## 2. Nhìn toàn cảnh trước khi đọc chi tiết

Project có hai giai đoạn tách biệt:

```text
HUẤN LUYỆN — chạy khi cần tạo model
Ảnh có nhãn → chuẩn bị mặt → trích đặc trưng → SVM học → lưu .joblib

SỬ DỤNG — chạy mỗi khi người dùng gửi ảnh
Ảnh mới → chuẩn bị mặt → trích đặc trưng giống lúc train
        → SVM đã học → trả nhãn dự đoán
```

Ví dụ minh họa: khi train, ảnh được đặt trong thư mục `happy` để chương trình biết nhãn đúng là `happiness`. Khi sử dụng, người dùng chỉ gửi ảnh; model phải tự dự đoán nhãn.

**Mở web, upload ảnh hoặc bật camera không làm model học thêm.** Muốn model thay đổi phải thực hiện một lượt huấn luyện phù hợp rồi chủ động đưa artifact mới vào ứng dụng.

## 3. Dữ liệu đang dùng là gì?

Dataset đã sử dụng là **FER2013**, với ảnh mặt xám kích thước 48×48 và bảy nhóm biểu cảm.

```text
data/raw/
├── train/                  # 28.709 ảnh trong bộ dữ liệu đã dùng
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/                   # 7.178 ảnh trong lượt đánh giá đã lưu
    └── ...                 # Cùng bảy nhóm
```

Code chấp nhận các tên FER2013 `angry`, `happy`, `sad` và đổi thành nhãn nội bộ `anger`, `happiness`, `sadness`.

Ba vai trò dữ liệu cần phân biệt:

| Phần dữ liệu | Dùng để làm gì? |
|---|---|
| Train | Để SVM học quan hệ giữa đặc trưng và nhãn |
| Validation | So tham số/cấu hình trước khi chốt phương pháp |
| Test | Đánh giá phương pháp đã chốt |

E2/E3/E5 tạo train/validation từ thư mục train. Chúng không phải các lượt đánh giá trên toàn bộ test. Không đặt hai con số thuộc hai tập khác nhau cạnh nhau rồi kết luận model tăng hay giảm chất lượng.

Các thí nghiệm chia validation có lọc trùng byte trong dữ liệu phát triển. Script train model chính không tự thực hiện toàn bộ quy trình lọc/chia đó. Cũng chưa có bằng chứng bảo đảm train và test độc lập hoàn toàn về danh tính người hoặc ảnh gần trùng.

Nguồn code: [train.py](../src/training/train.py), [experiment_utils.py](../src/experiment_utils.py).

## 4. Vì sao phải tìm và cắt mặt?

Model được học từ ảnh mặt đã cắt. Nếu đưa cả ảnh người có áo, tường và đồ vật vào, đặc trưng sẽ chứa nhiều thông tin khác với dữ liệu huấn luyện.

Hệ thống có hai chế độ:

| Chế độ | Backend thực hiện | Nên dùng khi nào? |
|---|---|---|
| Ảnh thông thường | Haar Cascade tìm đúng một mặt → cắt vùng mặt → ảnh xám 128×128 | Ảnh chụp thông thường, ảnh camera |
| Ảnh đã cắt mặt / FER2013 | Bỏ qua Haar → dùng toàn ảnh → ảnh xám 128×128 | Ảnh đã cắt sát mặt, gần giống FER2013 |

**Chế độ FER2013 hiện resize toàn ảnh trực tiếp về hình vuông.** Ảnh vuông 48×48 phóng lên 128×128 vẫn giữ tỷ lệ. Ảnh chữ nhật bị ép vuông có thể làm méo mặt; ảnh có nhiều nền dù vuông cũng không tự trở thành đầu vào phù hợp.

Đổi kích thước 48×48 thành 128×128 không khôi phục chi tiết vốn không có trong ảnh gốc. Đây là kích thước chuẩn mà các bước xử lý trong project cùng sử dụng.

Haar tìm vị trí mặt, **không nhận diện người và không dự đoán biểu cảm**. Nó là bộ phát hiện đã được huấn luyện sẵn của OpenCV. Nếu không thấy mặt hoặc thấy nhiều mặt, API trả lỗi thay vì tự chọn đại một vùng.

Nguồn code: [face_crop.py](../src/preprocessing/face_crop.py), [pipeline.py](../src/pipeline.py).

<a id="thuat-toan"></a>

## 5. Model chính xử lý ảnh như thế nào?

```text
Vùng mặt xám 128×128
    → Gamma correction
    → Difference of Gaussians (DoG)
    → Chuẩn hóa tương phản
    → Spatial Uniform LBP
    → Vector 3.776 số
    → SVM RBF
    → Một nhãn biểu cảm
```

### 5.1. Ảnh xám

Mỗi pixel biểu diễn độ sáng thay vì ba kênh màu. Các bước tiếp theo làm việc với cấu trúc sáng tối trên mặt.

### 5.2. Gamma correction

Công thức hiện dùng là `255 × (pixel / 255)^gamma`, mặc định `gamma = 0,2`.

Với gamma nhỏ hơn 1, vùng tối được nâng sáng. Mục tiêu là làm chi tiết ở vùng tối dễ thể hiện hơn, nhưng nhiễu cũng có thể rõ hơn. Bước này không thể khôi phục chi tiết đã mất hoàn toàn.

### 5.3. Difference of Gaussians — DoG

Làm mờ ảnh bằng hai mức Gaussian rồi lấy hiệu, mặc định `sigma1 = 1`, `sigma2 = 4`.

Trực giác: giảm một phần biến thiên sáng chậm trên diện rộng và giữ cấu trúc cục bộ như cạnh, nếp nhăn. Tuy nhiên, ranh giới bóng hoặc mép vùng bị che cũng có thể tạo đáp ứng mạnh. DoG không bảo đảm loại được mọi vấn đề chiếu sáng.

### 5.4. Chuẩn hóa tương phản

Code dùng chuẩn hóa robust với `alpha = 0,1`, `tau = 10`, rồi nén bằng `tanh` và chuyển về ảnh 8-bit.

Mục tiêu là hạn chế ảnh hưởng của các giá trị quá mạnh và chuẩn hóa đầu vào trước LBP. Đây không phải thuật toán tự hiểu chỗ nào là ánh sáng xấu để sửa hoàn hảo. Pipeline hiện không có một bước khử nhiễu chuyên biệt hoặc phục hồi vùng cháy sáng.

### 5.5. Spatial Uniform LBP

LBP so sánh độ sáng pixel trung tâm với các điểm xung quanh để mã hóa mẫu kết cấu cục bộ.

Cấu hình chính dùng 8 điểm lân cận, bán kính 1. Các mã được gom thành 59 bin: 58 mẫu uniform riêng biệt và một bin cho các mẫu còn lại.

Ảnh 128×128 chia thành lưới 8×8 vùng; mỗi vùng 16×16 có một histogram 59 bin. Ghép chúng lại:

```text
64 vùng × 59 bin = 3.776 đặc trưng cho một ảnh
```

Giữ histogram theo từng vùng giúp phân biệt kết cấu nằm gần mắt, miệng hay các vị trí khác. Vector cuối được chuẩn hóa L1 trên toàn vector.

### 5.6. SVM phân loại

SVM nhận vector 3.776 số và dự đoán một trong bảy nhãn. Cấu hình chính:

```text
kernel = rbf
C = 10
gamma = scale
class_weight = balanced
```

`C` điều khiển mức phạt lỗi khi học. `gamma=scale` quy định cách tính tham số kernel RBF, **khác với gamma correction của ảnh**. `class_weight=balanced` điều chỉnh trọng số theo số mẫu từng lớp, không biến dataset thành cân bằng thực sự.

LBP và các bước xử lý trên là phép tính đã được lập trình. Phần được học từ dữ liệu trong hai pipeline hiện tại là **SVM**.

Nguồn code: [Gamma](../src/preprocessing/gamma_correction.py), [DoG](../src/preprocessing/dog_filter.py), [contrast](../src/preprocessing/contrast_equalization.py), [LBP](../src/feature_extraction/lbp_descriptor.py), [SVM](../src/emotion_recognition/svm_fer_classifier.py).

## 6. Model HOG khác model LBP ở đâu?

```text
Vùng mặt xám 128×128
    → HOG
    → Vector 1.764 số
    → SVM RBF riêng
    → Một nhãn biểu cảm
```

HOG mô tả sự phân bố hướng gradient, tức các hướng thay đổi sáng tối. Nó thể hiện cấu trúc cạnh và đường nét. LBP mô tả các mẫu kết cấu cục bộ thông qua so sánh độ sáng.

| Nội dung | Phương pháp chính | Baseline |
|---|---|---|
| Artifact | `models/fer.joblib` | `models/hog_baseline.joblib` |
| Chuẩn hóa ánh sáng | Gamma → DoG → contrast | Không dùng chuỗi này |
| Đặc trưng | Spatial Uniform LBP | HOG |
| Số đặc trưng | 3.776 | 1.764 |
| Bộ phân loại | SVM RBF | Một SVM RBF được train riêng |
| Chính sách SVM | C=10, gamma=scale, balanced | Cùng chính sách |
| Vai trò | Phương pháp nghiên cứu chính | Mốc so sánh |

**Hai model chạy độc lập, không bỏ phiếu hay hợp nhất kết quả.** Hai SVM không dùng chung trọng số. So sánh này đánh giá hai pipeline; nó chưa tách được tác dụng riêng của chuẩn hóa ánh sáng. Muốn tách tác dụng đó cần E3.

Nguồn code: [hog_descriptor.py](../src/feature_extraction/hog_descriptor.py).

## 7. Mình tự làm model hay lấy model có sẵn?

Hai bộ phân loại biểu cảm được **huấn luyện từ đầu bằng scikit-learn SVC trên dữ liệu FER2013**. Không có bước tải một model biểu cảm pretrained rồi fine-tune; project hiện không dùng CNN hay Deep Learning làm bộ phân loại chính.

| Thành phần | Nguồn gốc |
|---|---|
| FER2013 | Dataset có sẵn, không phải dữ liệu tự tạo |
| Haar Cascade | Bộ phát hiện mặt pretrained của OpenCV |
| Gamma/DoG/contrast/LBP/HOG/SVM | Các thuật toán đã tồn tại |
| SVC và các phép toán ảnh | Tận dụng thư viện scikit-learn, OpenCV, NumPy |
| Pipeline và thí nghiệm | Code triển khai, tích hợp và đánh giá trong project |
| Hai SVM đã học | Được tạo qua quá trình train của project |
| BE/FE | Phần ứng dụng để sử dụng và minh họa hệ thống |

Cách trình bày phù hợp: “Nhóm xây dựng và đánh giá pipeline nhận diện biểu cảm bằng LBP–SVM có chuẩn hóa ánh sáng, so sánh với HOG–SVM. Hai bộ phân loại được huấn luyện trên FER2013; Haar Cascade có sẵn hỗ trợ phát hiện mặt.”

Không nên nói nhóm sáng tạo ra LBP/SVM hoặc tự huấn luyện Haar. Đóng góp cần thể hiện qua cách áp dụng, thiết kế thí nghiệm và giải thích kết quả; việc kết hợp thuật toán có sẵn không tự chứng minh tính mới.

## 8. Train từ ảnh đến file .joblib diễn ra thế nào?

Script train thực hiện:

1. Kiểm tra thư mục có đủ bảy lớp.
2. Đọc từng ảnh và chuẩn bị vùng mặt.
3. Trích đặc trưng đúng loại LBP hoặc HOG.
4. Ghép vector các ảnh thành ma trận `X`; ghép nhãn thành `y`.
5. Gọi `SVC.fit(X, y)`.
6. Lưu bộ phân loại đã học cùng phiên bản đặc trưng vào `.joblib`.

Ví dụ: một ảnh LBP trở thành một hàng 3.776 số trong `X`, còn nhãn tương ứng có thể là `happiness` trong `y`.

File `.joblib` chứa trạng thái SVM đã học và metadata, không phải một thư mục ảnh. Nó có thể lớn vì SVM cần lưu các support vector. Không thể suy chất lượng từ dung lượng file.

Chương trình kiểm tra loại/phiên bản đặc trưng khi nạp artifact. **Không tự đổi công thức tiền xử lý rồi tiếp tục dùng weights cũ**, vì đầu vào mới có thể khác phân bố lúc model học.

Huấn luyện SVC hiện chủ yếu chạy CPU; bật GPU Colab không tự làm nó dùng GPU. Script train thông thường không có checkpoint giữa một lần `fit`. E2/E5 có lưu các cấu hình đã hoàn tất, nhưng cấu hình đang fit bị ngắt vẫn phải chạy lại.

Train trên Colab rồi tải `.joblib` về máy vẫn là cùng quy trình. Máy local chỉ cần nạp model đã hoàn tất để dự đoán.

<a id="ung-dung"></a>

## 9. Khi mình bấm trên web thì chuyện gì xảy ra?

```text
Trình duyệt (FE)
  → chuẩn bị ảnh, gửi HTTP request
FastAPI (BE)
  → kiểm tra dữ liệu → pipeline → model đã nạp
  → trả JSON
FE
  → hiện nhãn tiếng Việt, khung mặt, thời gian
```

### Dự đoán ảnh thông thường

FE chuẩn bị ảnh giữ tỷ lệ, gửi đến `POST /api/v1/predict`. Mặc định backend dùng `fer.joblib` với đặc trưng LBP. Kết quả gồm `emotion`, `face_box`, `latency_ms`.

FE không tự tính nhãn cảm xúc. Khung mặt là tọa độ backend trả về, sau đó FE đổi sang vị trí hiển thị.

### Phân tích & so sánh

FE gọi `POST /api/v1/analyze`. Backend chuẩn bị **một vùng mặt chung**, chạy model chính và baseline HOG trên vùng mặt đó, đồng thời tạo ảnh trung gian cho giao diện.

HOG được nạp khi cần phân tích và được giữ lại cho lần sau. Thiếu hoặc sai baseline vẫn có thể xem kết quả model chính. Ảnh LBP có màu chỉ biểu diễn mã mẫu, không phải bản đồ xác suất hay vùng chú ý của AI.

### Camera realtime

Trình duyệt lấy các khung hình JPEG và gửi định kỳ vào API dự đoán. Mặc định chỉ model chính chạy, tối đa khoảng bốn request/giây và chỉ một request chờ tại một thời điểm.

Khung được cập nhật theo các lần phát hiện mặt. Đây không phải tracker danh tính hay tracking 30–60 fps. Khi quay nghiêng, thiếu sáng hoặc che mặt, Haar có thể mất mặt nên khung biến mất.

### Các tab dữ liệu và đánh giá

Chúng trình bày thông tin dữ liệu và bằng chứng kết quả đã có. Mở tab không tự huấn luyện hoặc tự đánh giá lại toàn bộ dataset. Kết quả mới cần được chạy và đưa vào phần trình bày phù hợp.

Nguồn code: [API](../src/api/main.py), [phân tích](../src/analysis.py), [giao diện](../src/api/static/index.html), [JavaScript](../src/api/static/app.js).

## 10. Giới hạn ảnh và các lỗi thường gặp

FE nhận JPEG/PNG đến 30 MiB, chuẩn bị ảnh với cạnh dài tối đa 1.920 pixel và giữ tỷ lệ. API trực tiếp giới hạn file 5 MiB và ảnh 12 megapixel. File gốc trên máy không bị thay đổi.

Việc FE giữ tỷ lệ khi thu nhỏ **khác với** bước backend resize vùng mặt về 128×128. Bước sau vẫn có thể kéo méo nếu chọn chế độ đã cắt mặt cho ảnh chữ nhật.

| Hiện tượng | Ý nghĩa/cách hiểu |
|---|---|
| 422 và “0 khuôn mặt” | Backend đọc ảnh nhưng detector không tìm được mặt; SVM chưa dự đoán biểu cảm |
| 422 và nhiều khuôn mặt | Luồng ảnh thông thường yêu cầu đúng một mặt |
| 413 | Ảnh/request vượt giới hạn dung lượng |
| 503 | Model chính chưa sẵn sàng |
| Không kết nối được | Kiểm tra server, địa chỉ và cổng đang chạy |
| Ảnh chữ nhật bị ép vuông | Kiểm tra chế độ đã cắt mặt và ảnh 128×128 trong phần phân tích |
| Hay dự đoán buồn bã | Có thể do vùng mặt, ánh sáng, che khuất hoặc giới hạn phân loại; cần ảnh gây lỗi để chẩn đoán |

SVM hiện trả một trong bảy nhãn khi nhận được đầu vào hợp lệ, không có lớp “không biết”. Không có phần trăm tin cậy đã hiệu chuẩn. Điểm `decision_function` dùng khi chẩn đoán không phải xác suất.

<a id="danh-gia"></a>

## 11. Đánh giá model là làm gì?

Đánh giá dùng ảnh đã biết nhãn, chạy model rồi so dự đoán với nhãn thật.

| Chỉ số | Cách hiểu |
|---|---|
| Accuracy | Tỷ lệ ảnh dự đoán đúng trên tổng số ảnh |
| Precision của một lớp | Trong các ảnh được dự đoán là lớp đó, bao nhiêu ảnh đúng? |
| Recall của một lớp | Trong các ảnh thật sự thuộc lớp đó, tìm đúng được bao nhiêu? |
| F1 | Kết hợp precision và recall |
| Macro F1 | Trung bình F1 của từng lớp, cho các lớp trọng lượng ngang nhau |
| Confusion matrix | Bảng cho thấy lớp nào thường bị nhầm sang lớp nào |
| Latency | Thời gian xử lý, cần đọc đúng phạm vi đo |

Script đánh giá hiện tính ảnh xử lý lỗi như một dự đoán sai trong accuracy và làm mất recall của lớp thật. Độ trễ chỉ tính các lần xử lý thành công; nó không đại diện toàn bộ thời gian người dùng chờ qua mạng.

Kết quả đã lưu trên **cùng 7.178 ảnh FER2013 test, chế độ đã cắt mặt**:

| Pipeline | Accuracy | Macro F1 |
|---|---:|---:|
| Gamma–DoG–contrast–LBP–SVM | 57,84% | 56,96% |
| HOG–SVM | 59,77% | 59,85% |

**HOG tốt hơn trên lượt benchmark này.** Model chính vẫn là LBP theo thiết kế nghiên cứu; “chính” không có nghĩa là đã được chứng minh tốt nhất. Điểm trên FER2013 cũng không bảo đảm chất lượng tương đương trên webcam hay ảnh mạng.

Nguồn: [kết quả LBP](../experiments/results/20261125_165436_fer_eval/summary.json), [kết quả HOG](../experiments/results/20261125_183000_hog_eval/summary.json), [script đánh giá](../src/evaluation/evaluate.py).

## 12. E1, E2, E3, E4 và E5 để làm gì?

| Thí nghiệm | Câu hỏi | Đã làm |
|---|---|---|
| E1 — phân tầng | Chất lượng thay đổi thế nào theo mức khó của ảnh? | So LBP/HOG ở ba tầng dựa trên độ phân tán mức xám và tỷ lệ pixel tối |
| E2 — tham số | Thay gamma, DoG hoặc cấu hình LBP thì kết quả ra sao? | Train/validation 2.800/700, khảo sát chín cấu hình |
| E3 — ablation | Bỏ một thành phần thì chất lượng thay đổi ra sao? | So full, bỏ DoG, bỏ chuẩn hóa ánh sáng, bỏ lưới không gian LBP trên split E2 |
| E4 — điểm gãy | Khi điều kiện ảnh xấu dần, hệ thống hỏng ở đâu? | Giảm sáng đồng đều và tăng phần ảnh bị che đen trên 350 ảnh test |
| E5 — chọn model | Có cấu hình LBP/SVM tốt hơn mốc theo tiêu chí đã định không? | So mười cấu hình trên train/validation 8.000/2.000 |

E2 và E3 fit những SVM phục vụ thí nghiệm. Vì vậy, “hai model” thường nói trong ứng dụng là hai artifact triển khai chính, không có nghĩa toàn bộ nghiên cứu chỉ từng huấn luyện đúng hai SVM.

Những điểm cần nhớ khi trình bày:

- E1 dùng chỉ báo gần đúng; tóc, nền và góc mặt cũng có thể ảnh hưởng số đo. Không thể chỉ nhìn tầng rồi khẳng định nguyên nhân sai là ánh sáng.
- E2 chưa khảo sát đầy đủ contrast; hai cấu hình LBP đổi đồng thời số điểm và bán kính. Đây là phần có thể bổ sung.
- E3 cho phép kiểm tra đóng góp thành phần, nhưng các bước có tương tác; bỏ một bước không bảo đảm luôn tốt hơn hay kém hơn.
- E4 cho thấy LBP có thể tốt hơn HOG ở một số mức giảm sáng, nhưng gặp vấn đề nặng với che đen. Ở phép che trái 25%, LBP dự đoán cả 350 ảnh thành sadness. **Che đen là che khuất, không phải bằng chứng về bóng đổ mềm ngoài đời.**
- E5 đã hoàn tất nhưng **không có ứng viên đạt tiêu chí cải thiện đã đặt ra**, nên giữ model hiện có. Không có model mới tốt hơn được tự động đưa vào ứng dụng.

Nguồn: [E1](../experiments/results/20261125_190458_E1/REPORT.md), [E2](../experiments/results/20261125_191312_E2/REPORT.md), [E3](../experiments/results/20261125_195717_E3/REPORT.md), [E4](../experiments/results/20261125_201216_E4/OBSERVATIONS.md), [E5](../experiments/results/fer_selection_v1/REPORT.md).

## 13. Tại sao ảnh ngoài đời thường kém hơn ảnh test?

Ảnh mới có thể khác dữ liệu học ở nhiều điểm: tỷ lệ mặt trong ảnh, góc nghiêng, cách cắt, ánh sáng, độ nét và biểu cảm không rõ. Đây là khác biệt phân bố đầu vào.

Ví dụ, model học ảnh mặt gần chính diện nhưng nhận ảnh có cả vai và nền bị ép vuông. Vector đầu vào thay đổi không chỉ vì biểu cảm mà còn vì các chi tiết không liên quan.

Khi thấy kết quả sai, kiểm tra theo thứ tự:

1. Backend có thực sự phát hiện mặt không?
2. Ảnh mặt 128×128 có đúng vùng mặt, đủ mắt/miệng và có bị méo không?
3. Gamma/DoG/contrast có làm ảnh mất cấu trúc hoặc tạo cạnh quá mạnh không?
4. HOG và LBP có cùng sai trên cùng vùng mặt không?
5. Có nhiều ảnh được chuẩn bị đúng nhưng vẫn sai không? Nếu có, mới đánh giá hạn chế mô hình/dữ liệu một cách có hệ thống.

Không kết luận model “hỏng toàn bộ” từ một ảnh, cũng không lấy vài ảnh đoán đúng làm bằng chứng accuracy cao.

## 14. Các thư mục quan trọng nằm ở đâu?

| Đường dẫn | Vai trò |
|---|---|
| `data/raw/train`, `data/raw/test` | Dữ liệu đầu vào |
| `models/` | Artifact đã huấn luyện dùng để nạp model |
| `src/preprocessing/` | Giải mã, tìm/cắt mặt, Gamma, DoG, contrast |
| `src/feature_extraction/` | Tạo đặc trưng LBP/HOG |
| `src/emotion_recognition/` | Nhãn, nạp/lưu/kiểm tra SVM, dự đoán |
| `src/pipeline.py` | Nối các bước xử lý chung |
| `src/training/` | Train và đóng gói phục vụ Colab |
| `src/evaluation/` | Đánh giá và chẩn đoán ảnh |
| `src/experiments/` | Các lệnh E1–E5 |
| `src/experiment_utils.py` | Hàm dùng chung cho nghiên cứu |
| `src/analysis.py` | Tạo ảnh trung gian và so sánh model trên một ảnh |
| `src/api/main.py` | FastAPI và các endpoint |
| `src/api/static/` | HTML/CSS/JavaScript, ảnh và dữ liệu trình bày trên FE |
| `experiments/results/` | Kết quả đo, dự đoán CSV, biểu đồ, báo cáo thí nghiệm |
| `notebooks/` | Notebook train/chọn model và các tiện ích liên quan |
| `tests/` | Kiểm tra chức năng và tính nhất quán của code |
| `report/`, `docs/` | Báo cáo, tài liệu và slide liên quan |

Nếu đọc code lần đầu: bắt đầu từ `pipeline.py` → `face_crop.py` → LBP/HOG → `train.py` → `api/main.py` → JavaScript FE. Sau đó mới đọc các thí nghiệm.

## 15. Những lệnh thực tế cần nhớ

Chạy trong PowerShell từ thư mục gốc project. Các lệnh dưới đây dùng môi trường `.venv` đã cài; không cần cài lại mỗi lần mở ứng dụng.

### Mở ứng dụng với model đã có

```powershell
.venv\Scripts\python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000/`. Dừng bằng `Ctrl+C` trong terminal đang chạy server. FE được phục vụ cùng backend, không cần chạy npm riêng.

Mặc định dùng LBP. Nếu terminal đang có biến `FER_MODEL_PATH` hoặc `FER_FEATURE_TYPE`, cấu hình thực tế có thể khác. `FER_HOG_MODEL_PATH` chỉ định baseline cho phân tích. Muốn đổi model chính phải chọn **cả artifact và loại đặc trưng khớp nhau** rồi khởi động lại server.

### Đánh giá lại hai model trên test

```powershell
.venv\Scripts\python -m src.evaluation.evaluate --model models/fer.joblib --feature-type lbp --data-dir data/raw/test --cropped-faces
.venv\Scripts\python -m src.evaluation.evaluate --model models/hog_baseline.joblib --feature-type hog --data-dir data/raw/test --cropped-faces
```

Mỗi lệnh tạo một thư mục kết quả mới. Không phải cứ mở ứng dụng là cần chạy lại toàn bộ đánh giá.

### Chẩn đoán một ảnh bị sai

Thay đường dẫn ví dụ bằng ảnh của bạn:

```powershell
.venv\Scripts\python -m src.evaluation.diagnose --input "duong/dan/anh.jpg"
```

Công cụ xuất ảnh mặt thật sự dùng, các bước trung gian và thông tin chẩn đoán. Có thể đối chiếu với phần **Phân tích & so sánh** trên web.

### Nếu chủ động muốn train một bản mới

```powershell
.venv\Scripts\python -m src.training.train --data-dir data/raw/train --cropped-faces --feature-type lbp --output models/fer_new.joblib
```

Tên mới giúp giữ artifact hiện tại; chương trình từ chối ghi đè file model đã tồn tại. **Chạy lại cùng dữ liệu/cấu hình không tự khắc phục vấn đề ảnh thật.** Cần xác định thay đổi gì và đánh giá ra sao trước khi tốn thời gian train.

## 16. Đến đây bài đã có gì và nên bổ sung gì?

Đã có pipeline truyền thống, hai bộ phân loại, benchmark test, E1–E5, chẩn đoán, API, upload ảnh, camera/realtime và phần xem các bước xử lý. Đã có tài liệu báo cáo/slide trong project.

Ưu tiên tiếp theo:

1. **Bổ sung ảnh thật có điều kiện sáng được ghi nhận.** Chụp sáng đều, sáng lệch, ngược sáng; giữ góc mặt/khoảng cách gần cố định; có sự đồng ý của người tham gia.
2. **Dùng model hiện có đánh giá bộ ảnh đó trước khi nghĩ đến train lại.** Ghi nhãn độc lập với dự đoán. Nếu dùng ảnh để điều chỉnh phương pháp thì cần một phần đánh giá riêng chưa dùng để điều chỉnh.
3. **Báo lỗi phát hiện và phân loại riêng.** Đánh giá cả ảnh gốc cho toàn hệ thống; khi so riêng bộ phân loại, dùng cùng vùng mặt đã kiểm tra và ghi rõ cách cắt.
4. **Hoàn thiện E2 nếu cần đáp ứng đủ khảo sát tham số:** thay riêng một tham số LBP với ít nhất ba giá trị, và khảo sát contrast nếu coi đó là kỹ thuật chính.
5. **Cập nhật báo cáo bằng kết quả thật và kiểm tra hướng dẫn chạy.** Không cần thêm nhiều tính năng FE để thay thế bằng chứng thực nghiệm.

Ví dụ quy mô nhỏ đã đề xuất: 3 người × 5 biểu cảm × 3 điều kiện sáng × 2 lần = 90 ảnh. Đây là gợi ý thu thập, **chưa phải bộ ảnh đã có**, không phải số lượng PDF bắt buộc, và chưa đủ đại diện cho mọi người/tình huống. Nếu chỉ thử năm biểu cảm, cần công bố phạm vi đó; không gọi đây là kiểm chứng đầy đủ cả bảy lớp.

<a id="ky-thuat"></a>

## 17. Phân tích kỹ thuật: thách thức, cơ chế xử lý và bằng chứng

Phần này nối **vấn đề thực tế → phép toán trong code → giả thuyết → thí nghiệm kiểm chứng**. “Có bước xử lý” khác với “đã chứng minh giải quyết được thách thức”.

### 17.1. Mô hình hóa ảnh hưởng của ánh sáng

Một mô hình ảnh đơn giản, dùng để giải thích chứ không phải phương trình được code ước lượng trực tiếp:

```text
I(x,y) = clip[L(x,y) × R(x,y) + n(x,y)]

I: ảnh quan sát
L: thành phần chiếu sáng
R: cấu trúc/phản xạ của bề mặt
n: nhiễu
clip: giới hạn dải giá trị của thiết bị/ảnh
```

Cùng một biểu cảm, nếu `L` thay đổi thì giá trị pixel, gradient và các mã kết cấu có thể thay đổi. Khi thiếu sáng, lượng tử hóa về 8-bit có thể gộp nhiều mức sáng vào cùng giá trị. Khi cháy sáng, nhiều chi tiết bị dồn về 255. Khi bị che, nội dung mặt không còn được quan sát.

Mục tiêu của pipeline là làm biểu diễn ít nhạy hơn với một số thay đổi của `L`, đồng thời giữ thông tin liên quan biểu cảm. Pipeline **không tách riêng hoặc khôi phục chính xác L và R**, cũng không có cơ chế tái tạo phần mặt bị che.

| Thách thức | Tác động lên đầu vào/model | Cách project đang xử lý | Giới hạn còn lại |
|---|---|---|---|
| Khuôn mặt nhỏ so với nền | Đặc trưng chứa tóc, áo, tường thay vì chủ yếu mắt/miệng | Haar tìm ROI; chuẩn hóa ROI về 128×128 | Không có căn chỉnh theo landmarks; crop sai làm sai toàn chuỗi |
| Thiếu sáng toàn ảnh | Ít mức xám, chi tiết yếu, có thể tăng ảnh hưởng nhiễu | Gamma < 1 nâng vùng tối; DoG/contrast chuẩn hóa tiếp | Không phục hồi được chi tiết đã mất; chưa mô phỏng nhiễu cảm biến trong E4 |
| Ánh sáng không đều | Cấu trúc sáng tối thay đổi theo vị trí | DoG giảm thành phần biến thiên chậm; contrast hạn chế giá trị mạnh | Bóng có biên gắt vẫn tạo cạnh; chưa kiểm chứng đủ bằng ảnh sáng lệch thật |
| Khác mức tương phản | Biên độ đáp ứng ảnh khác nhau | Chuẩn hóa robust và tanh trước LBP; HOG có chuẩn hóa block riêng | Không phải cân bằng histogram/CLAHE; không bảo đảm giữ mọi chi tiết |
| Biểu cảm khác nhau ở vị trí nhỏ | Histogram toàn mặt mất vị trí mắt/miệng | Spatial LBP chia 8×8 vùng | Nhạy với dịch chuyển/cách cắt vì không căn chỉnh mắt/miệng |
| Nhãn mất cân bằng | Lớp nhiều mẫu có thể chi phối huấn luyện và accuracy | SVM class_weight=balanced; báo Macro F1/từng lớp | Không bổ sung thông tin cho lớp ít mẫu hoặc sửa nhãn sai |
| Ảnh test khác webcam | Khác pose, crop, chất lượng, ánh sáng | Chuẩn hóa đầu vào và chẩn đoán cùng ROI | Chưa có domain adaptation hay kiểm chứng webcam có nhãn đủ rộng |
| Realtime trên CPU | Xử lý chậm, request chồng, kết quả đến muộn | Giới hạn kích thước khung, một request chờ, bỏ kết quả cũ | Không có optical flow/Kalman hoặc tracker liên tục |

### 17.2. Gamma: nâng vùng tối nhưng không tự tạo thêm thông tin

Chuẩn hóa `u = I / 255`, code tính:

```text
G = 255 × u^γ, với γ = 0,2
d(u^γ)/du = γ × u^(γ−1)
```

Khi `0 < γ < 1`, các giá trị nhỏ được nâng lên; độ dốc lớn gần 0 cho thấy những sai khác rất nhỏ ở vùng tối cũng có thể được khuếch đại. Do đó bước này có thể nâng cả chi tiết lẫn nhiễu. Pixel 0 vẫn thành 0, pixel 255 vẫn thành 255.

Gamma là hàm đơn điệu tăng. Với LBP lý tưởng chỉ so sánh thứ tự hai giá trị, áp cùng một hàm gamma sẽ giữ nguyên thứ tự đó. **Vì vậy không nên giải thích rằng gamma một mình luôn làm mã LBP tốt hơn.** Trong pipeline này, hiệu quả còn phụ thuộc DoG, chuẩn hóa tương phản, nội suy và lượng tử hóa sau đó.

### 17.3. DoG: bộ lọc không gian, không phải xóa bóng bằng ngữ nghĩa

Code tính trên ảnh gamma dạng float:

```text
D = GaussianBlur(G, σ1) − GaussianBlur(G, σ2)
σ1 = 1; σ2 = 4
kernel_size = 4 × ceil(σ2) + 1 = 17
```

Hai Gaussian đều giữ thành phần hằng, nên khi lấy hiệu, thành phần hằng bị triệt tiêu. Theo góc nhìn tần số, hiệu hai Gaussian làm suy giảm thành phần biến thiên rất chậm và cả một phần tần số rất cao, giữ một dải cấu trúc trung gian. Vì ánh sáng trơn thường biến thiên chậm hơn một số chi tiết mặt, đây là cơ sở của giả thuyết chuẩn hóa ánh sáng.

Nhưng một mép bóng sắc hoặc mask đen cũng tạo cấu trúc trong dải được giữ lại. DoG xử lý cường độ pixel, không biết đó là miệng hay mép che mặt.

`D` có thể âm và được giữ dấu khi tính tiếp; không ép uint8 ngay sau phép trừ. Ảnh DoG trên FE chỉ được ánh xạ về dải hiển thị riêng, trong đó xám giữa ứng với 0. Nó không phải chính mảng float mà model dùng.

### 17.4. Chuẩn hóa tương phản: công thức đúng với code

Với `D` là ảnh DoG, `mean` là trung bình trên toàn ảnh, `α = 0,1`, `τ = 10`, `ε = 10⁻⁸`:

```text
a1 = max[mean(|D|^α)^(1/α), ε]
Z1 = D / a1

a2 = max[mean(min(τ, |Z1|)^α)^(1/α), ε]
Z2 = Z1 / a2

Q = uint8{127,5 × [tanh(Z2 / τ) + 1]}
```

Hai bước chia chuẩn hóa độ lớn đáp ứng; lũy thừa nhỏ và phép chặn giảm mức chi phối của một số giá trị cực đoan trong ước lượng thang đo. `tanh` nén các đáp ứng mạnh về hai đầu dải; `ε` tránh chia cho 0.

Điểm đánh đổi là **mất thông tin do nén và lượng tử hóa**. Nếu nhiều giá trị gần nhau trở thành cùng mức 8-bit, LBP không còn phân biệt được chúng. Trong chẩn đoán E3, biến thể bỏ DoG nhưng vẫn giữ gamma/contrast có mẫu đầu ra gần phẳng; vì vậy cần phân tích sự tương tác của các bước thay vì coi từng bước là bộ lọc luôn có lợi.

### 17.5. Spatial LBP: từ phép so sánh pixel đến vector

Với tâm `q_c`, các điểm lân cận `q_p` lấy trên đường tròn bán kính `R`:

```text
LBP(P,R) = Σ[p=0..P−1] s(q_p − q_c) × 2^p
s(t) = 1 nếu t ≥ 0; ngược lại = 0
```

Code lấy mẫu bằng `cv2.remap` với nội suy tuyến tính và biên `BORDER_REFLECT_101`. Cấu hình chính `P=8`, `R=1` tạo mã 8-bit từ 0 đến 255.

Số lần chuyển bit 0↔1 được đếm trên vòng khép kín. Mẫu có tối đa hai lần chuyển là uniform. Với P=8 có 58 mẫu như vậy; mỗi mẫu được giữ một bin riêng, còn các mẫu khác gom vào bin thứ 59.

**Đây không phải LBP bất biến xoay.** Không có bước xoay mã để gom các hướng tương đương. Việc chia lưới còn khiến vector nhạy với vị trí: mắt bị dời sang ô khác do crop có thể làm histogram thay đổi dù biểu cảm giữ nguyên.

Với histogram `h_j` của ô thứ j:

```text
h = concat(h_1, ..., h_64)         # 64 × 59 = 3.776 phần tử
x = h / max(Σ h_i, 1)            # Chuẩn hóa L1 toàn vector
```

E3 kiểm tra ý nghĩa của giữ vị trí: thay 64 histogram bằng một histogram toàn ảnh làm Macro F1 giảm từ 36,77% xuống 22,30% trên cùng 700 ảnh validation. Đây là bằng chứng trên split đó, chưa phải kết luận cho mọi dữ liệu.

### 17.6. HOG và SVM: baseline khác ở biểu diễn, không chỉ tên model

HOG biểu diễn độ lớn/hướng gradient bằng histogram theo cell. Cấu hình hiện tại có 8×8 cell kích thước 16×16; block 2×2 cell, stride một cell, 9 bin hướng:

```text
số block = 7 × 7 = 49
số phần tử mỗi block = 2 × 2 × 9 = 36
số chiều = 49 × 36 = 1.764
```

HOG dùng chuẩn hóa L2-Hys mặc định của OpenCV trong block. `_gammaCorrection=False` tắt gamma bên trong HOG; baseline cũng không chạy chuỗi Gamma–DoG–contrast của LBP. Do đó “không chuẩn hóa ánh sáng của phương pháp chính” không có nghĩa HOG hoàn toàn không có chuẩn hóa.

Hai SVM dùng kernel:

```text
K(x,z) = exp[−γ_svm × ||x−z||²]
gamma=scale → γ_svm = 1 / [d × Var(X_train)]
class_weight balanced → w_k = N / (K × N_k)
```

Trong đó `d` là số chiều, `N` là tổng mẫu, `K=7` là số lớp, `N_k` là số mẫu lớp k. Trọng số làm mức phạt hiệu dụng của lớp k tỷ lệ với `C × w_k`. Đây là cơ chế cân bằng chi phí, không phải oversampling.

SVC xử lý đa lớp bằng one-vs-one, tương ứng 21 cặp lớp cho bảy lớp. Các điểm phân biệt không tự là xác suất. Cùng đặt `gamma=scale` ở hai pipeline cũng **không có nghĩa giá trị gamma số bằng nhau**, vì số chiều và phương sai vector khác nhau.

### 17.7. Chuẩn hóa vùng mặt và tính nhất quán train/inference

Detector chạy trên ảnh xám có cạnh dài tối đa 960 pixel. Các tham số `detectMultiScale` hiện là `scaleFactor=1.1`, `minNeighbors=5`, `minSize=(24,24)`. Bounding box được đổi về tọa độ ảnh gửi đến API trước khi cắt ROI.

Ngưỡng và bộ Haar này không xử lý đầy đủ góc nghiêng, che khuất hoặc ánh sáng xấu. Code không có face alignment theo mắt/mũi/miệng, không chỉnh phối cảnh và không tự phục hồi ảnh mờ.

Train, dự đoán và phân tích tái sử dụng các hàm chuẩn bị/trích đặc trưng chung. Artifact chứa `feature_version`; loader kiểm tra phiên bản, số chiều và đủ bảy nhãn. Cơ chế này giúp phát hiện việc đưa model HOG vào pipeline LBP hoặc dùng artifact khác phiên bản. Tuy nhiên, nó không tự nhận biết việc sửa công thức mà quên cập nhật chuỗi version; thay đổi thuật toán vẫn cần kiểm tra và quản lý phiên bản đúng.

### 17.8. Thiết kế kiểm chứng: kết quả nào trả lời được câu hỏi nào?

| Câu hỏi kỹ thuật | Bằng chứng hiện có | Có thể kết luận đến đâu? |
|---|---|---|
| Pipeline chính có tốt hơn baseline trên benchmark không? | Cùng 7.178 test: Macro F1 LBP 56,96%; HOG 59,85% | LBP chưa vượt HOG trên benchmark này |
| Giữ vị trí histogram có ích không? | E3 full 36,77% so global LBP 22,30% | Giữ không gian hữu ích trên split E3 |
| Chuỗi chuẩn hóa ánh sáng luôn có ích không? | E3 raw LBP 36,97%, full 36,77% | Chưa chứng minh lợi ích tổng thể; chênh 0,20 điểm phần trăm nhỏ, một seed |
| DoG có vai trò trong chuỗi hiện tại không? | E3 no_DoG 29,64%, full 36,77% | Bỏ DoG làm giảm điểm trên split này; chưa tách được mọi tương tác |
| Pipeline chịu giảm sáng số tốt hơn HOG không? | E4 cap mean 5: LBP 40,23%, HOG 28,76% Macro F1 | Có bằng chứng cho phép giảm sáng đã thử, không suy sang độ rọi camera thật |
| Pipeline chịu che một phần tốt không? | E4 che trái 25%: LBP 350/350 sadness | Có failure mode rõ, chưa giải quyết được kiểu che này |
| Cải tiến tham số đã tạo model tốt hơn chưa? | E5 không có ứng viên đạt tiêu chí | Giữ model cũ; chưa có cải tiến được xác nhận |

Trong E1, các tầng được tính **trước chuẩn hóa** trên mặt xám 128×128:

```text
std_gray = std(I)
dark_ratio = mean(I < 40)
C1: std_gray ≤ 25 và dark_ratio ≤ 0,05
C3: std_gray > 50 hoặc dark_ratio > 0,25
C2: phần còn lại
```

Đây là proxy từ pixel, không phải đo lux, nhãn bóng đổ hoặc thứ tự độ khó được xác nhận. C1 chỉ có 60 ảnh; ba tầng khác cơ cấu nhãn và pose, nên không được xem chúng như một thí nghiệm nhân quả đã kiểm soát.

E2/E3 dùng 2.800 train và 700 validation. E5 dùng 8.000 train và 2.000 validation. Lọc SHA-256 diễn ra trước chia tập: giữ một bản nếu các file trùng byte cùng nhãn, loại cả nhóm nếu file giống hệt nhưng nhãn mâu thuẫn. Split phân tầng theo nhãn, seed 42; không bảo đảm độc lập theo người hoặc loại hết ảnh gần trùng.

Với dữ liệu ánh sáng thật bổ sung, nên báo hai phạm vi riêng:

- **Toàn hệ thống:** ảnh gốc → phát hiện → phân loại; lỗi detector vẫn tính vào thất bại. Báo tỷ lệ phát hiện cùng accuracy/Macro F1 và quy ước tính.
- **Riêng phân loại:** cùng ROI được kiểm tra cho hai model; công bố cách cắt, số ảnh và danh sách ảnh sử dụng. Nếu chỉ dùng các ảnh detector tìm được, phải nói rõ kết quả có điều kiện trên tập con đó.

### 17.9. Xử lý các thách thức ở tầng ứng dụng

Ngoài thuật toán biểu cảm, một số vấn đề kỹ thuật đã được xử lý trong BE/FE:

| Vấn đề | Cơ chế đang có | Phạm vi |
|---|---|---|
| File giả ảnh hoặc ảnh quá lớn | Kiểm tra định dạng/nội dung bằng Pillow, giới hạn byte/pixel, giải mã bằng OpenCV | Không chỉ tin đuôi file hoặc MIME từ client |
| Upload ảnh lớn | FE thu nhỏ giữ tỷ lệ, chuẩn bị JPEG khi cần; backend vẫn kiểm tra độc lập | Không sửa ảnh gốc; không giải quyết méo ROI khi chọn sai chế độ |
| Ảnh đổi trong lúc chờ response | Abort request và kiểm tra phiên yêu cầu trước khi render | Tránh phản hồi cũ thay kết quả của ảnh mới; abort không bảo đảm dừng tính toán đã bắt đầu ở server |
| Camera gửi quá nhanh | Khung cạnh dài tối đa 640, tối đa bốn request/giây, một request chờ | Giảm tải và độ trễ tích lũy, không bảo đảm FPS trên mọi máy |
| Khung mặt cũ vẫn còn | Ẩn nhãn/khung quá hạn, xử lý mất mặt và response cũ | Không có bước dự đoán chuyển động giữa hai lần phát hiện |
| Nạp HOG lặp lại khi phân tích | Nạp lười, cache model thành công, khóa bảo vệ lần nạp | Giảm chi phí nạp lần sau; lần đầu và giữ hai SVM vẫn tốn RAM |

Thời gian trong `/predict` gồm giải mã ảnh, chuẩn bị mặt, đặc trưng và dự đoán; không gồm upload. Trong `/analyze`, thời gian suy luận từng model chỉ đo trích đặc trưng và dự đoán; chuẩn bị ROI được báo riêng. Tổng thời gian phân tích còn gồm tạo ảnh trung gian và có thể gồm nạp baseline lần đầu. Không so hai loại thời gian như cùng một benchmark.

### 17.10. Cách nói chính xác về việc “đã xử lý thách thức”

> Nhóm thiết kế chuỗi Gamma–DoG–chuẩn hóa tương phản nhằm giảm độ nhạy của biểu diễn đối với biến thiên chiếu sáng, sau đó dùng Spatial LBP để giữ thông tin kết cấu theo vị trí và SVM để phân loại. E4 cho thấy pipeline giữ Macro F1 tốt hơn HOG ở các mức giảm sáng đồng đều bằng pixel đã thử. Tuy nhiên, pipeline chưa vượt HOG trên benchmark gốc, chưa chứng minh đầy đủ khả năng xử lý ánh sáng không đều thật, và suy sụp ở phép che đen trái 25%. Vì vậy kết quả được trình bày như đánh giá cơ chế và giới hạn của phương pháp, không khẳng định đã giải quyết hoàn toàn thách thức ánh sáng.

<a id="trinh-bay"></a>

## 18. Cách giải thích project trong khoảng một phút

> Project của nhóm nhận diện bảy loại biểu cảm khuôn mặt bằng thị giác máy tính truyền thống. Nhóm huấn luyện hai bộ phân loại SVM trên FER2013: phương pháp chính dùng Gamma, DoG, chuẩn hóa tương phản và Spatial LBP; baseline dùng HOG. Haar Cascade có sẵn hỗ trợ tìm vùng mặt. Ứng dụng FastAPI và giao diện web cho phép thử ảnh, camera, xem ảnh trung gian và so hai model trên cùng vùng mặt. Trên 7.178 ảnh test đã đánh giá, LBP đạt accuracy 57,84%, HOG đạt 59,77%. Các thí nghiệm khảo sát ảnh hưởng ánh sáng, tham số, thành phần xử lý và điểm thất bại. Kết quả chưa chứng minh phương pháp chính luôn tốt hơn, và cần bổ sung kiểm chứng ánh sáng không đều trên ảnh thật.

## 19. Tài liệu để đọc sâu hơn

- [README: cài đặt, chạy và lệnh thí nghiệm](../README.md).
- [Kiến trúc pipeline](../PIPELINE_ARCHITECTURE.md).
- [Đề tài của project](../DE_TAI_FACEID_EMOTION.md).
- [Đối chiếu yêu cầu PDF và những khoảng trống](PDF_ALIGNMENT_AND_IMPROVEMENT.md).
- [Chi tiết chức năng phân tích và so sánh](ANALYSIS_DEMO.md).
- [Yêu cầu bài tập gốc](<Computer_Vision 32.pdf>).

Tài liệu này giải thích trạng thái hiện tại; không thay thế yêu cầu bài tập hoặc báo cáo kết quả. Không có lượt train/đánh giá mới được thực hiện khi viết tài liệu này.

<a id="ca-minh-hoa"></a>

## 20. Một ca minh họa đi xuyên suốt pipeline

### 20.1. Ảnh và nguồn bằng chứng

Sử dụng ảnh demo [happiness.jpg](../src/api/static/evidence/happiness.jpg), kích thước 48×48, đã có trong project. Tên mẫu biểu thị lớp minh họa; đây không phải xác nhận độc lập về cảm xúc thật của người trong ảnh.

![Ảnh demo đầu vào 48×48](../src/api/static/evidence/happiness.jpg)

Nguồn số liệu là hai lần chẩn đoán đã lưu ngày 26/11/2026: [LBP summary](../experiments/results/20261126_diagnosis_lbp/summary.json) và [HOG summary](../experiments/results/20261126_diagnosis_hog/summary.json). Không phát sinh lượt suy luận mới để viết phần này.

### 20.2. Từ ảnh đến vector và nhãn

1. **Đọc file:** kiểm tra ảnh hợp lệ rồi giải mã thành mảng màu 48×48×3.
2. **Chọn chế độ đã cắt mặt:** không chạy Haar; dùng toàn ảnh và bounding box `[0, 0, 48, 48]`.
3. **Chuẩn bị mặt:** chuyển xám rồi resize 128×128. Vì ảnh gốc vuông nên không bị đổi tỷ lệ rộng/cao.
4. **Nhánh LBP:** Gamma 0,2 → DoG 1/4 → contrast → histogram LBP 3.776 chiều → SVM LBP → `happiness`.
5. **Nhánh HOG:** cùng mặt xám 128×128 → HOG 1.764 chiều → SVM HOG → `happiness`.
6. **Trả về giao diện:** luồng `/analyze` tạo ảnh trung gian và trả hai kết quả để so; luồng `/predict` chỉ trả kết quả model chính, vùng mặt và thời gian.

Chuỗi xử lý LBP đã được lưu thành ảnh:

![Các bước xử lý LBP của ảnh nguyên bản](../experiments/results/20261126_diagnosis_lbp/03_4ffc96d21e_cropped_faces_original_stages.png)

Đọc từ trái sang phải: mặt xám thật → Gamma → DoG có dấu → contrast → đầu vào descriptor. Trong montage chẩn đoán này, cột cuối lặp ảnh contrast vì LBP nhận chính ảnh đó; nó **không phải bản đồ mã LBP**. Bản đồ mã LBP có màu trong chức năng phân tích web là một cách hiển thị khác.

Ảnh Gamma nhìn nhạt hơn không có nghĩa pipeline đã làm mất toàn bộ biểu cảm: đây là một trạng thái trung gian. DoG và contrast tiếp tục biến đổi trước khi tạo vector. Màu đỏ/xanh của DoG trong montage chỉ biểu diễn giá trị dương/âm, không biểu diễn cảm xúc.

### 20.3. Cùng ảnh đó khi che đen 25% bên trái

Probe chẩn đoán được tạo **sau khi có mặt 128×128** bằng `face[:, :32] = 0`. Không chạy detector lại trên ảnh đã che; vì vậy trường hợp này kiểm tra nhánh phân loại với vùng mặt cố định, không đo độ bền detector.

![Mặt đầu vào khi che trái 25%](../experiments/results/20261126_diagnosis_lbp/03_4ffc96d21e_cropped_faces_shadow_25_face.png)

| Điều kiện trên cùng mẫu | Dự đoán LBP | Dự đoán HOG |
|---|---|---|
| Nguyên bản | happiness | happiness |
| Che đen trái 25% | sadness | happiness |

Một số số đo được lấy trực tiếp từ LBP summary, làm tròn để dễ đọc:

| Đại lượng | Nguyên bản | Che trái 25% |
|---|---:|---:|
| Mean mặt xám trước Gamma | 177,56 | 135,93 |
| Std mặt xám trước Gamma | 40,31 | 86,13 |
| Mean ảnh sau contrast | 128,27 | 139,90 |
| Std ảnh sau contrast | 34,42 | 87,44 |
| Số phần tử khác 0 trong vector LBP | 2.542 | 1.821 |
| Tổng vector LBP sau L1 | 1,0 | 1,0 |

Mean ảnh sau contrast tăng dù đầu vào bị che tối cho thấy **độ sáng trung bình sau chuẩn hóa không thể được đọc như mức chiếu sáng ban đầu**. Tổng vector bằng 1 chỉ chứng minh chuẩn hóa L1, không chứng minh nội dung vector còn hữu ích.

### 20.4. Điều rút ra được và điều chưa thể khẳng định

Cùng một mẫu, chỉ thay phần che đã làm nhánh LBP đổi nhãn. Đây là ví dụ cụ thể để trình bày hiện tượng dồn sadness và dùng cùng E4 để giải thích giới hạn.

Tuy nhiên, một ảnh không chứng minh HOG luôn tốt hơn, cũng không xác định riêng DoG hay contrast là nguyên nhân. Muốn tách nguyên nhân phải chạy ablation đã huấn luyện phù hợp trên cùng bộ điều kiện che. Không gọi probe này là thí nghiệm ánh sáng không đều thật vì nó vừa xóa thông tin vừa tạo biên cứng.

### 20.5. Tự xem lại ca này trên ứng dụng

Khởi động server, chọn ảnh mẫu trong tab Nhận diện, chọn **Ảnh đã cắt mặt / FER2013**, rồi nhấn **Phân tích & so sánh**. Để xem trạng thái che, có thể chọn file mặt che 128×128 được liên kết phía trên, vẫn dùng chế độ đã cắt mặt.

Cách này giúp quan sát lại trường hợp, nhưng phiên web mới có thể có khác biệt do chuẩn bị ảnh và môi trường. Bảng phía trên mô tả **kết quả lịch sử trong JSON**, không cam kết mọi request mới sẽ khớp tuyệt đối.

<a id="lua-chon"></a>

## 21. Vì sao chọn các cấu hình hiện tại?

Phải tách **lý do thiết kế hợp lý** với **bằng chứng đã tối ưu**. Bảng dưới giải thích ý nghĩa của lựa chọn hiện tại; không khẳng định mọi lựa chọn đều đã được khảo sát thực nghiệm.

| Quyết định | Cơ sở thiết kế | Trạng thái bằng chứng |
|---|---|---|
| Ảnh xám | Tập trung cấu trúc sáng tối; FER2013 có thông tin ảnh xám | Chưa so màu với xám trên dữ liệu màu độc lập |
| Mặt 128×128 | Kích thước chung thuận tiện cho lưới 8×8 ô 16 pixel và HOG hiện tại | Chưa so 48/64/96/128; không gọi 128 là kích thước tối ưu |
| Gamma 0,2; DoG 1/4 | Cấu hình chuẩn hóa được chọn làm mốc ban đầu | E2 khảo sát lân cận; E5 thử thêm gamma 0,5, chưa xác nhận bản thay thế tốt hơn theo tiêu chí |
| Contrast α=0,1; τ=10 | Chọn chuẩn hóa robust và nén đáp ứng mạnh theo hướng kế thừa | Tham số đang cố định, chưa có khảo sát đầy đủ |
| LBP P=8, R=1 | Mẫu cục bộ nhỏ, 59 bin, số chiều và chi phí tương đối gọn | E2 thử P=16/R=2 nhưng đổi hai yếu tố cùng lúc; chưa tách tác dụng từng yếu tố |
| Lưới LBP 8×8 | Giữ cấu trúc không gian ở nhiều vùng mặt | E3 so với global LBP; chưa so nhiều mật độ lưới |
| SVM RBF | Cho phép ranh giới phi tuyến trên đặc trưng thủ công | Chưa có so sánh đầy đủ linear/poly/RBF; không gọi RBF là tốt nhất |
| C=10, gamma=scale | Cấu hình mốc chung của hai pipeline | E5 so C=1/10/100 cho ba preset LBP; không phải tìm tối ưu toàn bộ không gian |
| class_weight=balanced | Điều chỉnh chi phí lớp ít mẫu | Chưa có ablation có/không class weight |
| HOG làm baseline | Một cách biểu diễn thủ công khác, dùng cùng chính sách SVM | Hợp lệ để so pipeline; chưa chứng minh đóng góp riêng của chuẩn hóa |
| Haar pretrained | Cung cấp vùng mặt với chi phí triển khai thấp trên CPU | Không có benchmark nhiều detector; không xử lý đầy đủ pose/che khuất |
| HTML/CSS/JS + FastAPI | Đủ cho demo ảnh/camera/API và phục vụ cùng cổng | Quyết định triển khai ứng dụng, không phải đóng góp thuật toán |

Nếu được hỏi “Tại sao không dùng CNN?”, câu trả lời phù hợp là: project theo hướng nghiên cứu kỹ thuật thị giác truyền thống và cần giải thích cơ chế, ablation, điểm gãy. Không có thí nghiệm trong project để kết luận mô hình truyền thống chính xác hơn hoặc nhanh hơn mọi mạng sâu.

Nếu được hỏi “Tại sao giữ LBP khi HOG có điểm cao hơn?”, trả lời: LBP là đối tượng nghiên cứu chính, HOG là đối chứng. Báo cáo giữ cả kết quả bất lợi và thuận lợi theo điều kiện; cấu hình triển khai mặc định không được trình bày như bằng chứng LBP thắng.

<a id="tai-lap"></a>

## 22. Tái lập trên máy mới và kiểm tra bản bàn giao

### 22.1. Cần chuẩn bị những gì?

- Mã nguồn project, Python 3.12 phù hợp môi trường đã dùng; notebook train trước đây sử dụng Python 3.12.6.
- `requirements.txt` cho ứng dụng; `requirements-dev.txt` bổ sung công cụ test và thí nghiệm.
- Hai artifact tin cậy trong `models/`; chỉ chạy demo LBP thì cần model chính, chức năng so sánh cần thêm HOG.
- Dataset ở đúng cấu trúc nếu muốn train/đánh giá; mở ứng dụng với model đã có không bắt buộc tải toàn bộ dataset.
- Node.js nếu muốn chạy kiểm thử JavaScript; không cần Node để phục vụ FE hiện tại.

Không nạp `.joblib` từ nguồn không tin cậy: cơ chế giải tuần tự của joblib có thể thực thi mã. Phiên bản scikit-learn và các dependency cần tương thích với môi trường lưu model; đừng tự nâng thư viện rồi cho rằng artifact vẫn chạy giống hệt.

### 22.2. Tạo môi trường sạch

Các lệnh dưới đây dành cho **máy mới chưa có `.venv`**, chạy từ thư mục project:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pip check
```

Nếu chỉ chạy ứng dụng, có thể cài `requirements.txt` thay file dev. Lệnh pip install có thể truy cập registry để tải dependency; đây là hướng dẫn cho người chạy, **không phải thao tác tải/cài đã được thực hiện khi bổ sung tài liệu**. Trong phiên làm việc của agent, truy cập ngoài vẫn cần sự đồng ý theo AGENTS.md.

Các dependency trực tiếp được pin trong requirements; điều đó chưa đóng băng hoàn toàn mọi dependency gián tiếp, hệ điều hành, thư viện số hoặc phần cứng. Tái lập kết quả tương đương không có nghĩa thời gian xử lý hoặc bytes artifact sẽ giống tuyệt đối.

Nếu máy chưa cài Python hoặc dependency pin không có bản phù hợp, phải xử lý môi trường trước; không âm thầm bỏ pin rồi dùng kết quả mới như cùng một giao thức cũ.

### 22.3. Kiểm tra model trước khi chạy

Hai file gốc đã được kiểm tra trước đây có SHA-256:

| Artifact | SHA-256 đã ghi nhận |
|---|---|
| `models/fer.joblib` | `b307f43e2fb0c6ba964d9a4ab8f2bf27d43a3d109db21c660734c86021e2dca2` |
| `models/hog_baseline.joblib` | `994f4b29fc05f73e43e2ce77ceed8bb2fa87c8c616cea516438fcf9487751f77` |

Đối chiếu bằng:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath models/fer.joblib
Get-FileHash -Algorithm SHA256 -LiteralPath models/hog_baseline.joblib
```

Hash khác không tự chứng minh model hỏng, nhưng cho biết đó không phải đúng artifact gốc trong bảng. Khi đó cần truy nguồn phiên bản, feature type và lượt train; không gán số liệu benchmark cũ cho model mới.

### 22.4. Kiểm tra ứng dụng chạy được

Khởi động server bằng lệnh ở mục 15. Dùng terminal thứ hai:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
curl.exe -X POST "http://127.0.0.1:8000/api/v1/predict?cropped_faces=true" -F "file=@src/api/static/evidence/happiness.jpg"
```

`/health` cần báo `model_ready: true`. Request dự đoán cần trả nhãn thuộc bảy lớp, bounding box và latency. Đây là smoke check của luồng ứng dụng, không phải đo accuracy. Nếu cấu hình khác mốc, dùng thông tin model thực tế để giải thích kết quả.

Với FE, kiểm tra thêm bằng tay: upload ảnh, ảnh không mặt, đổi ảnh khi đang chờ, phân tích có/thiếu HOG, mở/đóng camera, chuyển tab và mất mặt trong realtime. Camera phụ thuộc quyền trình duyệt và môi trường localhost/HTTPS.

### 22.5. Kiểm tra code và đánh giá khoa học là hai việc khác nhau

```powershell
.venv\Scripts\python -m pytest tests/ -q
.venv\Scripts\python -m ruff check src tests
node --test tests/frontend.test.cjs tests/evidence.test.cjs
```

Test kiểm tra hợp đồng, nhánh lỗi và tính nhất quán; chúng không chứng minh accuracy cao. Test JavaScript hiện dùng DOM giả lập, chưa thay cho việc xem giao diện trong browser thật. Nếu thiếu Node thì phần test JS chưa được kiểm tra, không báo đã qua.

Muốn đánh giá khoa học, chạy hai lệnh evaluate ở mục 15 trên cùng dữ liệu/chế độ. Với mỗi thư mục kết quả mới, kiểm tra:

| File | Cần xem gì? |
|---|---|
| `summary.json` | Đúng model, dữ liệu, số ảnh thành công/lỗi và chỉ số |
| `predictions.csv` | Mỗi ảnh có nhãn thật, dự đoán hoặc lỗi; đúng danh sách ảnh dự kiến |
| `classification_report.csv` | Không chỉ nhìn accuracy; kiểm tra F1/recall các lớp ít mẫu |
| `confusion_matrix.csv` | Hướng nhầm lẫn chính, kể cả ảnh xử lý lỗi nếu có |
| `REPORT.md` | Giao thức và kết quả để người khác đọc |

Không ghi đè thư mục bằng chứng cũ. E2/E5 resume kiểm tra source/dữ liệu/môi trường; code đã thay đổi có thể không được resume lượt cũ. Khi đó tạo lượt mới thay vì sửa protocol hoặc checksum để vượt kiểm tra.

### 22.6. Chốt bản nộp có thể kiểm tra

Lưu lại commit hoặc bản mã nguồn, phiên bản dependency thực dùng, model hash, dữ liệu/split, seed, tham số, lệnh chạy và thư mục kết quả. Báo cáo phải trỏ đúng lượt đo tương ứng.

Thời gian và RAM phụ thuộc máy. Hai model gốc có kích thước đĩa khoảng 790 MB và 369 MB; RAM lúc nạp và chạy không thể suy trực tiếp bằng tổng dung lượng file. Không có mức RAM tối thiểu đã được benchmark trong tài liệu này.

Bản báo cáo hiện có lưu dấu vết source lịch sử bằng manifest và snapshot. Chạy lại source mới không tự có nghĩa là đã tái lập đúng source tạo báo cáo cũ. Xem [ghi nhận refactor](REFACTOR.md) và [bảo toàn bằng chứng báo cáo](ANALYSIS_DEMO.md).

<a id="nguon-hoc-thuat"></a>

## 23. Nguồn học thuật và ranh giới kế thừa

### 23.1. Các nguồn đã được liệt kê trong báo cáo

Thông tin dưới đây được chép từ [references.bib](../report/references.bib) và cách liên hệ trong [phần công trình liên quan](../report/sections/03_related.tex). **Chưa truy cập bài gốc hoặc xác minh lại metadata trực tuyến trong lần bổ sung này.** Vì vậy đây là bản đồ nguồn của project, không phải tuyên bố đã kiểm chứng độc lập toàn văn từng bài.

| Nguồn trong báo cáo | Phần liên quan | Ranh giới khi sử dụng |
|---|---|---|
| X. Tan và B. Triggs, “Enhanced local texture feature sets for face recognition under difficult lighting conditions,” IEEE TIP, 19(6), 1635–1650, 2010. DOI: `10.1109/TIP.2010.2042645` | Hướng chuẩn hóa Gamma–DoG–contrast trước đặc trưng kết cấu | Công trình về nhận dạng danh tính mặt; không tự chứng minh hiệu quả cho biểu cảm trong project |
| T. Ahonen, A. Hadid và M. Pietikainen, “Face description with local binary patterns: Application to face recognition,” IEEE TPAMI, 28(12), 2037–2041, 2006. DOI: `10.1109/TPAMI.2006.244` | Ý tưởng histogram LBP theo các vùng không gian | Không suy ra lưới 8×8 hiện tại là cấu hình tối ưu cho FER2013 |
| C. Shan, S. Gong và P. W. McOwan, “Facial expression recognition based on Local Binary Patterns: A comprehensive study,” Image and Vision Computing, 27(6), 803–816, 2009. DOI: `10.1016/j.imavis.2008.08.005` | LBP trong tác vụ biểu cảm khuôn mặt | Không chuyển chỉ số của bài sang dataset/split của project |
| Tài liệu scikit-learn SVC, khóa `svc` trong bibliography | API bộ phân loại SVM mà code sử dụng | Tài liệu triển khai không thay thế nguồn học thuật cho mọi luận điểm lý thuyết |
| Mục dữ liệu FER2013, khóa `ferdata` trong bibliography | Bản dữ liệu local đã dùng | Mục hiện tại là mô tả phân phối local; chưa xác minh độc lập nguồn gốc/giấy phép và quá trình gán nhãn |

Bibliography hiện có chưa bao phủ nguồn học thuật riêng cho HOG và Haar. Nếu mở rộng tổng quan tài liệu chính thức, cần tra cứu nguồn gốc tương ứng, đọc phần liên quan rồi cập nhật bibliography; không tự gán trích dẫn hoặc thông số chưa kiểm tra.

### 23.2. Những điều không được suy ra chỉ từ việc có trích dẫn

- Có nguồn về chuẩn hóa ánh sáng không chứng minh code hiện tại tái hiện chính xác toàn bộ phương pháp của bài gốc.
- Có nguồn LBP cho biểu cảm không chứng minh cấu hình hiện tại tối ưu hoặc tốt hơn CNN.
- Có cùng tên dataset không bảo đảm cùng split, cách lọc, căn chỉnh và giao thức đánh giá.
- Có đủ mục tài liệu tham khảo về mặt số lượng không tự đáp ứng chất lượng tổng quan; cần ghi nguồn gốc dữ liệu và liên hệ đúng với từng quyết định kỹ thuật.

Khi bảo vệ, phân biệt ba lớp: **lý thuyết kế thừa từ nguồn**, **cấu hình triển khai trong code**, và **kết luận thực nghiệm trên dữ liệu của project**. Chỉ kết luận lớp thứ ba từ bằng chứng đã đo và công bố đúng phạm vi.
