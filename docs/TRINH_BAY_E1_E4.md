# Xem và trình bày E1–E4

Các thí nghiệm đã hoàn tất nằm trong `experiments/results`. **Không cần chạy lại để xem hoặc trình bày.** Mở file Markdown trong VS Code rồi nhấn `Ctrl+Shift+V` để xem bảng và ảnh; file PNG mở trực tiếp hoặc chèn vào slide.

## 1. Mở đúng bộ kết quả

| Thí nghiệm | Báo cáo chính | Biểu đồ để chèn slide | Ảnh minh họa |
|---|---|---|---|
| E1 — phân tầng độ khó | [REPORT.md](../experiments/results/20261125_190458_E1/REPORT.md) | [tier_metrics.png](../experiments/results/20261125_190458_E1/tier_metrics.png) | [tier_examples.png](../experiments/results/20261125_190458_E1/tier_examples.png), [failure_examples.png](../experiments/results/20261125_190458_E1/failure_examples.png) |
| E2 — khảo sát tham số | [REPORT.md](../experiments/results/20261125_191312_E2/REPORT.md) | [parameter_metrics.png](../experiments/results/20261125_191312_E2/parameter_metrics.png) | [reference](../experiments/results/20261125_191312_E2/intermediate_reference.png), [gamma 0,5](../experiments/results/20261125_191312_E2/intermediate_gamma_0.5.png) |
| E3 — bỏ thành phần | [REPORT.md](../experiments/results/20261125_195717_E3/REPORT.md) | [ablation_metrics.png](../experiments/results/20261125_195717_E3/ablation_metrics.png) | [ablation_intermediates.png](../experiments/results/20261125_195717_E3/ablation_intermediates.png) |
| E4 — điểm gãy | [REPORT.md](../experiments/results/20261125_201216_E4/REPORT.md) | [failure_curves.png](../experiments/results/20261125_201216_E4/failure_curves.png) | [degradation_examples.png](../experiments/results/20261125_201216_E4/degradation_examples.png), [failure_examples.png](../experiments/results/20261125_201216_E4/failure_examples.png) |

Các file `metrics.csv`/`tier_metrics.csv` chứa số gốc; `predictions_*.csv` chứa dự đoán từng ảnh; `protocol.json`/`summary.json` ghi giao thức và thông tin lượt đo. Khi cần trả lời câu hỏi sâu, mở các file này thay vì đoán từ biểu đồ.

## 2. Trình bày theo một câu hỏi cho mỗi thí nghiệm

### E1 — Baseline và phương pháp chính thay đổi thế nào theo tầng ảnh?

**Cách làm:** dùng lại kết quả hai model trên cùng 7.178 ảnh test. Chia ảnh thành C1/C2/C3 theo độ lệch chuẩn mức xám và tỷ lệ pixel tối trước chuẩn hóa.

| Tầng | N | HOG accuracy | LBP accuracy |
|---|---:|---:|---:|
| C1 | 60 | 71,67% | 66,67% |
| C2 | 2.836 | 61,00% | 58,18% |
| C3 | 4.282 | 58,78% | 57,50% |

**Nên hiện:** `tier_metrics.png` và một vài ảnh từ `tier_examples.png`/`failure_examples.png`.

**Câu nói khi trình bày:** “HOG có accuracy giảm qua ba tầng, nhưng LBP chưa vượt baseline. Các tầng chỉ là chỉ báo từ pixel; tóc, nền, pose và cơ cấu nhãn cũng khác nhau, nên chưa thể khẳng định ánh sáng là nguyên nhân duy nhất.”

Không nói mọi chỉ số đều giảm: Macro F1 HOG tăng nhẹ từ C2 sang C3. C1 chỉ có 60 ảnh, nên nêu rõ quy mô nhỏ. Xem thêm phân tích trong báo cáo E1.

### E2 — Đổi tham số thì chất lượng và chi phí thay đổi ra sao?

**Cách làm:** từ dữ liệu phát triển đã lọc trùng, chọn 3.500 ảnh, chia 2.800 train/700 validation seed 42. Fit SVM riêng cho chín cấu hình Gamma/DoG/LBP; giữ chính sách SVM cố định.

| Cấu hình tiêu biểu | Accuracy validation | Macro F1 validation |
|---|---:|---:|
| Reference gamma 0,2 | 43,86% | 36,77% |
| Gamma 0,5 | 45,00% | 37,74% |
| LBP P=16, R=2 | 42,29% | 35,20% |

**Nên hiện:** `parameter_metrics.png`, rồi đặt hai ảnh intermediate reference/gamma 0,5 cạnh nhau nếu cần giải thích thay đổi ảnh xử lý.

**Câu nói khi trình bày:** “Gamma 0,5 có Macro F1 cao nhất trong các cấu hình đã thử trên split này. Tăng độ phức tạp LBP lên P=16/R=2 không làm điểm tốt hơn và thời gian fit tăng nhiều. Đây là khảo sát một split, chưa phải tối ưu toàn cục hoặc model production mới.”

Không so 45% validation ở đây với 57,84% test của model chính rồi kết luận việc đổi gamma làm giảm accuracy; hai lượt có tập train và tập đánh giá khác nhau. Các tham số contrast chưa được khảo sát đầy đủ; hai cấu hình LBP đổi P và R cùng lúc.

### E3 — Thành phần nào thực sự đóng góp?

**Cách làm:** giữ nguyên split E2. Bỏ từng phần rồi fit SVM phù hợp với biểu diễn mới, không chỉ tắt bước xử lý khi dự đoán bằng weights cũ.

| Biến thể | Macro F1 validation |
|---|---:|
| Full pipeline | 36,77% |
| Bỏ DoG | 29,64% |
| Bỏ toàn bộ chuẩn hóa ánh sáng | 36,97% |
| Bỏ lưới không gian, dùng global LBP | 22,30% |

**Nên hiện:** `ablation_metrics.png` và `ablation_intermediates.png`.

**Câu nói khi trình bày:** “Giữ thông tin không gian của LBP có ích rõ trên split này. Bỏ DoG trong chuỗi còn lại làm điểm giảm, nhưng bỏ cả chuẩn hóa ánh sáng lại nhỉnh hơn full 0,20 điểm phần trăm. Vì vậy chưa thể kết luận chuỗi chuẩn hóa luôn có lợi; các bước còn tương tác với nhau.”

Không coi chênh nhỏ 0,20 điểm phần trăm là cải tiến chắc chắn khi chưa lặp nhiều seed hoặc có kiểm định. Xem [OBSERVATIONS.md](../experiments/results/20261125_195717_E3/OBSERVATIONS.md) để đọc chẩn đoán sâu hơn.

### E4 — Khi ảnh xấu dần, phương pháp hỏng ở đâu?

**Cách làm:** giữ model đóng băng, chọn cố định 350 ảnh test, áp dụng các mức giảm sáng đồng đều bằng pixel và các mức che đen bên trái. Không train tại đây.

| Điều kiện tiêu biểu | HOG Macro F1 | LBP Macro F1 |
|---|---:|---:|
| Ảnh gốc trên mẫu 350 ảnh | 61,76% | 58,50% |
| Giới hạn mean ở mức 5 | 28,76% | 40,23% |
| Che đen trái 25% | 45,79% | 4,24% |

**Nên hiện:** `failure_curves.png`, thêm `degradation_examples.png` để giải thích phép biến đổi và một ca trong `failure_examples.png`.

**Câu nói khi trình bày:** “LBP giữ kết quả tốt hơn HOG ở các mức giảm sáng số đã thử, nhưng sụp đổ với mask trái 25%: cả 350 ảnh thành sadness. Đây là giới hạn rõ của pipeline. Mask vừa xóa thông tin vừa thêm biên cứng, không phải bóng đổ mềm ngoài thực tế.”

Không gọi mức pixel 5 là 5 lux; phép giảm sáng không mô phỏng đủ camera thật hoặc nhiễu cảm biến. Khi ảnh đen hoàn toàn, mọi ảnh mất thông tin nên một nhãn cố định không cho thấy hệ thống còn nhận diện được. Xem [OBSERVATIONS.md](../experiments/results/20261125_201216_E4/OBSERVATIONS.md).

## 3. Phần ảnh thật đặt sau E1–E4

Mở [hướng dẫn và bảng kết quả ảnh thật](REAL_PHOTOS.md), [báo cáo đo](../experiments/results/20261202_real_photos_frozen_v2/REPORT.md) và [phân tích lỗi](../experiments/results/20261202_real_photos_frozen_v2/ERROR_ANALYSIS.md).

Trình bày đây là **kiểm chứng bổ sung trên ảnh thật**, không đổi tên thành E2 và không thay số liệu cũ. Có 90 ảnh từ ba mã người; sau loại một bản trùng còn 89 ảnh. Accuracy toàn hệ thống: LBP 30,34%, HOG 24,72%. Haar trả một box ở 67 ảnh nhưng đã thấy một ca định vị sai; không coi toàn bộ 67 box là mặt đúng.

**Câu nói:** “Ảnh thật bộc lộ thêm giới hạn ở detector và sự khác biệt đầu vào so với FER2013. Vì vậy hướng cải thiện tiếp theo là xác minh ROI rồi đánh giá riêng bộ phân loại trên cùng vùng mặt đúng, trước khi train thêm.”

## 4. Thứ tự khi thuyết trình

1. Nêu pipeline và baseline, sau đó chỉ số tổng thể FER2013.
2. E1: kết quả theo tầng ảnh và giới hạn của cách chia tầng.
3. E2: độ nhạy tham số và chi phí, không nhầm validation với test.
4. E3: đóng góp/tương tác của thành phần, kể cả kết quả không có lợi.
5. E4: điều kiện giữ được chất lượng và điều kiện làm phương pháp sụp đổ.
6. Ảnh thật: lỗi phát hiện, ROI và phân loại; kết luận có giới hạn.

Mỗi thí nghiệm có thể dùng một slide gồm câu hỏi, một biểu đồ, kết quả chính và một giới hạn. Không cần đưa toàn bộ CSV lên slide; giữ chúng làm bằng chứng để trả lời câu hỏi.
