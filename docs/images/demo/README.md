# Ảnh minh họa và ảnh kiểm tra giao diện

- **Motivation/Background**: Ảnh kiểm tra từng nằm trong thư mục tạm bị Git bỏ qua.
- **Purpose**: Giữ ảnh gốc để chọn minh họa cho báo cáo và thuyết trình.
- **Overview Pipeline**: Chuyển file từ .tmp, giữ nguyên bytes và kiểm tra SHA-256.
- **Detailed Plan**: Danh sách ảnh giao diện và ảnh đầu vào dưới đây.
- **References**: [Hướng dẫn dự án](../../../README.md), [kiến trúc](../../../PIPELINE_ARCHITECTURE.md).
- **Created**: 2026-11-26T09:07:17+07:00
- **Last Updated**: 2026-11-26T09:19:49+07:00

Các tên apple/playful/eda/three-tab mô tả các lần kiểm tra giao diện trước đây; không mặc định tất cả đều là giao diện cuối. Khi làm báo cáo, chọn ảnh khớp phiên bản đang trình bày. Không có ảnh nào được nén lại, resize hay chỉnh sửa trong lần di chuyển này.

## Ảnh giao diện và hiển thị kết quả

- [apple-data-1440.png](apple-data-1440.png)
- [apple-data-390.png](apple-data-390.png)
- [apple-evaluation-1440.png](apple-evaluation-1440.png)
- [apple-evaluation-390.png](apple-evaluation-390.png)
- [apple-predict-1440.png](apple-predict-1440.png)
- [apple-predict-390.png](apple-predict-390.png)
- [camera-tab-captured-image.png](camera-tab-captured-image.png)
- [camera-tab-desktop.png](camera-tab-desktop.png)
- [camera-tab-mobile.png](camera-tab-mobile.png)
- [eda-data-1440.png](eda-data-1440.png)
- [eda-data-390.png](eda-data-390.png)
- [eda-evaluation-1440.png](eda-evaluation-1440.png)
- [eda-evaluation-390.png](eda-evaluation-390.png)
- [fer-desktop-initial.png](fer-desktop-initial.png)
- [fer-desktop-result.png](fer-desktop-result.png)
- [fer-final-1440.png](fer-final-1440.png)
- [fer-final-390.png](fer-final-390.png)
- [fer-mobile-result.png](fer-mobile-result.png)
- [fer-test-labels-preview.png](fer-test-labels-preview.png)
- [playful-data-1440.png](playful-data-1440.png)
- [playful-data-390.png](playful-data-390.png)
- [playful-evaluation-1440.png](playful-evaluation-1440.png)
- [playful-evaluation-390.png](playful-evaluation-390.png)
- [playful-flow-desktop-initial.png](playful-flow-desktop-initial.png)
- [playful-flow-desktop-result.png](playful-flow-desktop-result.png)
- [playful-flow-mobile-result.png](playful-flow-mobile-result.png)
- [playful-predict-1440.png](playful-predict-1440.png)
- [playful-predict-390.png](playful-predict-390.png)
- [three-tab-desktop-initial.png](three-tab-desktop-initial.png)
- [three-tab-desktop-result.png](three-tab-desktop-result.png)
- [three-tab-mobile-preview-final.png](three-tab-mobile-preview-final.png)
- [three-tab-mobile-result.png](three-tab-mobile-result.png)
- [three-tab-tabs-data-1440.png](three-tab-tabs-data-1440.png)
- [three-tab-tabs-data-390.png](three-tab-tabs-data-390.png)
- [three-tab-tabs-evaluation-1440.png](three-tab-tabs-evaluation-1440.png)
- [three-tab-tabs-evaluation-390.png](three-tab-tabs-evaluation-390.png)

## Ảnh đầu vào kiểm tra tỉ lệ

Đây là dữ liệu kiểm tra ảnh ngang/dọc, không phải screenshot giao diện hoặc kết quả thực nghiệm.

- [fer-landscape.png](fer-landscape.png)
- [fer-portrait.png](fer-portrait.png)

Biểu đồ, ảnh trung gian, CSV và báo cáo thí nghiệm vẫn giữ nguyên trong [experiments/results](../../../experiments/results). Ảnh ở thư mục con của .tmp chưa được di chuyển hoặc xóa.
