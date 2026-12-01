# E3 — Nhận xét và chẩn đoán ảnh mẫu

- **Motivation/Background**: Diễn giải kết quả ablation thực tế.
- **Purpose**: Phân biệt kết quả quan sát với cơ chế chưa được chứng minh.
- **Overview Pipeline**: Đối chiếu CSV, xem hình và đo ảnh mẫu trước LBP.
- **Detailed Plan**: So sánh các biến thể và phân tích lượng tử hóa.
- **References**: [Báo cáo](REPORT.md), [số đo ảnh mẫu](sample_intensity_audit.json).
- **Created**: 2026-11-25T20:02:55+07:00
- **Last Updated**: 2026-11-25T20:02:55+07:00

> **5W1H**
> - **What**: Nhận xét bốn biến thể E3 và một ảnh mẫu validation.
> - **Why**: Tránh quy mọi chênh lệch cho ánh sáng.
> - **When**: 2026-11-25T20:02:55+07:00; split E2 seed 42.
> - **Where**: CPU local; số đo và hình trong cùng thư mục.
> - **Who**: Dự án FER, phục vụ BTL.
> - **How**: Cùng 2.800 train / 700 validation; đo dải pixel sau xử lý trên ảnh mẫu cố định.

## Diễn giải lượt local và kiểm tra ảnh mẫu

Trên cùng split phát triển E2 (seed 42, 2.800 train / 700 validation), bỏ toàn bộ chuẩn hóa ánh sáng đạt Macro-F1 36,97%, so với full 36,77%: chênh +0,20 điểm phần trăm. Chênh lệch nhỏ, chưa có kiểm định hoặc xác nhận độc lập; kết quả này **chưa chứng minh chuỗi chuẩn hóa hiện tại cải thiện trên LBP ảnh thô**. Không đổi ngưỡng hoặc loại ảnh để làm full thắng.

Global LBP giảm Macro-F1 14,47 điểm phần trăm so với full. Quan sát này ủng hộ việc giữ thông tin vị trí qua chia ô trong cấu hình đang xét, đồng thời số chiều và gamma=scale cũng thay đổi nên chưa tách riêng mọi cơ chế.

Đã kiểm tra trực quan `ablation_intermediates.png` và đo trên đúng một ảnh validation `angry/Training_11185740.jpg`; xem [số đo và hash ảnh](sample_intensity_audit.json). Trước LBP, full có dải xám 8–224 với 210 mức phân biệt, còn no_dog chỉ có dải 135–141 với 7 mức phân biệt. Trên mẫu này, giữ Gamma và contrast nhưng bỏ DoG làm ảnh sau chuẩn hóa gần phẳng; lượng tử hóa về uint8 có thể làm mất các so sánh lân cận của LBP.

Đây là chẩn đoán một ảnh, chưa phải thống kê toàn bộ tập. Mức giảm 7,14 điểm phần trăm của no_dog phản ánh tương tác giữa các bước và biểu diễn, **không đủ để kết luận riêng rằng DoG đã sửa được bóng đổ**. Cần kiểm chứng trên dữ liệu ánh sáng có kiểm soát và split độc lập trước khi chọn pipeline cuối.

