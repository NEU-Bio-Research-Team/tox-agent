# ToxAgent | Tài liệu thiết kế agent sau dự đoán

**Bộ tài liệu nội bộ, 29–31/12/2026.** Mục tiêu là giúp người dùng hiểu kết quả của predictor và explainer, chất vấn dự đoán bằng bằng chứng và thảo luận khi chưa có dữ liệu trực tiếp. Phân biệt thiết kế đề xuất với bằng chứng chạy thử tại từng phiên bản. Kế hoạch tích hợp K1–K5 là bước tiếp theo sau M0–M3, chưa phải bản phát hành.

**Trạng thái triển khai M0-M3:** xem [implementation-status.md](implementation-status.md) (tiếng Anh, dành cho kỹ sư và nhóm khoa học): đã làm gì, kiểm chứng ở đâu, và việc nào chưa làm.

## Bắt đầu từ câu hỏi của bạn

| Bạn cần gì? | Mở tài liệu |
|---|---|
| Triển khai từng nguồn K1–K5, từ nhập dữ liệu đến cách agent đọc và dẫn đúng đoạn | [Kế hoạch tích hợp tri thức K1 đến K5](knowledge-integration-k1-k5.md) · [Lộ trình theo PR](knowledge-integration-k1-k5.md#lộ-trình-triển-khai-theo-pr) |
| Tái lập các lỗi đọc nhầm, locator, thứ tự phép đo và kết quả tìm kiếm Việt–Anh | [Sổ kiểm chứng truy xuất K1 đến K5](../../internal/audit/agent-layer-2026-12-31/knowledge-retrieval.md) |
| Hiểu vì sao chạy lâu nhưng không phát hành, kiểm tra luồng ngắn và sâu | [Điều tra và thiết kế phân bổ công sức](adaptive-research-2026-12-30.md) |
| Thống nhất mục tiêu, phạm vi và phân công trong buổi họp | [Tóm tắt điều hành cho nhóm](executive-summary.md) |
| Hình dung người dùng sẽ hỏi gì, xem gì và làm gì tiếp theo | [72 tình huống và thiết kế agent sau dự đoán](design-and-use-cases.md) |
| Xác định chỗ dễ hiểu sai trong chat, trích dẫn, hồ sơ và bản xuất | [Kiểm toán kiến trúc agent và trải nghiệm đầu ra](../../internal/audit/agent-layer-2026-12-29/architecture-audit.md) |
| Kiểm tra lại một phát hiện bằng các phép dò ngoại tuyến | [Sổ tái lập kiểm chứng agent và output](../../internal/audit/agent-layer-2026-12-29/evidence-notebook.md) |

## Mở nhanh trong bản thiết kế

| Chủ đề | Phần nên đọc |
|---|---|
| Trải nghiệm sản phẩm | [Sáu hội thoại mẫu](design-and-use-cases.md#sáu-trải-nghiệm-nên-cho-nhóm-xem-trước) · [Danh mục U01–U72](design-and-use-cases.md#danh-mục-72-tình-huống) |
| Kiến trúc | [Luồng xử lý](design-and-use-cases.md#luồng-xử-lý-đề-xuất) · [Cách lập luận khi thiếu dữ kiện](design-and-use-cases.md#hợp-đồng-khoa-học-cho-hợp-chất-chưa-có-dữ-kiện) |
| Tìm kiếm và tri thức | [Công cụ và MCP](design-and-use-cases.md#nên-kết-nối-thêm-công-cụ-nào) · [Skill](design-and-use-cases.md#bộ-skill-nên-có) · [Thu thập tài liệu và RAG](design-and-use-cases.md#kế-hoạch-thu-thập-tri-thức-và-triển-khai-rag) |
| Đầu ra đa phương thức | [Chọn hình, bảng và tương tác](design-and-use-cases.md#để-agent-chủ-động-chọn-cách-vẽ) · [Kịch bản demo](design-and-use-cases.md#kịch-bản-demo-cho-buổi-nhóm) |
| Thử nghiệm | [Các mốc M0–M3](design-and-use-cases.md#xây-theo-bốn-mốc-có-thể-trình-diễn) · [Kiểm thử 17 tình huống P0](design-and-use-cases.md#từ-17-tình-huống-p0-đến-kiểm-thử) · [Đo giá trị của agent](design-and-use-cases.md#đánh-giá-giá-trị-gia-tăng-của-agent) |

## Khi bắt đầu triển khai

1. Đọc [kiến trúc hiện tại](../../agent-layer/architecture.md) và [quy tắc đối chiếu bằng chứng](../../agent-layer/evidence-standing.md) trước khi chọn phần cần thay đổi. Đối chiếu thêm với [nghiên cứu về đầu ra trực quan](../../research/agent-rich-output-2026-12-28.md) để tránh xây lại phần đã có.
2. Dùng ca giả định X-17 để thử câu hỏi “Nếu bỏ nguồn này thì sao?”. Điểm gốc phải giữ nguyên; nhận định chỉ thay đổi theo bằng chứng được chọn và thao tác thử phải hoàn nguyên được.
3. Dùng ca giả định Y-04 để kiểm tra việc vận dụng lý thuyết. Một tài liệu nền có thể giải thích giới hạn của phép thử nhưng không thay thế phép đo của Y-04.

Để đọc kết quả nghiên cứu, xem [giao thức đánh giá](../../research/ladder-benchmark-protocol.md) và [báo cáo thử nghiệm](../../results/ladder-benchmark-2026-12-24.md). Sổ tái lập không chứa dữ liệu benchmark nội bộ; xem [điều kiện chạy](../../internal/audit/agent-layer-2026-12-29/evidence-notebook.md#cách-chạy) trước khi so kết quả.
