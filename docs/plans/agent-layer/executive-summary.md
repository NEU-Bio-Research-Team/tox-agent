# ToxAgent | Tóm tắt điều hành cho nhóm

**Quyết định đề xuất:** Xây lớp agent như một cộng sự nghiên cứu sau predictor và explainer. Agent giúp người dùng hiểu kết quả, tìm bằng chứng có thể bác bỏ nó và thảo luận phần chưa biết. Không cần thay predictor hay chuyển sang hệ nhiều agent để bắt đầu.

## Người dùng sẽ nhận được gì?

| Tình huống | Câu trả lời cần có |
|---|---|
| Muốn hiểu kết quả | Trả đúng điểm, nhãn, ngưỡng và phạm vi. Nêu vùng mà explainer đánh dấu và giới hạn của phương pháp, không suy ra cơ chế. |
| Có phép đo phù hợp | Đặt dự đoán cạnh bằng chứng trên chính hợp chất. Nêu rõ cùng hướng hay cần xem lại, cho mở đúng nguồn và giữ nguyên kết quả gốc. |
| Các nguồn bất đồng | Chỉ ra khác biệt về đối tượng, phép đo và điều kiện. Không chọn phe theo số bài báo. |
| Hợp chất chưa có dữ liệu trực tiếp | Dùng lý thuyết có nguồn và dữ liệu gián tiếp để nêu giả thuyết cạnh tranh. Hỏi một câu có thể thay đổi nhận định, không tự xác nhận nhãn. |

## Làm trước việc gì?

1. **Bảo toàn bằng chứng:** Chat, hồ sơ, hình và bản xuất cùng đọc một kết quả đã duyệt. Không phát bản nháp qua tiến độ. Mỗi con số và nhận định quan trọng mở đúng trường hoặc đoạn nguồn.
2. **Thử nghiệm với hERG:** Từ “Giải thích” sang “Tìm phản chứng” rồi “Nếu bỏ nguồn này thì sao?”. Agent chọn biểu đồ từ dữ liệu, sơ đồ lý thuyết hoặc hình gốc có quyền dùng.
3. **Mở rộng tri thức:** Dùng skill theo nhiệm vụ, kho tài liệu truy xuất theo ngữ cảnh (RAG) và công cụ tìm kiếm web qua MCP. Chỉ dùng bản gốc đã kiểm tra làm căn cứ.

## Tiêu chí quyết định mở rộng

So sánh người đọc chỉ xem thẻ bằng chứng với người đọc có thêm lời giải thích của agent. Chỉ mở rộng khi họ phân biệt tốt hơn dự đoán, phép đo và giả thuyết mà không tăng số lần tin nhầm. Lỗi trỏ sai nguồn hoặc công bố nội dung bị giữ là điều kiện dừng phát hành.

**Phân công:** Nhóm khoa học chốt quy tắc đối chiếu và ca kiểm thử; backend giữ nguồn, quyền và phiên bản; frontend thiết kế hội thoại và hình; nhóm đánh giá đo độ đúng và thời gian người dùng cần để kiểm chứng.

[Mục lục](README.md) · [Bản thiết kế và 72 tình huống](design-and-use-cases.md) · [Kịch bản demo](design-and-use-cases.md#kịch-bản-demo-cho-buổi-nhóm)
