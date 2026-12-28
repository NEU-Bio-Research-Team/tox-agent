# Kế hoạch sàng lọc SMILESGNN v6

Ghi trước khi chạy các mạng v6, ngày 28/12/2026. Đây là thăm dò trên validation đã dùng ở v3–v5. Mã mới chỉ đọc hai split train và val của từng bộ. Không chạy trên test, hERG ngoài hay bộ xác nhận explainer. Không thay dữ liệu hay kết quả cũ.

## Câu hỏi và phép thử chính

Ghép đặc trưng chuỗi và đồ thị tại từng nguyên tử, rồi học tương tác giữa các nguyên tử theo khoảng cách liên kết, có tạo lợi ích ngoài nhánh mạnh hơn? Chọn **Pair** làm giả thuyết chính, hERG là tiêu chí chính, Tox21 macro là kiểm tra thứ hai. Dùng lại GIN cố định từ `ckpt/hu_multi.pt` được huấn luyện trên ZINC đã lọc. Không đưa fingerprint, descriptor hay đầu ra RF vào mạng khi học nhãn hoặc suy luận. Tách rõ tri thức từ mục tiêu tiền huấn luyện.

| Mã | Phép thử |
|---|---|
| S | Chỉ CNN trên token SMILES, đọc tại vị trí nguyên tử |
| G | Chỉ GIN và lớp học trên nút |
| Late | Gộp hai nhánh riêng, sau đó ghép |
| Atom | Ghép đúng nguyên tử trước khi gộp |
| Pair | Atom và tương tác theo khoảng cách đường đi ngắn nhất |
| PairG | Bỏ chuỗi khỏi Pair, giữ xử lý theo khoảng cách |
| Shuffle | Pair với vị trí ghép chuỗi hoán vị trong từng phân tử, cả lúc học và đánh giá |
| Aug | Pair với chuỗi canonical và các cách duyệt khác khi học |

Các cặp chính là Pair so với PairG, S, Shuffle, Atom, Late. So cả G, Z1_sg_d01, G2_q, RF bank và S_b1. Chạy riêng từng bộ với seed 0, 1, 2. Chọn epoch theo AUROC validation trên canonical, cùng ngân sách trong v6. Mất mát BCE che nhãn thiếu, trọng số mỗi nhiệm vụ ngang nhau. So trung bình AUROC của mô hình đơn và báo riêng AUROC của xác suất trung bình ba seed. Chẩn đoán độ nhạy bằng cách viết lại, phân tầng Tanimoto và kiểm tra bỏ parent trùng train. Không chọn biến thể bằng các lát cắt này.

## Quyết định

Theo ngưỡng sàng lọc của v3, đòi trung bình validation tăng ít nhất 0,010 so với nhánh đơn mạnh nhất và so với Z1 để ưu tiên phát triển tiếp, không giảm quá 0,010 ở bộ kia. Chỉ quy lợi ích cho ghép đúng vị trí khi cũng hơn Shuffle. So riêng với RF và S_b1 để biết khoảng cách thật. Khoảng bootstrap ghép cặp cho ensemble chỉ để mô tả, không hiệu chỉnh việc chọn epoch bằng validation. Không coi seed mới là tập độc lập. Không tìm kiến trúc bằng CTS5 vì 59 mẫu dương.

Nếu tiến tới xác nhận, khóa trước kiến trúc, đối chứng mạnh nhất cùng ngân sách, tiêu chí chính, quy tắc lọc và tập mới. Đòi biên tối thiểu +0,020 AUROC trên tiêu chí chính so với baseline fingerprint mạnh, khoảng ghép cặp loại 0, không giảm đáng kể bộ khác và kiểm tra loại nhánh đạt. Muốn nói thắng cả ba bộ cần chứng cứ riêng trên từng bộ.
