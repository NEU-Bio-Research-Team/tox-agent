# SMILESGNN: phạm vi khảo sát sau v8

Đây là phân tích thăm dò sau khi đã biết kết quả v8, không phải đăng ký trước. Chỉ dùng các bảng đã công bố nội bộ để mô tả frozen test, không thử tổ hợp mới trên test. Mọi phép tính mới dùng nhãn train, không dùng validation, test, external, ClinTox hoặc mẫu xác nhận explainer.

## Checklist

- [x] Đối chiếu phiên Claude Code kết thúc 08:52 KST ngày 30/12/2026, bảng v8 và hai cohort frozen test của bảng master. Kiểm tra loại mô hình, số seed, phép gộp và nguồn tham chiếu.
- [x] Đọc đường đi graph, sequence, pooling, pretraining, teacher, nhãn thiếu và RF. Phân biệt cùng kiến trúc với cùng lượt fit và cùng thước đo.
- [x] Dùng đúng phân hoạch p2/p3 và nhãn train: chạy lại RF theo công thức checkpoint-eval trong từng fold. So với RF CV đã lưu, đối chứng C, A và distillation. Không dùng kết quả này để đổi cách chấm v8.
- [x] Đo giá trị biên của context so với ký hiệu nguyên tử; tách lợi ích do gộp nhiều fit khỏi lợi ích do thiết kế. Kiểm tra cặp xếp hạng, nhóm scaffold, AP và Brier.
- [x] Kiểm tra khả năng tận dụng thông tin giữa các tác vụ Tox21 bằng dự đoán inner-OOF đã có; không dùng nhãn task khác ở inference.
- [x] Đối chiếu paper gốc, phương pháp mới và bằng chứng trái chiều: kiến trúc, tiền huấn luyện, hàm mục tiêu, đánh giá ngoài phân phối.
- [x] Viết thiết kế v9, đối chứng và điều kiện bác bỏ. Tách bài toán hệ lai đạt điểm cao khỏi chứng minh giá trị của SMILESGNN độc lập.

## Giới hạn

Không chạy huấn luyện dài hoặc đổi checkpoint. Dùng CPU cho chẩn đoán và chỉ ghi vào thư mục nghiên cứu riêng. Không dùng lại logit v5 được tính từ phân hoạch khác làm đầu vào của p2/p3. Cả p2 lẫn p3 đều chứa cùng phân tử train, không được gọi p3 là tập độc lập.

## Bổ sung sau khi thấy dữ liệu

Các phân tích cấu trúc, bộ dò tuyến tính, phép thử 1.092 chiều và phân rã theo khoảng cách là hậu kiểm, không phải giả thuyết khóa sẵn. Prototype v9 chỉ qua kiểm thử kỹ thuật trên CPU. Không có con số AUROC của v9 đã fine-tune.
