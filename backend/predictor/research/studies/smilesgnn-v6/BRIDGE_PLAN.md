# Thử nghiệm bổ sung sau CV v6

Lý do. Pair so với PairG giảm 0,006 trên CV hERG. Aug hơn NoCtx chỉ khoảng 0,0006 ở Tox21. Trong Pair, CNN không thấy đồ thị khi đọc chuỗi, còn GIN không cập nhật theo chuỗi lúc học nhãn. Kiểm tra việc trao đổi hai chiều bằng một họ mới. Đây là câu hỏi nảy sinh sau khi đọc kết quả đầu, không thay giả thuyết chính hay tạo dữ liệu độc lập.

- Bridge đưa trạng thái GIN vào đúng token trước CNN. Lấy lại các trạng thái theo chỉ số nguyên tử, sau đó truyền thông điệp trên liên kết thật. Mỗi mẫu học trên một trong bốn cách viết. Đánh giá chính dùng canonical.
- OneWay bỏ riêng chiều từ đồ thị sang CNN, giữ chiều về đồ thị. Lex chỉ cho mỗi nguyên tử đọc ký hiệu của chính nó qua MLP cùng cỡ. Graph bỏ cả ký hiệu chuỗi. Chain bỏ GIN và thông điệp theo liên kết. Giữ đầu gộp và lịch học giống nhau.
- Dùng chính các fold trong CV_PLAN.md, seed 0–2, 8 epoch, không chọn theo fold. Cả validation gốc cũng chỉ chấm sau đúng 8 epoch. Không thay cấu hình dựa trên kết quả. So với Aug, PairG và RF cùng lịch CV. Kết quả validation so với các mạng có early stopping chỉ có tính tham khảo.
- Tiêu chí cho cơ chế hai chiều là Bridge hơn OneWay và Lex, đồng thời hơn nhánh đơn mạnh nhất tối thiểu 0,010 trung bình fold trên hERG, không giảm quá 0,010 trên Tox21. Báo riêng mức so với RF và sự lặp lại theo fold. Nếu trượt, dừng vòng này và chuyển sang đề xuất nghiên cứu có thêm nguồn thông tin.
