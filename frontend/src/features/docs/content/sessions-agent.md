Session là nơi công việc được giữ lại. Trong một session bạn chạy phân tích, hỏi agent về chúng và theo dõi điều tra: dấu vết agent đã làm, bằng chứng nó đọc và báo cáo nó viết.

## Hỏi agent

Gõ SMILES hoặc một câu hỏi vào khung chat. Một SMILES đứng một mình được phân tích trực tiếp, không cần model. Một câu hỏi cần agent, và agent gửi câu hỏi tới một [model AI](/docs/ai-model).

Khi session có nhiều chủ thể, hãy chọn một trước khi hỏi. Hệ thống không tự chọn hộ, vì đổi target hoặc ligand là một hồ sơ khác.

## Mỗi con số được kiểm tra

Mỗi con số trong câu trả lời của agent được đối chiếu với quan sát mà nó đến từ, trước khi câu trả lời được lưu. Câu trả lời không kiểm tra được sẽ bị thay bằng một bản dự phòng được đánh dấu rõ.

> [!NOTE] Đã kiểm tra không có nghĩa là đúng
>
> Banner "Đã kiểm tra hỗ trợ của nguồn" nghĩa là các claim được đối chiếu với nguồn mà chúng dẫn. Điều đó không có nghĩa kết luận đúng về khoa học.

## Xem nguồn và kiểm chứng

Dưới mỗi câu trả lời, liên kết **Nguồn và kiểm chứng** mở bảng kết quả bên phải: các giai đoạn trước khi phát hành, từng claim, và những nguồn được trích dẫn. Xem thêm [Bốn ràng buộc của ToxAgent](/docs/principles).
