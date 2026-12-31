# SMILESGNN sau v9: kiểm định bổ sung trên train

Đây là phép kiểm tra hậu kiểm, không phải đăng ký trước hay kết quả test mới. Trước khi chạy mã này đã biết các so sánh của v9 và kết quả GPD của GPT-6.3 Astra trên p2/p3. Cả hai cách chia dùng cùng các hàng train, không dùng bootstrap để khẳng định tổng quát hóa ngoài mẫu phát triển.

## Các câu hỏi được chốt trước khi chạy lại

- **Tái lập:** giải trực tiếp kernel ridge GPD và GP bằng Cholesky, so với các hàng OOF đã lưu của A8, C8, KD8, RF_cv, L9 và M+C9. Không trộn phiên bản RF, không dùng nhãn validation/test/external. Tox21 tính từng task với mask riêng.
- **Hiệu ứng điều chuẩn:** so GPD với GP cùng đường chéo 3I trên tổng kernel, không chỉ với GP + 2I. Đổi descriptor parent sang bộ 217 descriptor tính trên đầu vào gốc. Đây là phép thử độ nhạy của cả pipeline tính descriptor, không khẳng định chỉ khác chuẩn hóa muối.
- **Hiệu ứng chuyển sang mạng:** giữ nguyên vector dự đoán KD8 của từng fold. Đặt delta = GPD3 − GP3, rồi chấm KD8 + delta, không khớp hệ số trên holdout. Đối chứng: KD8, (KD8 + GPD3)/2, (KD8 + RF_cv)/2 và RF_cv/2 + A8/4 + C8/4. Không gọi cộng điểm là chưng cất, cũng không coi đây là cận trên của mọi student.
- **Đầu đọc đa kênh:** thêm vào GPD một kernel RBF của mean, sum/sqrt(n), max trên [graph, sequence, graph × sequence] từ joint_s0 đóng băng. So với kênh cùng cỡ chỉ nhìn token tâm, và GPD + 4I. Cùng phép xếp hạng cột và băng thông như D. Một nghiệm hệ tuyến tính chung, không gọi là fine-tune.
- **Phần dư theo mạng:** dùng A8 làm trung bình thay cho prior hằng. Học KRR trên y − A8_innerOOF, cộng vào A8_outer. So với trung bình cố định A8 và GPD. Chỉ A8 có inner OOF đúng recipe trên đĩa, không thay nó bằng các dự đoán outer của C8/KD8.
- **Giới hạn:** không tìm lambda, trọng số trộn hay fold theo điểm. Các phép kiểm tra bổ sung tập trung hERG. Chỉ đặt Tox21 làm đối chứng cho khả năng tổng quát của GPD; không ép hai bài toán có cùng kiến trúc.

Đối chiếu AUROC, AP, số fold dương, CI percentile ghép cặp 4.000 lần theo toàn bộ scaffold. Tham chiếu ngưỡng kỹ thuật v9: tăng ít nhất 0,005, ít nhất 4/5 fold hERG hoặc 2/3 Tox21, tất cả seed cùng dấu nếu có, CI loại 0, AP không giảm quá 0,01. Các điểm KRR là score không bị chặn, không diễn giải là xác suất. So sánh thuần kiến trúc cần đối chứng cùng dữ liệu, seed, tài nguyên và đầu vào ở inference.

## Bổ sung sau lượt đầu, trước khi thử chuyển giao

Sau khi thấy KD8 cộng phần D riêng chỉ tăng khoảng 0,0013, kiểm tra cả độ chênh GPD − A8 trên hERG. Dùng A8 vì có cả inner-OOF và outer-OOF đúng công thức, khác KD8. Không dùng p2 làm teacher của p3 hoặc ngược lại. Không suy diễn từ A8 thành mức tăng cho KD8.

Trong mỗi outer train, fit lại GPD bên trong 4 fold con đã định nghĩa cho A8. Tạo cạnh giữa cặp khác nhãn trên cùng inner holdout nếu A8 và GPD xếp trái dấu. Gọi L là Laplacian của tập cạnh, chuẩn hóa trace bằng số hàng outer train; q = GPD_inner − A8_inner; X là 576 tọa độ của encoder joint_s0 đóng băng, chuẩn hóa bằng outer train, clip ±5 rồi chia căn bậc hai số chiều. Giải (XᵀLX + I)b = XᵀLq. Đầu ra là A8_outer + 0,5 X_hold b. Không phải học xác suất. Hệ số và tập cạnh không được chỉnh theo điểm.

Đối chứng: thay context bằng token tâm, hồi quy q từng điểm, hoán vị teacher trong từng fold và dựng lại cạnh, hoặc dùng GPD trực tiếp. Đo số cặp sửa đúng, làm hỏng và kiểm tra đẳng thức AUROC. Bên cạnh đó đo mức tăng biên khi thêm D vào chính tổ hợp 50:50 với KD8, giữ mẫu số và điều chuẩn. Đây là chẩn đoán sinh sau khi đã thấy kết quả, không phải thử nghiệm độc lập.

## Kiểm định cơ chế sau khi nhận mô tả chi tiết của Gemini Neon

Phân biệt (1) so với mạng gốc và so với phép trộn cố định cùng hai thành viên, (2) dùng thứ hạng của cả holdout (batch, không cần nhãn nhưng phụ thuộc lô) và chấm từng phân tử (raw), (3) hậu trộn theo tương quan nhãn và giải hệ ICM thật. Kiểm tra hERG bằng đếm lân cận băm đúng công thức thành viên, đồng thời dùng GP2 không băm cùng KD8. Kiểm tra Tox21 bằng đúng ba kernel của thành viên, đối chiếu ST với hậu trộn và với ICM trên các ô có nhãn; lặp ST và ICM với GPD. Thang điểm, trọng số và cổng cố định, không chọn lại theo từng task hoặc từng fold. Mọi so sánh ở đây là thăm dò.
