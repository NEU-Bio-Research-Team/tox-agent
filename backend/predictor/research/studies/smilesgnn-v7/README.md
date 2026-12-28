# SMILESGNN v7 · Chuẩn bị tiền huấn luyện chung

**Sẵn sàng chạy P1 và P2 trên RTX 3090.** Đã chuẩn bị dữ liệu, chạy thử hai epoch nhỏ, kiểm tra tiếp tục từ checkpoint và chuyển trọng số. Chưa có kết quả của lượt tiền huấn luyện đầy đủ. P3 về dữ liệu assay và P4 về CTS5 vẫn là hướng nghiên cứu trong [đề xuất v6](../smilesgnn-v6/PROPOSAL.md).

## Khởi chạy

Chạy từ gốc workspace. `run.sh` dùng Python trong môi trường v3. Không cần cài thêm gói. Chỉ lệnh có tên tác vụ huấn luyện mới khởi chạy mạng.

| Lệnh | Công việc |
|---|---|
| `bash smilesgnn-v7/run.sh check` | Kiểm tra hoặc tạo cache, kiểm tra ánh xạ và đường đi dữ liệu |
| `bash smilesgnn-v7/run.sh smoke` | Chạy thử 6 cấu hình tiền huấn luyện và 40 lượt tinh chỉnh nhỏ, bỏ qua lượt đã xong |
| `bash smilesgnn-v7/run.sh p1` | Sàng lọc 5 đối chứng với GIN v6 đóng băng trên validation gốc, seed 0–2 |
| `bash smilesgnn-v7/run.sh pretrain` | Chỉ tiền huấn luyện chung 20 epoch trên ZINC |
| `bash smilesgnn-v7/run.sh joint` | Tiền huấn luyện chung hoặc tiếp tục từ epoch đã lưu, sau đó tinh chỉnh 5 cấu hình trên validation và CV hERG, Tox21 |
| `bash smilesgnn-v7/run.sh comparisons` | Chạy thêm 5 chế độ tiền huấn luyện cùng đối chứng khởi tạo ngẫu nhiên, đánh giá trên P1d |

Thứ tự đề nghị là `p1`, `joint` rồi `comparisons`. Nếu chỉ muốn tạo checkpoint, dùng `pretrain`. Các lệnh chạy ở foreground. Gọi lại cùng lệnh để tiếp tục sau gián đoạn. Tiền huấn luyện lưu sau mỗi epoch. Tinh chỉnh lại từ đầu với từng fold và seed chưa hoàn thành. Đặt `RUN_ROOT` khác để tách một nghiên cứu mới. Không dùng kết quả smoke để khởi tạo lượt đầy đủ.

## Đã chuẩn bị những gì?

- [Dữ liệu](data/audit.json) có 249.455 dòng ZINC, 249.436 parent duy nhất. So với 22.543 cấu trúc tham chiếu, đã loại 51 parent trùng và 124 parent có Tanimoto Morgan nhị phân bán kính 2, 2.048 bit ≥ 0,80. Còn **249.261**. Tập lọc gồm toàn bộ cấu trúc các split hERG, Tox21, ClinTox và hERG ChEMBL_37 ngoài. Chỉ đọc cột SMILES để lọc. Một cấu trúc tham chiếu không chuẩn hóa được dùng canonical gốc. Không đưa nhãn test hoặc ngoài vào huấn luyện hay đánh giá.
- [Cache ZINC](data/zinc.json) chứa một canonical và ba cách viết lại mỗi phân tử. Có 29 phân tử mà lần viết lại đầu cho cùng chuỗi token với canonical. Mục tiêu nhất quán bỏ qua cặp có token giống hệt. Từ vựng dựa trên ZINC sau lọc và ký hiệu cố định. Có 2 lần xuất hiện token chưa biết trên toàn bộ các cách viết ZINC. Số token chưa biết của train và validation ghi trong `data/*_train.json` và `data/*_val.json`.
- [Mạng](network.py) kết hợp CNN SMILES, GIN 5 tầng, thuộc tính cục bộ và đầu gộp cặp nguyên tử từ v6. Mỗi lần đổi thứ tự SMILES đều tính lại vị trí tương ứng với nút và đánh dấu hai đầu đóng vòng bằng chỉ số đối tác. Không đưa fingerprint, descriptor toàn phân tử hoặc logit RF vào mạng dự đoán.
- [Tiền huấn luyện](pretrain.py) mặc định khởi tạo ngẫu nhiên, seed 0, 20 epoch, batch 256, AdamW, lr 0,001, cosine tới 0,0001. Mỗi bước dùng canonical và một biến thể, cùng che khoảng 15% nguyên tử ở cả hai nhánh. Mục tiêu tái tạo gồm nguyên tố, điện tích, H, tính thơm, thuộc vòng và bậc nút. Đầu CNN dự đoán bốn dải khoảng cách mà không thấy liên kết đóng vòng tường minh hay GIN. Các cặp xa trên chuỗi được cân bằng thêm theo cặp nguyên tố và khoảng cách token trong minibatch. Tổng loss bằng tái tạo + 0,5 × khoảng cách + 0,1 × nhất quán cosine. Đây là các giá trị khởi đầu do tôi chọn.
- [Tinh chỉnh](finetune.py) dùng 8 epoch cố định, batch 128, BCE che nhãn thiếu và lấy trung bình theo tác vụ. P1 với `hu` dùng trọng số cũ chỉ ở validation gốc. Vòng P2 chuyển trọng số ZINC mới và cho phép tinh chỉnh GIN. So các mode trên cùng cấu hình P1d. Seed 0–2 đo độ biến thiên tinh chỉnh, cùng dùng một seed tiền huấn luyện. CV dùng lại scaffold tổng quát v6 trên train, 5 fold hERG và 3 fold Tox21.
- [Kiểm tra](test_ready.py) và chạy thử trên GPU đã kiểm tra gradient, khả năng che đích, ánh xạ vòng, ngân sách tham số và nạp strict. Mỗi checkpoint tinh chỉnh phải tái tạo đúng xác suất trên các dòng đã đánh giá trước khi công nhận hoàn tất. Bật tính toán tất định khi đánh giá. Quá trình học trên GPU có thể dao động.

## Cấu hình được phép so

| Mã | Thành phần |
|---|---|
| `P1a` | GIN và thuộc tính nguyên tử, không chuỗi |
| `P1b` | Thêm MLP đọc riêng từng ký hiệu nguyên tử, học nhiều cách viết |
| `P1c` | GIN và CNN ngữ cảnh trên canonical |
| `P1d` | GIN và CNN ngữ cảnh, học nhiều cách viết. Đây là ứng viên chính |
| `P1s` | Chỉ CNN, không GIN hoặc khoảng cách đồ thị |

Đối chứng tiền huấn luyện gồm `graph`, `sequence`, `independent` với hai đầu tái tạo riêng, `joint` với một đầu chung, `no_distance` và `no_consistency`. `random` bỏ tiền huấn luyện. Các cấu hình có cùng số phân tử và bước học nhưng chi phí mỗi bước có thể khác.

Chỉ so sánh cùng chế độ khởi tạo, dữ liệu và số seed khi đánh giá đóng góp của từng nhánh. P1d trừ P1b đo lợi ích riêng của ngữ cảnh. P1d trừ P1c đo tác dụng của cách duyệt. Đối chiếu thêm RF theo [các fold v6](../smilesgnn-v6/tables/combined_cv.csv). Lọc nghiêm hơn v6 làm thay đổi tập ZINC, cần tính tới điều này khi so hai phiên bản.

## Đầu ra

`runs/smoke/` chứa checkpoint kỹ thuật của các đợt nhỏ, mỗi epoch tiền huấn luyện chỉ 768 phân tử. [Lịch sử thử joint](runs/smoke/joint_s0/history.json) không có ý nghĩa đánh giá AUROC.

`runs/full/joint_s0/last.pt` sẽ lưu trọng số, optimizer, lịch học, trạng thái RNG và thông tin phiên bản. `runs/full/downstream/` chứa mạng, chỉ số dòng và xác suất. `summary.py` tổng hợp `scores.csv` và `cv_mean.csv` từ các bộ ba seed đầy đủ. Cột `single` là trung bình AUROC riêng, `ensemble` là AUROC của xác suất trung bình. Không có lệnh chấm test đóng băng.
