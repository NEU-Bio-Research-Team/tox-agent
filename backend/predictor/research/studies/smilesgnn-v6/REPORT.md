# SMILESGNN v6 · Nhánh chuỗi giúp được bao nhiêu?

**Kết luận ngày 28/12/2026.** Có thể cải thiện rõ SMILESGNN cũ trên validation. Chưa có bằng chứng rằng **ngữ cảnh chuỗi** tạo lợi thế bền vững so với đồ thị mạnh, hoặc rằng SMILESGNN đã vượt các baseline tốt nhất. Tôi đề xuất giữ **Aug** làm ứng viên cho vòng tiền huấn luyện chung và **Late** làm đối chứng đơn giản. Dừng mở rộng kiến trúc trao đổi hai chiều `Bridge` ở dạng hiện tại.

- Trên validation hERG, `Pair` tăng **0,0577** so với `Z1_sg_d01` khi tính trung bình AUROC từng seed. Đối chứng chỉ dùng đồ thị `PairG` đã tăng **0,0529**. Phần chênh khi thêm chuỗi còn **0,0048**.
- Khi chia lại riêng train theo scaffold tổng quát, ensemble `Pair` thua `PairG` trên 4/5 fold hERG và thua RF trên cả 5. Trên Tox21, `Aug` thắng `PairG` ở cả 3 fold, nhưng hơn bản chỉ đọc ký hiệu nguyên tử `NoCtx` khoảng **0,0006** trung bình.
- Điều cải thiện rõ nhất của `Aug` là **ít phụ thuộc cách viết SMILES**. Trên hERG, mức thay đổi xác suất trung bình khi viết lại giảm từ 0,0957 xuống 0,0478.

[Đề xuất nghiên cứu và cơ sở lý thuyết](PROPOSAL.md) · [Cách chạy và kiểm tra](README.md) · [Số liệu từng cấu hình](tables/summary.csv) · [Kết quả từng fold](tables/combined.csv)

## 1. Phạm vi và cách đọc

Vòng này gồm **15 cấu hình mới, tính cả đối chứng, 390 lượt huấn luyện mạng** và RF huấn luyện lại trong từng fold. Chỉ dùng nhãn train và validation hERG, Tox21. Không chấm lại test đóng băng, hERG ngoài, ClinTox hay bộ xác nhận explainer. Chưa có dữ liệu độc lập mới. Các số bên dưới không thể so trực tiếp với 0,813, 0,883 hay 0,890 trên test cũ.

**Định nghĩa dùng trong báo cáo.** Một ứng viên SMILESGNN phải chạy cả bộ mã hóa ngữ cảnh SMILES lẫn mạng đồ thị khi dự đoán. Sáu cấu hình đáp ứng định nghĩa này là `Late`, `Atom`, `Pair`, `Aug`, `Bridge` và `OneWay`. `Shuffle` cố tình phá ghép nối. `NoCtx` và `Lex` đọc ký hiệu nguyên tử tách rời, nên là đối chứng. `F_b`, RF và `S_b1` thuộc nhóm fingerprint.

Các ứng viên mới không nhận fingerprint, descriptor, xác suất hay logit RF khi học nhãn và suy luận. Tất cả các bản dùng đồ thị mới đều có **GIN đóng băng đã học từ đặc trưng hóa học**. Theo [mã tiền huấn luyện](../v3-cases-run/smilesgnn-v3-cases/sgnn4/pretrain_multi.py) và [nhật ký checkpoint](../v3-cases-run/smilesgnn-v3-cases/ckpt/hu_multi.pt.report.json), GIN học dự đoán số đếm ECFP4, atom-pair và 214 descriptor từ 249.358 phân tử ZINC đã lọc. Đây là nguồn tri thức quan trọng. Không thể quy hết mức tăng so với Z1 cho kiến trúc ghép.

## 2. Kết quả trên validation gốc

AUROC hERG và macro AUROC đủ 12 tác vụ Tox21. **Đơn** là trung bình ba AUROC của ba mô hình huấn luyện riêng, seed 0–2. **Gộp** là AUROC sau khi lấy trung bình ba xác suất. RF là một rừng cố định. Mỗi mạng chọn epoch theo chính validation này. Các so sánh chỉ dùng để sàng lọc.

| Cấu hình | Đầu vào hoặc cơ chế | hERG đơn | hERG gộp | Tox21 đơn | Tox21 gộp |
|---|---|---:|---:|---:|---:|
| `base` cũ | Chuỗi + đồ thị | 0,7330 | 0,7363 | 0,7175 | 0,7365 |
| `Z1_sg_d01` cũ | Chuỗi + đồ thị, dropout 0,1 | 0,7943 | 0,8055 | 0,7527 | 0,7686 |
| `G2_q` cũ | GIN tiền huấn luyện rồi tinh chỉnh | 0,8426 | 0,8528 | 0,7875 | 0,7965 |
| `S` | Chỉ CNN chuỗi | 0,8347 | 0,8541 | 0,7691 | 0,7825 |
| `G` | Chỉ đồ thị | 0,8462 | 0,8585 | 0,7851 | 0,7978 |
| `PairG` | Đồ thị + tương tác theo khoảng cách | 0,8471 | 0,8613 | 0,7822 | 0,7974 |
| `Late` | Ghép sau khi gộp từng nhánh | 0,8502 | 0,8680 | 0,7856 | 0,7965 |
| `Atom` | Ghép đúng từng nguyên tử | 0,8471 | 0,8624 | 0,7848 | 0,8000 |
| **`Pair`** | `Atom` + tương tác theo khoảng cách | **0,8519** | 0,8687 | 0,7866 | 0,8035 |
| **`Aug`** | `Pair` học nhiều cách viết | 0,8511 | **0,8690** | **0,7951** | **0,8079** |
| `Shuffle` | Ghép xáo trộn trong phân tử | 0,8164 | 0,8370 | 0,7811 | 0,7955 |
| `F_b` cũ | Fingerprint + descriptor, MLP | 0,8478 | 0,8544 | 0,7889 | 0,7945 |
| RF bank v4 | Fingerprint + descriptor, RF | 0,8402 | 0,8402 | 0,8092 | 0,8092 |
| `S_b1` v4 | RF + phần dư MLP | 0,8633 | 0,8659 | 0,8175 | 0,8187 |

**Đọc đúng mức tăng.** Theo [kế hoạch ban đầu](PLAN.md), `Pair` là phép thử chính. So với nhánh đơn tốt nhất, bản đơn tăng 0,0048 hERG và 0,0015 Tox21, đều dưới ngưỡng 0,010. Trên hERG, `Pair` đơn thấp hơn `S_b1` 0,0114, nhưng gộp ba seed lại nhỉnh hơn 0,0029. Riêng `Pair` tăng 0,0168 nhờ gộp, còn `S_b1` tăng 0,0026. Chênh lệch giữa hai ensemble nhỏ và chưa chắc chắn.

**Mốc mạnh hơn.** Tổ hợp xếp hạng các cây ở v5 đạt 0,8528 / 0,8238. Stack v5 gộp **năm** seed 30–34 đạt 0,8578 / 0,8280. Đặc biệt trên Tox21, `Aug` vẫn cách stack v5 khoảng 0,0201. Đây là so sánh tham khảo do khác số seed. [Bảng gốc v5](../v3-cases-run/smilesgnn-v3-cases/analysis/out_da18_v5_final.txt)

![Chênh lệch AUROC validation của Pair với từng đối chứng](tables/paired.svg)

**Bất định do thành phần tập đánh giá.** Dùng 2.000 lần bootstrap ghép cặp, giữ toàn bộ nhãn một phân tử cùng nhau. Trên hERG, khoảng 95% theo dòng cho `Pair − RF` là [+0,0129 đến +0,0446]. Khi lấy mẫu lại theo 586 nhóm scaffold tổng quát, khoảng mở rộng thành [−0,0115 đến +0,0728]. Với `Pair − S_b1`, khoảng theo scaffold là [−0,0241 đến +0,0294]. Các khoảng này giữ nguyên mô hình đã chọn, chưa tính sự lạc quan do chọn epoch, thử nhiều cấu hình hay thay tập train. [Bảng ghép cặp](tables/paired.csv)

## 3. Kiểm tra bằng cách chia lại train

Theo [kế hoạch CV](CV_PLAN.md) và [kế hoạch Bridge](BRIDGE_PLAN.md), chia train gốc theo scaffold Murcko tổng quát của parent chuẩn hóa. Không có parent hoặc nhóm scaffold trùng giữa hai phía của mỗi fold. Dùng 5 fold trên hERG, 3 trên Tox21 vì hai nhóm lớn nhất ở train Tox21 có 1.845 và 1.779 dòng. Huấn luyện đúng 8 epoch mỗi seed, không chọn epoch theo phần giữ lại. Bảng là **trung bình đều giữa các fold** của AUROC gộp xác suất ba seed trong từng fold. RF được huấn luyện lại từ đầu cho từng fold. Không tái dùng logit `S_b1` vì các phân hoạch cũ không khớp.

| Cấu hình | Vai trò | hERG | Tox21 |
|---|---|---:|---:|
| RF bank | Mốc fingerprint cùng fold | **0,8395** | **0,7821** |
| `S` | Chỉ chuỗi | 0,8193 | 0,7429 |
| `G` | Chỉ đồ thị | 0,8305 | 0,7438 |
| `PairG` | Bỏ chuỗi khỏi Pair | 0,8366 | 0,7573 |
| `WideG` | Tăng độ rộng PairG để gần số tham số Pair | 0,8347 | 0,7534 |
| `NoCtx` | Giữ ký hiệu nguyên tử, bỏ ngữ cảnh CNN | 0,8322 | 0,7681 |
| `Late` | Hai nhánh ghép muộn | **0,8356** | 0,7540 |
| `Pair` | Hai nhánh, tương tác theo khoảng cách | 0,8305 | 0,7624 |
| `Aug` | Hai nhánh, học nhiều cách viết | 0,8352 | **0,7686** |
| `Bridge` | Đồ thị → chuỗi → đồ thị | 0,8295 | 0,7460 |
| `OneWay` | Chuỗi → đồ thị | 0,8275 | 0,7521 |
| `Lex` | Đối chứng Bridge chỉ đọc ký hiệu nguyên tử và đồ thị | 0,8300 | 0,7390 |
| `Graph` | Đối chứng Bridge chỉ đồ thị | 0,8277 | 0,7392 |
| `Chain` | Đối chứng Bridge chỉ chuỗi | 0,8061 | 0,7410 |

- **hERG.** `Pair` thua `Late` cả 5 fold. `Aug` thua RF trung bình 0,0043, thắng 2/5 fold. `Late` cách RF 0,0039 và cho điểm tốt nhất trong các bản hai nhánh. Chưa chứng minh được lợi ích của ghép từng nguyên tử.
- **Tox21.** `Aug` hơn `PairG` 0,0114 và `WideG` 0,0152, nhưng gần bằng `NoCtx`. So sánh `Pair` với `NoCtx` ở cùng chế độ canonical còn cho −0,0057. Khác biệt giữa Aug và NoCtx gồm cả tăng cường dữ liệu. Chưa tách được tác dụng của ngữ cảnh khỏi tác dụng của ký hiệu nguyên tử và cách huấn luyện.
- **Trao đổi hai chiều.** `Bridge` hơn `OneWay` 0,0020 ở hERG, thấp hơn 0,0061 ở Tox21. `Bridge` cũng thấp hơn `Lex` 0,0005 trên hERG. Không đạt tiêu chí đặt trước.
- **Giới hạn.** Đây là phép đo độ nhạy trên dữ liệu cũ. Các fold dùng chung nhiều dòng train. ZINC đã lọc theo split gốc, chưa kiểm toán chồng lặp riêng với từng fold con. CV và validation khác nhau cả phân bố, cỡ train và cách chọn epoch. Không lấy hiệu giữa hai cột thuộc hai phép đo làm tác động riêng của scaffold.

[Điểm đơn và gộp](tables/combined_cv.csv) · [Từng fold, số tham số và validation của Bridge](tables/combined.csv) · [Theo tác vụ](tables/combined_tasks.csv)

## 4. Dữ liệu giải thích những gì?

### hERG có một nhóm tác động lớn tới thứ hạng

Train có 9.411 dòng, 9.237 parent, 4.683 nhãn dương. Validation có 1.344 dòng, 708 dương. Loại 12 dòng trùng parent với train trong phép kiểm tra phụ chỉ đổi `Pair` từ 0,8687 thành 0,8688. Nhưng chỉ cần tạm bỏ **nhóm scaffold tổng quát lớn nhất** gồm 72 dòng, 64 dương, thì `Pair` còn 0,8614 và `S_b1` đạt 0,8670. Thứ hạng đảo. Đây là phân tích sau khi xem kết quả, không phải lý do loại nhóm này khỏi đánh giá. [Ảnh hưởng của nhóm lớn nhất](tables/influence.csv)

Trong 234 mẫu validation có Tanimoto ECFP4 lớn nhất so với train dưới 0,4, riêng nhóm đó chiếm 67 dòng, 62 dương. `Pair` đạt 0,8981 và RF 0,7358 ở lát cắt này. Trên 2.080 dòng xa train trong 5 fold nội bộ, trung bình fold lần lượt là **0,7540 và 0,7663**. Với Tanimoto từ 0,4 trở lên, hai số là 0,8466 và 0,8527. Chưa có bằng chứng rằng Pair khái quát tốt hơn tới họ hóa học mới. [Validation](tables/subsets.csv) · [CV theo độ gần](tables/cv_similarity.csv)

### Tox21 có dịch chuyển kích thước và độ khó khác nhau theo nhiệm vụ

Train có 6.258 dòng, 63.577 nhãn hợp lệ, 4.499 nhãn dương. Validation có 782 dòng, 7.139 nhãn hợp lệ, 695 nhãn dương. Trung vị số nguyên tử nặng ở parent tăng từ 14 lên 24. Trong validation, 385/782 dòng có Tanimoto dưới 0,4. Loại 12 dòng trùng parent làm `Aug` giảm từ 0,8079 còn 0,8051 và RF từ 0,8092 còn 0,8069.

Trong CV, `Aug` hơn RF ở SR-ARE 0,0254 nhưng thua ở NR-PPAR-gamma 0,0577 và NR-ER-LBD 0,0279. Trên validation gốc, SR-ARE lại nghiêng về RF. Các lát cắt theo nhiệm vụ giúp đặt giả thuyết về đầu dự đoán riêng, chưa đủ để chọn báo cáo những nhãn thuận lợi. [Điểm theo nhãn](tables/tasks.csv)

### Cách viết SMILES ảnh hưởng ra sao?

Giữ nguyên đồ thị, so từng cách viết lại với canonical cho cùng phân tử. Mỗi ô AUROC là điểm gộp ba seed, cột viết lại là trung bình AUROC của ba thứ tự mới.

| Biến thể | hERG canonical → viết lại | Trung bình độ lệch xác suất hERG | Tox21 canonical → viết lại |
|---|---:|---:|---:|
| Chỉ chuỗi `S` | 0,8541 → 0,7512 | 0,1781 | 0,7825 → 0,7460 |
| `Late` | 0,8680 → 0,8411 | 0,1199 | 0,7965 → 0,7917 |
| `Pair` | 0,8687 → 0,8490 | 0,0957 | 0,8035 → 0,7993 |
| `Aug` | 0,8690 → 0,8647 | 0,0478 | 0,8079 → 0,8084 |

Bộ tách cũ làm mất nội dung ở 0/1.344 chuỗi validation hERG và 23/782 chuỗi Tox21. Bộ mới không cắt chuỗi, nhưng có token ngoài từ vựng trên 4 và 5 dòng tương ứng. Do đó không thể giải thích toàn bộ tiến bộ bằng thay đổi tokenizer. [Kiểm toán đầu vào](tables/audit.csv)

Trên validation hERG, `Aug` có average precision 0,8872, tỷ lệ dương 0,5268, Brier 0,1575 và độ dốc hiệu chuẩn 0,770. `S_b1` có Brier tốt hơn ở 0,1524. Độ ổn định theo cách viết không bảo đảm xác suất đã hiệu chuẩn.

### ClinTox nên dùng sau khi khóa kiến trúc

CTS5 chỉ có 59 mẫu dương trong 1.380 phân tử. Theo [phân tích đã lưu](../v3-cases-run/smilesgnn-v3-cases/analysis/out_da10_clintox_heads.txt), RF trên MACCS đạt 0,807 gộp năm fold, trung bình từng fold 0,810. [Z1 cũ](../v3-cases-run/smilesgnn-v3-cases/analysis/RESULTS_TABLE.md) đạt 0,537. Tôi giữ CTS5 ngoài quy trình chọn kiến trúc v6. Không suy ra điểm ClinTox từ hERG hay Tox21.

## 5. Quyết định cho đề tài

Giữ `Aug` để nghiên cứu tính ổn định, `Late` để đo hiệu quả của ghép đơn giản và `NoCtx` để buộc mô hình mới chứng minh được vai trò của ngữ cảnh. Chưa thay RF hoặc stack hiện tại. [Đề xuất vòng kế tiếp](PROPOSAL.md) ưu tiên học trước quan hệ giữa cách duyệt chuỗi và liên kết, đồng thời kiểm soát nguồn dữ liệu và lượng thông tin mỗi nhánh được phép dùng.
