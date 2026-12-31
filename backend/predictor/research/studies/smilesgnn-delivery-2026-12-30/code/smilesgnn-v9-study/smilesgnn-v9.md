# SMILESGNN v9: bảng xếp hạng, chẩn đoán và đề xuất kiến trúc

**Quyết định đề xuất: giữ checkpoint tiền huấn luyện v7, thay cách đọc đồ thị trước khi thay CNN.** Trên chính encoder này, bộ phân loại tuyến tính dùng thông tin từ năm tầng GIN thắng bộ chỉ đọc tầng cuối ngay cả khi hai bên cùng có 1.092 đặc trưng. Trong khi đó, ở các mạng đã fine-tune, việc thêm ngữ cảnh SMILES vào đối chứng đã có GNN và ký hiệu nguyên tử chưa cho lợi thế ổn định. Ứng viên hai nhánh nên kiểm tra là `M+C`: đếm các mẫu cấu trúc học được qua nhiều tầng và chỉ bổ sung phần thay đổi do ngữ cảnh chuỗi.

Phạm vi: workspace SMILESGNN, ngày 30/12/2026, sau phiên Claude Code `fb9c35b3` kết thúc lúc 08:52 KST. Phân biệt ba mức bằng chứng: kết quả lịch sử đã ghi; phân tích mới chỉ trên train; kiến trúc v9 đã kiểm thử kỹ thuật nhưng **chưa có điểm sau fine-tune đầy đủ**. Không cộng mức tăng của bộ dò vào AUROC trên test.

## Đích cần vượt

### Bảng cuối phiên Claude Code

Chỉ số là AUROC cho hERG và trung bình AUROC của 12 tác vụ Tox21, bỏ qua nhãn thiếu. Cột hERG có 2.690 phân tử test; Tox21 có 783. Hai cột là hai bài toán riêng, không phải hai đầu của cùng một checkpoint SMILESGNN. Điểm các mạng SMILESGNN v8 được tính sau khi lấy trung bình xác suất của ba lần fine-tune, seed 0–2.

| Hạng | hERG | AUROC | Hạng | Tox21 | Macro AUROC |
|---:|---|---:|---:|---|---:|
| 1 | RF + `dist_C_hard` | **0,890** | 1 | RF + `ft_joint_TRcnn` | **0,788** |
| 2 | RF + `dist_C_ens` | 0,888 | 2 | RF + `ft_joint_half_TRcnn` | 0,784 |
| 2 | RF + `ft_joint_half_P1d` | 0,888 | 2 | RF + `ft_joint_comp_TRcnn` | 0,784 |
| 4 | RF | 0,884 | 4 | RF | 0,780 |
| 5 | `dist_C_hard` | **0,873** | 5 | `ft_joint_TRcnn` | **0,774** |
| 6 | `dist_C_ens` | 0,870 | 6 | `ft_joint_half_TRcnn` | 0,769 |
| 7 | `ft_joint_half_P1d` | 0,868 | 6 | `ft_joint_comp_TRcnn` | 0,769 |
| 8 | MolFormer-full | 0,857 | 8 | ChemBERTa-v1 | 0,759 |
| 9 | ChemBERTa-v1 | 0,837 | 9 | MolFormer-full | 0,736 |

`dist_C_hard` không dùng nhãn mềm dù tên chứa chữ dist. Đó là P1d, khởi tạo `joint` v7, BCE thông thường, 16 epoch. `ft_joint_TRcnn` dùng cùng nguồn tiền huấn luyện, đầu đọc theo tác vụ, BCE cân bằng có mask, 8 epoch. `dist_C_ens` là mạng học từ teacher tổng hợp; không gọi RF lúc dự đoán. Tổ hợp ghi rõ `RF +` mới chạy cả hai họ mô hình khi suy luận.

| So với RF cùng bảng | hERG: hiệu và CI 95% | Tox21: hiệu và CI 95% |
|---|---:|---:|
| Mạng đối chứng `joint` | −0,011 [−0,021; −0,001] | −0,006 [−0,028; +0,016] |
| RF + mạng đối chứng `joint` | +0,006 [+0,001; +0,012] | +0,008 [−0,008; +0,023] |

Với hệ lai, khoảng tin cậy của chênh lệch so với RF nằm hoàn toàn trên 0 ở hERG nhưng chứa 0 ở Tox21. Khoảng được bootstrap ghép cặp theo phân tử test, không theo scaffold, không bao gồm biến thiên do huấn luyện lại hay việc đã xem test nhiều lần. Việc chấm một lần ở cuối v8 không làm cho tập test đã dùng ở các phiên trước trở nên độc lập. Tệp `tables/session.csv` giữ đủ 18 dòng, kể cả CI.

### Bảng lịch sử rộng hơn

Mỗi endpoint có 139 dòng cùng cohort frozen test trong bảng master ngày 29/12. Thêm sáu dòng v8 mới, không đếm lặp RF, ChemBERTa-v1 và MolFormer-full, được 145 dòng mỗi endpoint. Đây là hạng mô tả của các cấu hình, không phải 145 thuật toán độc lập hay ngân sách hoàn toàn bằng nhau. Một số baseline cũ dùng cả train và validation, có dòng là trung bình hạng hoặc ensemble nhiều thành viên.

| Endpoint | Hạng lịch sử | Cấu hình | AUROC | Thiếu so với điểm cao nhất |
|---|---:|---|---:|---:|
| hERG | 1 | v5 `S_b1` trên nền cải tiến, 5 seed | **0,895124** | 0 |
| hERG | 2 | Nền v5, không có mạng phần dư | 0,893603 | 0,001521 |
| hERG | 7 | v4 `S_b1` | 0,892714 | 0,002410 |
| hERG | 12–15 | RF + đối chứng `joint` | 0,890 | xấp xỉ 0,0051 |
| hERG | 65–69 | SMILESGNN `joint` không RF khi suy luận | 0,873 | xấp xỉ 0,0221 |
| Tox21 | 1 | Nền v5 + hồi quy liên tác vụ level 2 | **0,795414** | 0 |
| Tox21 | 2 | v5x `S_b1` | 0,794538 | 0,000876 |
| Tox21 | 3 | v5 `S_b1` | 0,789368 | 0,006046 |
| Tox21 | 4 | RF + đối chứng `joint` | 0,788 | xấp xỉ 0,0074 |
| Tox21 | 33–35 | SMILESGNN `joint` không RF khi suy luận | 0,774 | xấp xỉ 0,0214 |

Các khoảng hạng chỉ phản ánh việc điểm mới được in đến ba chữ số thập phân, không phải khoảng tin cậy. `tables/archive.csv` tính hạng tốt nhất và xấu nhất bằng cách cho điểm mới thay đổi trong biên làm tròn ±0,0005, giữ nguyên độ chính xác của master. Không cần mở lại nhãn test để suy ra các khoảng này.

Nếu xếp theo average precision (AP) thay vì AUROC, hai dòng cao nhất trong nhóm lịch sử có AP là v5 F1 RF + ET + HGB + SVM trên hERG (0,8977) và v4f `S_bn1` trên Tox21 (0,4074). Bảng cuối v8 không công bố AP test cho các ứng viên mới nên chưa có cơ sở xếp hạng AP đầy đủ. Báo cáo này lấy AUROC làm tiêu chí chính theo protocol của dự án.

**Điểm cao nhất khác mô hình đã được xác nhận.** Ở hERG, v5 kết hợp RF và HistGradientBoosting trên hai bộ đặc trưng, sau đó học phần dư bằng MLP. Chênh lệch của stack so với v4 là +0,0024 [−0,0021; +0,0067] và validation không tốt hơn. Trên Tox21, nền v5 dùng RF lá tối thiểu 3 và ExtraTrees trên bộ đặc trưng mở rộng; mức 0,795414 đến từ một tầng logistic dùng các logit dự đoán. Mức tăng validation của hướng liên tác vụ chỉ khoảng 0,0007. Cả hai mốc là kỷ lục quan sát, không phải bằng chứng v5 thắng ổn định hay là SMILESGNN.

**Cần sửa cách so với v3.** Điểm 0,8131 và 0,7438 trong tóm tắt cũ là trung bình AUROC từng seed của `Z1_sg_d01`. Khi lấy trung bình xác suất ba seed như v8, v3 đạt 0,8244 và 0,7526. Mức tiến bộ cùng phép gộp của đối chứng v8 vì vậy gần +0,0486 và +0,0214, không phải +0,060 và +0,030. Đây vẫn là tiến bộ của cả quy trình, chưa tách riêng CNN, GNN và tiền huấn luyện.

### Không so trực tiếp với bảng công khai khác

Workspace dùng hERG_Karim 13.445 bản ghi. [Danh mục độc tính TDC](https://tdcommons.ai/single_pred_tasks/tox/) phân biệt bộ này với hERG 648 bản ghi trên [leaderboard ADMET của TDC](https://tdcommons.ai/benchmark/admet_group/20herg/). Tương tự, Tox21 dùng split DeepChem của dự án, không phải 647 mẫu test của cuộc thi gốc; [Ebner và cộng sự, JCIM 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13625945/) phân tích khác biệt về thành phần dữ liệu, xử lý nhãn và phép chia. Kết quả từ paper không được chèn vào bảng nội bộ nếu không khớp hàng, nhãn và quy trình.

## Phát hiện thực nghiệm chính: tín hiệu ở các tầng trung gian

### Kiểm tra trên đúng checkpoint v7

Giữ nguyên encoder `joint_s0` đã học trên 249.261 phân tử ZINC sau lọc. Trích trạng thái nút H1 đến H5 ở chế độ eval trước khi fine-tune, không cập nhật BatchNorm. Với mỗi trạng thái, tính mean, sum chia căn bậc hai số nút và max. G là đầu ra graph 64 chiều của v7 sau khi kết hợp các thuộc tính cục bộ. Đầu đo là hồi quy logistic L2 cố định C=1, cân bằng lớp, chuẩn hóa chỉ trên train từng fold, không chọn tham số theo điểm.

| Phép đo, chỉ dùng train | hERG p2 | hERG p3 | Tox21 p2 | Tox21 p3 |
|---|---:|---:|---:|---:|
| H5, 900 chiều | 0,7385 | 0,7385 | 0,6508 | 0,6620 |
| H1…H5, 4.500 chiều | 0,7792 | 0,7736 | 0,6924 | 0,7127 |
| H5 + G, 1.092 chiều | 0,7545 | 0,7551 | 0,6627 | 0,6739 |
| H1…H5 + G, 4.692 chiều | 0,7826 | 0,7775 | 0,6930 | 0,7130 |
| H1…H5 + G, **cũng 1.092 chiều** | **0,7735** | **0,7708** | **0,6910** | **0,7094** |
| Hiệu khi cùng 1.092 chiều | **+0,0190** | **+0,0157** | **+0,0283** | **+0,0355** |
| Hiệu average precision, cùng số chiều | +0,0184 | +0,0150 | +0,0213 | +0,0249 |

Đối chứng cùng chiều dùng đủ 300 kênh H5 so với 60 kênh mỗi tầng ở năm tầng, giữ nguyên 192 chiều của G. Mỗi tầng được chia ngẫu nhiên cố định thành năm nhóm 60 kênh không giao nhau. Tính điểm của từng nhóm rồi lấy trung bình **chỉ số**, không gộp dự đoán thành ensemble. Hiệu dương ở 78/80 cặp nhóm kênh × fold và 16/16 fold sau khi lấy trung bình các nhóm. Các fold và nhóm kênh có liên hệ với nhau, không phải 80 lần xác nhận độc lập.

Kết luận hẹp: tín hiệu dự đoán dễ đọc bằng mô hình tuyến tính hơn khi giữ nhiều bán kính. Bộ dò vẫn thấp hơn mạng fine-tune; fine-tune có thể tự thu hồi phần tín hiệu này từ H5. Cần đối chứng `M` và `L` có cùng số tham số mới biết lợi ích còn tồn tại trong mạng học đầu cuối hay không. Dữ liệu chi tiết ở `frozen_folds.csv` và `matched_folds.csv`.

### Vì sao không ưu tiên tăng độ sâu hoặc đổi CNN thành Transformer?

V7 đã có GIN năm tầng rộng 300, CNN kernel 5 với dilation 1, 2, 4, con trỏ nối vòng, ánh xạ token về nguyên tử và phép ghép `[g, s, g*s]`. Cửa sổ tích chập thuần là 29 token, con trỏ vòng có thể truyền thông tin xa hơn. Đầu đọc cặp dùng tích song tuyến tính hạng 24, lấy trung bình cho bốn dải 1–2, 3–5, 6–9 và từ 10 liên kết. Vấn đề ở đây không phải thiếu hoàn toàn tương tác xa.

Trong `network.Graph.forward`, GIN chỉ nhận nguyên tố, chirality và thông tin liên kết. Điện tích, H, tính thơm, vòng, bậc, lai hóa và hai cờ CIP đi qua MLP cục bộ rồi cộng vào kết quả cuối với tổng láng giềng một bước. Chúng không đi qua đầy đủ năm bước truyền thông điệp. Trong `HuGNNBackbone`, danh sách trạng thái có tồn tại nhưng cấu hình mặc định chỉ trả H5. Kết quả bộ dò gợi ý tận dụng trạng thái có sẵn trước khi chi thêm chi phí cho backbone lớn.

Trên Tox21 còn có một chi tiết quan trọng: `ContextTaskReadout` dựng đặc trưng chính và cặp nguyên tử từ graph + MLP ký hiệu. Đầu ra CNN có ngữ cảnh chỉ đi vào nhánh hiệu chỉnh theo tác vụ. Embedding dùng chung vẫn có thể nhận gradient từ CNN, nhưng các đặc trưng ngữ cảnh không trực tiếp tham gia pooling cặp trong lượt forward. V9 đưa phần dư ngữ cảnh vào trước bước đó.

### Một điểm mất thông tin có thể chứng minh từ mã

Trong `vendor/pretrained_gnn.py`, `HuGINConv.message` cộng trạng thái láng giềng với embedding cạnh, sau đó cộng tất cả các thông điệp kể cả self-loop. Hệ số epsilon nhân toàn bộ tổng. Bỏ qua sai số số học, đầu vào MLP có dạng:

~~~text
u_i = (1 + eps) * [h_i + sum_j h_j + e_self + sum_j e_ji]
~~~

Hai lân cận có cùng đa tập trạng thái bao gồm tâm và cùng đa tập cạnh có thể cho cùng u_i dù tâm khác nhau. Ngay cả khi giữ nguyên tâm, đổi cạnh nào đi với láng giềng nào vẫn không thay đổi hai tổng riêng. Đây là tính chất của chính phép cộng trong mã, không phải kết luận mọi GIN đều thất bại. Kết quả lý thuyết của [Xu và cộng sự về GIN](https://arxiv.org/html/1810.00826) đòi hỏi các ánh xạ phân biệt được đa tập và vai trò nút trung tâm; không tự động áp dụng cho mọi lớp mang tên GIN.

| Đo trên nguyên tử train, trước tầng đầu | hERG | Tox21 |
|---|---:|---:|
| Số lần xuất hiện nguyên tử | 290.153 | 103.552 |
| Nằm trong một nhóm chữ ký có từ hai loại tâm trở lên | 40,69% | 35,81% |
| Tỷ lệ không thuộc loại tâm phổ biến nhất trong từng nhóm | 11,02% | 9,29% |
| Khi đã biết tâm, thuộc nhóm có nhiều cách ghép cạnh với láng giềng | 9,28% | 7,11% |
| Dòng có token canonical chưa biết | 49/9.411 | 121/6.258 |

Các nhóm dùng đúng kiểu nguyên tử, chirality, loại và hướng liên kết trong cache v7. Tỷ lệ 40,69% **không** có nghĩa 40,69% nguyên tử bị dự đoán sai. Những tầng sau, thuộc tính cục bộ và chuỗi đều có thể bù. Các tỷ lệ cũng không cộng được vì nhóm có thể giao nhau.

Một đối chứng khác đếm các nhãn lân cận rời rạc kiểu [Weisfeiler–Lehman](https://jmlr.csail.mit.edu/papers/volume12/shervashidze11a/shervashidze11a.pdf), huấn luyện logistic trên histogram căn bậc hai chuẩn hóa. Trên hERG p3, gom cả bán kính 0–5 đạt 0,8104 thay vì 0,7761 khi chỉ giữ bán kính 5; tách vai trò tâm nâng lên 0,8138, ghép cạnh chỉ còn 0,8137. Trên Tox21 p3, chữ ký giàu thuộc tính ở mọi bán kính đạt 0,6949, thấp hơn 0,7089 của dạng đơn giản. Bởi vậy **đọc đa tầng là thử nghiệm chính, nhánh cạnh chỉ là ablation**. Chữ ký cứng có thể quá thưa: trên Tox21 p3, chỉ khoảng 10,7% khối lượng histogram giàu thuộc tính ở bán kính 5 nằm trên các tọa độ từng xuất hiện trong train. Đây là phép dò ký hiệu, không phải bản sao của GNN.

## Đọc lại các thí nghiệm v8

### Cách tính để không lẫn mô hình và phép đo

Mọi con số mới trong phần này dùng 9.411 dòng train hERG và 6.258 dòng train Tox21. Tox21 có 63.577 nhãn quan sát, 4.499 dương và 11.519 ô thiếu; ô thiếu không được xem là âm. Mỗi fold tính AUROC từng tác vụ trên hàng có nhãn, lấy trung bình tác vụ rồi trung bình đều qua fold. Điểm mạng dùng trung bình xác suất ba seed trước khi tính chỉ số, trừ khi ghi rõ từng seed.

`A8` là `dist_A_hard`: GNN và ký hiệu nguyên tử, không đọc ngữ cảnh chuỗi. `C8` là `dist_C_hard`: P1d trên hERG, TRcnn trên Tox21. `KD8` là `dist_C_ens`. `ft_C` là một lượt huấn luyện đối chứng riêng của E3 dùng cùng công thức khởi tạo `joint`. Các ký hiệu này không phải tên arm của v9.

Ở E2, teacher gồm RF CV và mạng atom, sinh nhãn mềm trên bốn inner fold scaffold trong mỗi outer train. Hai nguồn được hiệu chuẩn Platt ngoài fold rồi lấy trung bình. Student chia trọng số 50:50 giữa hard loss và soft loss; Tox21 chỉ tính trên nhãn đã quan sát và trừ log trọng số dương trước soft loss. Việc hiệu chuẩn chéo không loại mọi phụ thuộc bậc hai giữa các teacher, nhưng outer holdout không được đưa vào teacher.

| Cấu hình trên cùng phân hoạch | hERG p2 | hERG p3 | Tox21 p2 | Tox21 p3 |
|---|---:|---:|---:|---:|
| RF dùng trong CV v8 | 0,8375 | 0,8365 | 0,7455 | 0,7633 |
| RF theo công thức cuối phiên, huấn luyện lại trong fold | 0,8335 | 0,8359 | 0,7514 | 0,7689 |
| A8 | 0,8375 | 0,8383 | 0,7699 | 0,7722 |
| C8 | 0,8384 | 0,8394 | 0,7704 | 0,7694 |
| KD8 | 0,8454 | 0,8472 | 0,7742 | 0,7728 |
| `ft_C` | 0,8373 | 0,8354 | 0,7676 | 0,7675 |
| `joint_half` + ngữ cảnh | 0,8401 | 0,8398 | 0,7770 | 0,7809 |
| `joint_comp` + ngữ cảnh | 0,8319 | 0,8313 | 0,7774 | 0,7862 |
| RF cuối phiên + C8, 50:50 | 0,8506 | 0,8522 | 0,7845 | 0,7896 |
| RF cuối phiên + KD8, 50:50 | 0,8516 | 0,8535 | 0,7871 | 0,7888 |

Các tổ hợp đáng chú ý chưa nằm trong bảng trên: RF CV + KD8 đạt 0,8533 hERG p3 và RF CV + `joint_comp_TRcnn` đạt 0,7971 Tox21 p3 trong báo cáo v8. Trong phép tính mới, RF theo công thức cuối phiên + `joint_comp_TRcnn` đạt 0,7977 ở p3 nhưng chỉ 0,7883 ở p2, thấp hơn tổ hợp half ở p2 (0,7911). Trên hERG, 50% RF CV + 25% A8 + 25% C8 đạt 0,8540/0,8539 nhưng cần sáu mạng, không phải ba. Đó là các cấu hình thăm dò, không phải điểm test.

**Hai RF khác nhau.** CV v8 dùng parent chuẩn hóa, ECFP4 log-count, atom-pair, MACCS, descriptor biến đổi phân vị và `balanced_subsample`. `final_test.py` dùng đặc trưng của SMILES đầu vào, ECFP4 count, MACCS, descriptor cắt biên và điền median, không có atom-pair; hERG không dùng class weight, Tox21 vẫn dùng `balanced_subsample`. Bản thứ hai đã được dựng lại trên từng outer train của p2 và p3, kiểm tra canonical và thứ tự hàng. Sự thay đổi này có ảnh hưởng nhưng không đủ giải thích việc đảo thứ hạng giữa CV và test.

### Ngữ cảnh, distillation và masking giải quyết những vấn đề khác nhau

| Hiệu AUROC trên p3 | hERG, CI 95% | Tox21, CI 95% |
|---|---:|---:|
| C8 − A8 | +0,0012 [−0,0055; +0,0077] | −0,0028 [−0,0091; +0,0073] |
| KD8 − C8 | +0,0078 [+0,0028; +0,0126] | +0,0034 [−0,0050; +0,0121] |
| KD8 − đối chứng atom cũng được distill | +0,0026 [−0,0018; +0,0071] | −0,0046 [−0,0094; +0,0018] |
| RF cuối phiên + C8 − chính RF đó | +0,0163 [+0,0098; +0,0229] | +0,0207 [−0,0071; +0,0401] |
| RF cuối phiên + KD8 − RF cuối phiên + C8 | +0,0013 [−0,0019; +0,0044] | −0,0008 [−0,0066; +0,0078] |

Khoảng trên dùng 4.000 lượt bootstrap ghép cặp theo nhóm scaffold trong từng fold, giữ các nhãn của cùng phân tử đi cùng nhau; tính trên dự đoán cố định và bỏ lượt không đủ hai lớp. Không dùng chúng như kiểm định đã điều chỉnh cho toàn bộ 82 hiệu số thăm dò. Các phân hoạch p2 và p3 dùng lại cùng phân tử.

- **Lịch học E1:** đổi T_max từ 32 sang 16 trên hERG hoặc 8 trên Tox21 chỉ đổi điểm p2 khoảng −0,0003 và +0,0001 ở hai phép so chính. Giữ lịch học để không tạo thêm biến nhiễu.
- **Distillation E2:** trên hERG p3, KD8 không chỉ hơn C8 mà còn hơn RF CV +0,0107 [+0,0016; +0,0196]. So với RF theo công thức cuối phiên được refit cùng fold, hiệu là +0,0113 [+0,0021; +0,0206]. Do đó phát biểu “không thắng RF” chỉ đúng với mạng không RF trên bảng test cuối, không đúng nếu áp cho mọi phép đo CV.
- **Đóng góp của CNN:** hiệu kép `(C_KD - C) - (A_KD - A)` chỉ +0,0015 trên hERG p3, CI [−0,0036; +0,0065]. Chuyển tri thức có lợi nhưng chưa chứng minh ngữ cảnh SMILES là nguyên nhân. Trên Tox21, C8 còn thua nhẹ A8 ở p3.
- **Masking E3:** Tox21 `joint_half` hơn `joint` +0,0134 trên p3 nhưng CI [−0,0018; +0,0279]. `joint_comp` đạt +0,0187 [+0,0087; +0,0304], song khi đổi seed tiền huấn luyện sang 1 trên p2, hiệu chỉ +0,0001. Đối chứng không có CNN ngữ cảnh cũng tăng +0,0153 với half và +0,0140 với comp trên p3. Hiệu không đặc thù cho CNN.
- **Khả năng chép đáp án:** loss tái tạo của `joint_half` ở vùng che cả hai là 0,0601, trong khi vùng chỉ che graph hoặc chỉ che chuỗi lần lượt là 0,00073 và 0,00137. Hiện tượng phù hợp với việc lấy thông tin trực tiếp từ nhánh còn nhìn thấy nguyên tử. Không thể gọi đây là bằng chứng học tương tác đa phương thức.

Hai lượt cùng công thức `joint` cũng không hoàn toàn trùng. Trên hERG p3, `ft_C` thấp hơn C8 0,0040; trên Tox21 thấp hơn 0,0019. Chưa quy được sai lệch cho một toán tử GPU cụ thể. Cần lưu hash trọng số ban đầu, seed, thứ tự batch, môi trường, và dùng lại cùng một tập dự đoán đối chứng khi phân tích nhiều thí nghiệm.

### Vì sao trộn với RF tốt hơn ép mạng bắt chước RF?

AUROC là trung bình tín dụng của các cặp dương và âm: xếp đúng nhận 1, hòa nhận 0,5. Trên hERG p3, giữa RF công thức cuối và C8, khoảng 6,64% khối lượng cặp chỉ RF đúng, 6,99% chỉ C8 đúng, 9,42% cả hai sai. Khi trộn 50:50, hệ thống sửa 4,96 điểm phần trăm khối lượng cặp sai của RF, đồng thời làm hỏng 3,33 điểm, ròng +1,63 điểm. Trên Tox21 p3, hai chiều bất đồng lần lượt là 10,70% và 10,75%.

KD8 cải thiện riêng mạng, nhưng trên hERG p3 phần cùng xếp sai với RF tăng từ 9,42% lên 10,03%. Vì vậy mức tăng thêm của ensemble sau KD nhỏ hơn nhiều mức tăng của mạng độc lập. Nếu cần một lần forward, KD vẫn đáng thử; nếu mục tiêu là ensemble tốt nhất, cần đo độ bổ trợ thay vì chỉ chọn thành viên có AUROC đơn cao nhất.

Ở ngân sách cố định ba lần forward, hERG p3 đạt 0,8383 với ba A8, 0,8405 với hai A8 và một C8, 0,8409 với một A8 và hai C8, 0,8394 với ba C8. Các cấu hình trộn lấy trung bình điểm trên mọi cách phân seed, không chọn seed tốt nhất. Trên Tox21 p3, dãy tương ứng là 0,7722; 0,7717; 0,7707; 0,7694. Chưa có lý do dùng nhiều CNN hơn trên Tox21.

## Dữ liệu và độ ổn định của thứ hạng

### Phân hoạch nội bộ và test không đo cùng mức độ mới

Với mỗi hàng giữ lại, tính Tanimoto ECFP4 nhị phân tối đa tới các parent trong outer train. Trên p2/p3, bỏ đúng một parent Tox21 không chuẩn hóa được khỏi phép đo khoảng cách, vẫn giữ trong chỉ số tổng. Cột frozen test lấy từ phân tích đã lưu của v3, không tính lại dự đoán.

| Bộ và phép đo | Trung vị tương tự cực đại | Tỷ lệ dưới 0,4 | Tỷ lệ từ 0,7 |
|---|---:|---:|---:|
| hERG p2 / p3 | 0,600 / 0,604 | 23,3% / 22,5% | 28,7% / 29,8% |
| hERG frozen test | 0,71 | 11,9% | 52,0% |
| Tox21 p2 / p3 | 0,367 / 0,370 | 59,2% / 57,7% | 1,8% / 1,9% |
| Tox21 frozen test | 0,41 | 46,9% | 7,3% |

Trên hERG p3, trong nhóm xa dưới 0,4, RF cuối phiên đạt 0,7303, C8 đạt 0,7487 và KD8 đạt 0,7618. Trong nhóm từ 0,7, ba điểm là 0,8815, 0,8758 và 0,8816. Vì vậy có lý do kiểm tra giả thuyết **KD hữu ích hơn khi gặp cấu trúc xa**. Không thể kết luận đây là nguyên nhân duy nhất của đảo hạng. Test có nhiều phân tử gần hơn, cỡ train khác và có cả các cặp nằm chéo hai nhóm. AUROC toàn bộ không phải trung bình có trọng số đơn giản của AUROC trong từng nhóm.

Thật vậy, trên p3 hERG, các cặp có cả hai phân tử xa chỉ chiếm khoảng 4,75% khối lượng cặp. Chúng đóng góp khoảng +0,00066 vào mức tăng +0,00782 của KD; các cặp có một phân tử xa đóng góp +0,00392 và không có phân tử xa +0,00324. Đây là lý do không nên huấn luyện chỉ trên các trường hợp xa. [Truong và cộng sự, 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13862622/) phân biệt rõ câu hỏi mà scaffold split, similarity split và temporal split trả lời. [Landrum và cộng sự](https://link.springer.com/article/10.1186/s13321-023-00787-9) cũng chỉ ra giả lập thời gian không thay thế hoàn toàn dữ liệu theo thời gian thật.

### Tox21 có hai nhóm quá lớn

Train có 441 nhóm scaffold tổng quát. Hai nhóm 1.845 và 1.779 dòng chiếm 57,9% toàn bộ train. Một nhóm là khung sáu cạnh sau tổng quát hóa, nhóm còn lại là scaffold rỗng hoặc không có kết quả. Kích thước ba fold gần bằng nhau nhưng độ đa dạng rất khác.

| Phân hoạch | Số nhóm trong từng fold | Tỷ trọng nhóm lớn nhất trong từng fold | Bootstrap đủ lớp |
|---|---|---|---:|
| p2 | 22 / 39 / 380 | 86,5% / 87,9% / 10,4% | 3.168 / 4.000 |
| p3 | 42 / 352 / 47 | 90,3% / 10,3% / 84,5% | 3.827 / 4.000 |

Ở p2 có một tác vụ trong một fold mà mọi ca dương chỉ đến từ hai nhóm. Riêng NR-AR-LBD, C8 thay đổi từ 0,7760 sang 0,6608 giữa p2 và p3, trong khi macro C8 chỉ đổi khoảng −0,0010. Không nên chọn mask hoặc head bằng một macro duy nhất. Báo cả AP, số dương, số nhóm dương, từng fold, từng tác vụ và tỷ lệ bootstrap hợp lệ. Với dữ liệu lệch lớp, [Saito và Rehmsmeier](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432) giải thích vì sao precision–recall bổ sung thông tin mà ROC có thể che đi.

Trên Tox21 p3, nhóm có ít nhất 20 nguyên tử nặng cho C8 0,7197 so với 0,7756 ở nhóm nhỏ hơn; cả 36 ô tác vụ × fold đều có hai lớp ở cả hai lát cắt. Trung vị nguyên tử nặng của train gốc là 14, của validation và test cũ là 24 và 23. Nên thêm kiểm tra kích thước và miền cấu trúc vào phân tích lỗi thay vì quy mọi vấn đề cho class imbalance.

### Kiểm tra trực tiếp giả thuyết liên tác vụ và hiệu chuẩn

Thử hồi quy logistic L2 cố định C=0,01, dùng logit dự đoán inner-OOF từ bốn fold scaffold cho từng outer train. Dùng cột cùng tác vụ làm đối chứng, sau đó cho phép đọc mọi tác vụ. Không cấp nhãn tác vụ khác khi suy luận. Đây là phép thử ý tưởng v5 trên teacher sẵn có của v8, không phải tái tạo đầy đủ v5. Các logit được chặn xác suất trong [0,02; 0,98] ở cả hai nhánh so sánh.

| Đầu vào tầng hai | p2: tất cả trừ cùng tác vụ | p3: tất cả trừ cùng tác vụ |
|---|---:|---:|
| RF CV | +0,0048 | +0,0117 |
| Mạng A8 | −0,0081 | −0,0032 |
| RF CV + A8 | −0,0140 | −0,0024 |

Các CI theo scaffold đều chứa 0. Lớp liên tác vụ có thể hữu ích cho rừng huấn luyện từng nhãn riêng nhưng không mặc nhiên hữu ích khi đầu vào đã có backbone multitask. Hướng an toàn hơn là giữ đầu riêng và chỉ thêm phần dư liên tác vụ hạng thấp nếu nó thắng đối chứng chỉ dùng logit cùng tác vụ. Quy trình xếp tầng phải học trên dự đoán ngoài fold như [Naimi và Balzer](https://pmc.ncbi.nlm.nih.gov/articles/PMC6089257/), không dùng lại offset tính từ một phân hoạch không khớp.

Với balanced BCE, đặt `w = sqrt(n_neg/n_pos)` trên outer train. Nếu q là xác suất tối ưu của loss có trọng số, nghiệm ở mức quần thể cho phép hiệu chỉnh `p = q / (q + w*(1-q))`. Với w dương cố định trong một ô tác vụ × fold, phép biến đổi tăng nghiêm ngặt nên không đổi thứ tự; [Lin và cộng sự](https://link.springer.com/content/pdf/10.1007/s42519-026-00572-5.pdf) trình bày cơ sở của phép đổi odds này. Với mạng hữu hạn, đây là phép hiệu chỉnh cần kiểm tra chứ không bảo đảm xác suất đúng.

Trên Tox21 p3, áp dụng sau khi trung bình ba xác suất của C8 làm Brier giảm từ 0,07880 xuống 0,05600, AUROC và AP không đổi. Nếu hiệu chỉnh trước khi trộn với RF cuối phiên, AUROC hệ lai đổi từ 0,78962 thành 0,79423 và AP từ 0,31679 thành 0,31908. Hiệu AUROC +0,00460 có CI [−0,00210; +0,01259]. **Không so 0,79423 CV với 0,79541 test.** Thay threshold, ngược lại, chỉ đổi quyết định nhị phân, không cải thiện thứ hạng.

## Kiến trúc đề xuất: SMILESGNN v9 M+C

### Giả thuyết nghiên cứu

Nếu G giữ đủ thông tin phân tử liên quan đến nhãn và cách viết S chỉ phụ thuộc vào G cùng một nguồn ngẫu nhiên độc lập với Y, thì `P(Y | G,S) = P(Y | G)`. Đổi cách viết không tạo thêm phép đo sinh học. Nhưng mô hình thực tế quan sát biểu diễn nén của G và có lượng dữ liệu hữu hạn. Một đường duyệt SMILES có thể cung cấp cách tính rẻ hơn cho một số quan hệ, hoặc chỉ mang lại tín hiệu về định dạng. Vì vậy câu hỏi kiểm chứng là: **ngữ cảnh chuỗi có cải thiện thứ hạng ngoài scaffold khi graph đã giữ được thông tin đa tầng và đối chứng cũng thấy cùng ký hiệu nguyên tử không?**

~~~text
  Đồ thị có cạnh                       SMILES có ánh xạ nguyên tử
         |                                    |             |
     GIN v7, H1...H5                 MLP ký hiệu a_i     CNN dùng chung
       |        |                             |         /             \
       |     H5 + local -> g_i                 |   chuỗi đủ     một token tâm
       |        |                             |         \             /
       |        +--------> gate <-------------+          hiệu delta_i
       |        |            |                                  |
       |        |            +----------- điều tiết <------------+
       |        |                         |
       |        +--------------> [g_i, a'_i, g_i * a'_i]
       |                                   |
       |                      pooling nút + cặp theo khoảng cách
       |                          + truy vấn từng assay nếu Tox21
       |                                   |
  Đếm mềm theo từng tầng -> logit phụ + logit chính -> 1 hoặc 12 logit
~~~

`M+C` không cần RF, fingerprint dựng sẵn hoặc descriptor toàn phân tử làm đầu vào khi suy luận. Bản hERG và bản Tox21 khởi tạo từ cùng nguồn nhưng fine-tune riêng. Chưa nên ép hai endpoint vào một backbone tinh chỉnh chung: đó là một giả thuyết khác, cần kiểm tra negative transfer và loại trùng parent liên bộ trước.

### M: số đếm mềm qua nhiều bán kính

Mỗi H_l có 300 kênh trên một nguyên tử. Dùng năm phép chiếu độc lập, mỗi phép tạo phân phối trên 32 mẫu học được. Với N nguyên tử hợp lệ, phần đọc đa tầng có dạng:

~~~text
p[i,l]  = softmax(W[l] * LayerNorm(H[i,l]) + b[l])   # 32 phần tử
c[l]    = sum_i p[i,l]                              # sum_k c[l,k] = N
r[l]    = concat(log(1+c[l]), sqrt(c[l]/N + 1e-8))  # 64 chiều
z_scale = MLP(concat(r[1],...,r[5]))                # 320 -> 64 -> T
z       = z_base + alpha[t] * z_scale               # alpha khởi tạo 0,1
~~~

Nhánh log-count giữ độ lớn, nhánh tỷ lệ giảm phụ thuộc vào kích thước. Cả hai cùng hiện diện để mô hình có thể sử dụng hoặc giảm trọng số tín hiệu kích thước. Các ô mềm không phải nhóm chức đã được định danh và không bảo đảm mã hóa đơn ánh. Phân tích bổ sung nên đo entropy, mức sử dụng từng ô và độ ổn định khi đổi seed để phát hiện các ô bị bỏ trống hoặc đồng nhất.

Ý tưởng dựa trên [neural fingerprints của Duvenaud và cộng sự](https://arxiv.org/html/1509.09292), [Jumping Knowledge](https://proceedings.mlr.press/v80/xu18c.html) và histogram nhiều độ sâu của [WL subtree kernel](https://jmlr.csail.mit.edu/papers/volume12/shervashidze11a/shervashidze11a.pdf). Mỗi ý tưởng riêng đã có tiền lệ. Đối chứng mạnh nhất là `L`: vẫn năm bộ chiếu, vẫn 320 chiều, nhưng tất cả chỉ thấy H5. Nếu M không thắng L, tăng điểm so với B chưa đủ để kết luận nhiều bán kính có ích.

### C: phần dư ngữ cảnh ghép đúng nguyên tử

Với cùng CNN, cùng embedding và cùng LayerNorm, chạy đường đầy đủ và đường chỉ nhìn ký hiệu của nguyên tử i. Ở CNN hiện tại có thể tính chính xác đường một token bằng trọng số chính giữa của mỗi kernel, không phải chạy N lượt CNN.

~~~text
delta_i = CNN(S)[pos(i)] - CNN([token_i])[0]
gate_i  = sigmoid(w * concat(g_i, a_i) + b)            # b khởi tạo −2
a'_i    = a_i + gate_i * W * concat(delta_i, g_i * delta_i)
h_i     = fusion(concat(g_i, a'_i, g_i * a'_i))
~~~

Nếu cửa sổ thực sự chỉ có token tâm, hiệu phải bằng 0. Trên chuỗi đầy đủ, hiệu vẫn có thể phụ thuộc loại nguyên tử qua phi tuyến, nên không gọi nó là phần trực giao hay thông tin nhân quả. Gate cho phép giảm can thiệp của chuỗi; nó không phải xác suất hay lời giải thích hóa học. Đặt delta trước pooling giúp cả đầu cặp và đầu tác vụ nhìn thấy thay đổi theo ngữ cảnh.

Đối chứng `M+F` đưa toàn bộ CNN vào cùng vị trí, không trừ đường tâm. `M+A` thay CNN bằng MLP từng nguyên tử gần bằng tham số. Khi đánh giá cần huấn luyện lại các đối chứng và dùng thêm `erase=True`, xáo trộn ánh xạ trong cùng phân tử, tốt hơn nữa là xáo trong cùng loại nguyên tử. Xóa hoặc xáo ở inference chỉ là can thiệp chẩn đoán, không thay thế đối chứng train từ đầu. Nếu `M+C` không hơn `M+A` và `M+F`, không gán công lao cho phép trừ ngữ cảnh.

### E: nhánh cạnh và tâm, chưa bật trong cấu hình chính

Giữ GIN cũ để tái sử dụng checkpoint. Nhánh phụ chiều 64 đưa các thuộc tính cục bộ vào từ đầu, chạy hai bước rồi cộng một phần nhỏ vào g_i. Nó tách phép biến đổi nút tâm khỏi láng giềng, đồng thời điều biến từng thông điệp bằng đúng cạnh nối hai nút.

~~~text
u_i(0)  = W0 * H_i(0) + local_i
m_ji    = W_near * u_j * (1 + tanh(edge_embedding_ji))
u_i(1+) = LayerNorm(u_i + GELU(W_root * u_i + sum_j m_ji / sqrt(max(1,degree_i))))
g'_i    = g_i + beta * u_i(2)
~~~

Cơ chế này là bản nhẹ theo tinh thần [edge-conditioned filters](https://openaccess.thecvf.com/content_cvpr_2017/papers/Simonovsky_Dynamic_Edge-Conditioned_Filters_CVPR_2017_paper.pdf). [Wojtuch và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC10507875/) cũng cho thấy lựa chọn đặc trưng nguyên tử phụ thuộc bài toán và backbone. Nếu E không thắng, không xem đó là bằng chứng chung rằng thông tin cạnh vô ích. Đối chứng tiếp theo, khi cần, là thay encoder bằng D-MPNN dùng thông điệp theo liên kết có hướng như [Yang và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC6727618/); phải tính cả khác biệt tiền huấn luyện và đặc trưng.

### Đầu ra và loss

- **hERG:** khởi đầu với BCE thường, 16 epoch. Nếu M đã ổn định nhưng còn thua về thứ hạng, thử thêm một hạng tử pairwise logistic riêng: `mean softplus(-(z_pos - z_neg))`. Lấy cặp trong cùng tác vụ và chỉ từ train, so với BCE với cùng ngân sách. [Gao và Zhou](https://arxiv.org/html/1208.0645) chứng minh tính nhất quán AUC cho surrogate logistic theo cặp dưới các điều kiện lý thuyết; không bảo đảm tăng trên mẫu nhỏ hay khi phân phối đổi.
- **Tox21:** giữ 12 logit, masked BCE với trọng số căn bậc hai, trung bình theo tác vụ có nhãn, 8 epoch và pooling bằng query riêng. Khi thử pairwise, bỏ qua task thiếu một lớp trong batch, không gán 0 cho nhãn thiếu. Đánh giá thêm AP và Brier; [nghiên cứu tối ưu AP tại NeurIPS](https://papers.nips.cc/paper/2021/file/0dd1bc593a91620daecf7723d2235624-Paper.pdf) là nguồn cho thí nghiệm riêng nếu mục tiêu chuyển sang truy xuất ca dương hiếm.
- **Cả hai:** giữ AdamW, learning rate 0,0003 cho Hu và 0,001 cho phần còn lại, weight decay 0,005, batch 128, cosine T_max=32. Dùng một trong bốn cách viết khi học và canonical khi đánh giá chính để so được với v8. Tách riêng thí nghiệm nhiều cách viết ở inference; v7 p1 từng đạt 0,8296 xuống 0,8291 trên hERG và 0,7611 xuống 0,7606 trên Tox21 khi trung bình bốn cách viết P1d. Tăng chi phí suy luận chưa cho lợi ích rõ.

## Chiến lược theo mục tiêu

### Nếu ưu tiên hạng cao nhất của hệ thống

Không chỉ trộn thêm một mạng vào RF cũ. Nền v5 không dùng mạng đã đạt 0,8936 hERG trong lịch sử, cao hơn điểm 0,890 của tổ hợp cuối phiên. Cần tái huấn luyện nền v5 bên trong các fold mới để kiểm tra xem mạng có sửa được lỗi của **nền mạnh** hay chỉ sửa lỗi của một RF yếu hơn.

1. **Dựng lại đối chứng:** huấn luyện trong từng outer train bộ đặc trưng F0 và F1 của v5. hERG dùng RF + HistGradientBoosting trên hai bộ, Tox21 dùng RF lá tối thiểu 3 + ExtraTrees trên F1. Giữ RF cuối phiên và RF CV v8 như hai mốc riêng. Không lấy `offsets_v5` từ lượt cũ làm đầu vào vì inner split cũ là stratified, không khớp outer scaffold mới.
2. **Thử phép gộp đơn giản trước:** so nền v5, nền + M, nền + M+A và nền + M+C, cùng số seed và trọng số 50:50 cố định trên xác suất. Tox21 kiểm tra thêm bản hiệu chỉnh odds tính từ outer train trước khi trộn. Nếu cần học trọng số hoặc hiệu chuẩn, tạo dự đoán inner-OOF của cả hai thành viên và fit tại đó, tuyệt đối không học bằng outer holdout.
3. **Tách đóng góp:** nếu nền + M+C thắng nền nhưng bằng nền + M+A, đóng góp là từ họ neural chứ chưa phải ngữ cảnh SMILES. Nếu phiên bản học trọng số không thắng 50:50, giữ cách đơn giản. Không quét trọng số trên test cũ, dù chỉ để tìm một dòng vượt 0,8951.

Bộ v5 refit và các tổ hợp trên **chưa chạy** trong khảo sát này. Đó là bước quyết định còn thiếu để chứng minh có thể đứng đầu toàn bộ leaderboard, không phải điều được suy ra từ kết quả RF + C8.

### Nếu ưu tiên một kiến trúc độc lập để viết paper

Giữ `M+C` làm ứng viên nghiên cứu có cả hai nhánh lúc suy luận. Báo một seed, trung bình điểm từng seed và điểm ensemble thành ba dòng khác nhau. Nếu cần một checkpoint duy nhất, nên ưu tiên thêm KD vào ứng viên đã khóa hơn là gộp ba mạng rồi gọi đó là mạng đơn. KD8 hERG p3 tăng từ 0,8234 lên 0,8392 khi so trung bình AUROC từng seed, lớn hơn mức +0,0078 khi so hai ensemble ba seed.

Một hướng nghiên cứu tiếp theo là **distillation theo cặp có kiểm soát độ tin cậy**, không phải lặp lại E2. Teacher phải được huấn luyện ngoài inner fold; cặp dùng để so thứ hạng nên đến từ cùng inner holdout để hai phân tử dùng cùng teacher và cùng thang điểm. Thử riêng hard-only, xác suất OOF như v8, rồi mới thêm phân phối thứ tự mềm của teacher. Không coi xác suất cực đoan là độ tin cậy cao nếu chưa kiểm tra calibration theo độ gần. [ReMoD-Mol](https://pmc.ncbi.nlm.nih.gov/articles/PMC13817540/) đã dùng teacher descriptor/fingerprint OOF, nên “có distillation nhưng không cần teacher khi suy luận” không tự tạo tính mới.

Nếu mục tiêu nghiêm ngặt là không dùng tri thức fingerprint ngay cả khi học nhãn, báo riêng một nhánh chỉ hard-label. Nếu chỉ thí nghiệm KD thắng, mô tả đó là mạng dùng tri thức đặc quyền khi huấn luyện, không phải bằng chứng tự học được toàn bộ thông tin từ SMILES.

### Đặt đóng góp trong nghiên cứu hiện có

| Hướng | Bằng chứng và quyết định |
|---|---|
| Học graph + chuỗi | [UniMAP](https://arxiv.org/pdf/2310.14216) đã ghép ở cấp mảnh và phân tử; [CAGE-Fusion](https://link.springer.com/article/10.1186/s13321-026-01207-4) dùng co-attention có cổng. Phần đáng kiểm tra là hiệu số với cùng CNN trên token tâm và đối chứng ngang thông tin, không phải sự tồn tại của hai nhánh. |
| Che token và tiền huấn luyện | [MoleSG](https://pmc.ncbi.nlm.nih.gov/articles/PMC11129775/) dùng che không giao nhau nhưng chuyển sang graph encoder khi fine-tune. Nếu mở lại hướng này, che một vùng liên thông trên cả hai nhánh cho loss chính và kiểm tra đầu tái tạo khi ngắt nhánh còn thấy mục tiêu. [Hu và cộng sự](https://cs.stanford.edu/people/jure/pubs/pretrain-iclr20.pdf) cung cấp lý do để tách đối chứng học trước cấp nút và cấp đồ thị. |
| Descriptor và fingerprint | [CheMeleon](https://pubmed.ncbi.nlm.nih.gov/42734497/) và [mô tả kỹ thuật](https://arxiv.org/html/2506.15792) cho thấy hướng học dự đoán descriptor có giá trị trong chế độ ít dữ liệu. V6 đã có tiền huấn luyện ECFP, atom-pair và descriptor; chỉ nên lặp nếu giữ cùng corpus, backbone, số bước và thay riêng mục tiêu. [UMSGFNet](https://www.nature.com/articles/s42004-026-02010-w) là đối chứng cho cách ghép fingerprint tường minh ở inference. |
| Cộng hưởng hay trùng lặp | [Raihan và cộng sự, preprint tháng 12/2026](https://arxiv.org/pdf/2612.12678) cho thấy kết quả phụ thuộc bài toán và có lợi ích trên Tox21 trong một số phép so. Họ dùng encoder đóng băng và ghép muộn, không chứng minh mô hình joint của dự án là dư thừa. [Đánh giá hệ thống của Deng và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC10575948/) củng cố yêu cầu so với biểu diễn cố định mạnh. |
| Tác vụ, motif và hình học | [Park và cộng sự](https://link.springer.com/article/10.1186/s13321-025-01110-4) sử dụng pooling theo tác vụ với Tox21 ở vai trò phụ. [MoTIF-X](https://pmc.ncbi.nlm.nih.gov/articles/PMC13894658/) cho ví dụ về kiểm tra ghép sai đặc trưng hình học. Chỉ thêm motif hoặc conformer khi đã khóa 2D và có đối chứng tương ứng; không lấy điểm từ split khác làm mức tăng kỳ vọng. |
| Tổng quát hóa và dữ liệu | [ToxBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC13818108/) và [kiểm toán leaderboard TDC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13417885/) cho thấy cần kiểm soát trùng cấu trúc và nguồn dữ liệu. [MoleculeACE](https://pmc.ncbi.nlm.nih.gov/articles/PMC9749029/) nghiên cứu chênh lệch hoạt tính định lượng; hai nhãn nhị phân khác nhau ở phân tử gần nhau chỉ là cờ chẩn đoán, không mặc nhiên thỏa định nghĩa activity cliff của paper. |

Đóng góp có thể bảo vệ nếu dữ liệu ủng hộ là phép kiểm tra giá trị biên của ngữ cảnh sau khi đã cung cấp cho graph nhiều bán kính và đối chứng cùng ký hiệu. Đây là một giả thuyết về cơ chế, chưa phải xác nhận tính mới tuyệt đối. Nếu CNN không vượt đối chứng, kết quả âm vẫn có ích: nó phân biệt hiệu ứng biểu diễn graph, augmentation, số seed và ngữ cảnh.

## Kế hoạch kiểm chứng và điểm dừng

### Các vòng ablation

| Vòng | So sánh | Câu hỏi và quyết định |
|---|---|---|
| G0 | `B` đối chiếu P1b / TRatoms; chạy lại cùng cấu hình | Kiểm tra thứ tự hàng, mask, transfer, nhiễu giữa các lần fit. Không dùng hai lần fit khác nhau như cùng một bộ dự đoán. |
| G1 | `B`, `L`, `M` | Nếu M thắng B nhưng không thắng L, chưa có bằng chứng cho đọc nhiều tầng. Đây là vòng nên chạy trước. |
| G2 | `M`, `M+A`, `M+F`, `M+C` | Ưu tiên so M+C với M+A và M+F. Nếu chỉ thắng M, có thể do dung lượng. So thêm C8 và biến thể v8 tốt nhất được khóa trước. |
| G3 | `M+E` so M; nếu cần, `M+E+C` so M+E và M+E+A | Kiểm tra giả thuyết thông điệp theo cạnh. Không mặc định gộp E vào ứng viên chính. |
| G4 | Một ứng viên khóa × hard / KD / pairwise; nhánh lai v5 riêng | Thay một yếu tố mỗi lần. Nếu có tri thức bên ngoài, so với đối chứng được cấp cùng dữ liệu. |
| G5 | Mô hình khóa, baseline khóa, tập có nguồn hoặc thời gian chưa dùng | Chấm một lần. Báo từng endpoint, AP, Brier, độ ổn định theo scaffold và số seed; không đổi công thức sau khi xem nhãn. |

Vòng G1 với 3 cấu hình × 3 seed × (5 fold hERG + 3 fold Tox21) cần 72 lượt fine-tune. Nếu muốn dừng sớm theo mục tiêu chính, chỉ chạy hERG trước, 45 lượt. Các số này là số fit của kế hoạch, không phải số lần đã chạy. Chưa có căn cứ dự đoán mức tăng hoặc thời gian huấn luyện của v9.

### Quy tắc quyết định đề xuất

- **Sàng lọc:** đặt hERG là endpoint chính. Giữ một thay đổi nếu lợi thế trung bình ít nhất +0,005 AUROC so với đối chứng phù hợp nhất, dương ở ít nhất 4/5 fold hERG hoặc 2/3 fold Tox21, cùng dấu theo các seed, CI ghép cặp theo scaffold loại 0. Báo AP song song; đặt trước điều kiện không giảm quá 0,01 AP hoặc AUROC ở endpoint còn lại. Đây là ngưỡng kỹ thuật đề xuất, không phải chuẩn công bố quốc tế.
- **Xác nhận nội bộ:** đã xem p2 và p3, nên cả hai là dữ liệu phát triển. Nếu cần thêm một phân hoạch p4 thì khóa trước fold, seed, cặp so, cách gộp và ngân sách, rồi dùng nó như stress test. Chạy thêm split không sinh thêm phân tử. Giữ nguyên cụm parent, kiểm tra cấu trúc gần, đánh giá riêng theo nguồn và độ mới; không chia vụn hai nhóm Tox21 chỉ để làm đẹp CI.
- **Khẳng định khoa học:** protocol gốc đặt mốc mạnh hơn: ít nhất +0,020 AUROC trên một endpoint chính so với baseline fingerprint được đối xử ngang bằng, CI ghép cặp loại 0, ablation quy được lợi ích cho thành phần học và xác nhận trên tập chưa chạm. Chốt trước một tiêu chí chính hoặc hiệu chỉnh nhiều phép thử. [Cawley và Talbot](https://jmlr.csail.mit.edu/beta/papers/v11/cawley10a.html) chỉ ra sai lệch chọn mô hình có thể cùng cỡ chênh lệch giữa thuật toán.
- **Nguồn dữ liệu:** tập hERG ngoài cũ đã được xem. Muốn xác nhận, cần tập mới phù hợp loại phép đo và định nghĩa nhãn, loại trùng với train, validation, test, tập ngoài cũ và corpus phụ. Chưa xác minh được một tập như vậy trong workspace. Không chuyển điểm Tox21 thành kết luận về độc tính lâm sàng, và không dùng ClinTox định dạng gốc để nâng hạng.

Đường cong học RF đã lưu ở v5 là một lý do để dành nguồn lực cho dữ liệu. Từ 70% lên 100% train, AUROC hERG tăng 0,8711 lên 0,8818 và macro Tox21 tăng 0,7631 lên 0,7800. Đó là các tập con ngẫu nhiên, không chứng minh thêm từng ấy dữ liệu mới sẽ tạo mức tăng tương tự. Ưu tiên thu thập hoặc thẩm định nguồn bổ sung có quy trình đo tương thích, đồng thời dành riêng một nguồn chưa dùng cho xác nhận.

### Trạng thái triển khai

Prototype `v9_model.py` tương thích vòng `fit_net` của v8. Số tham số học được của L và M bằng nhau: 2.179.612 trên hERG, 2.184.789 trên Tox21. M+C và M+F cũng bằng nhau: 2.249.629 và 2.254.806 tương ứng. M+A nhiều hơn M+C đúng 416 tham số. Trong phép trừ ngữ cảnh, bias LayerNorm chung bị triệt tiêu về đại số; prototype giữ tham số trong state_dict để nạp strict và đóng băng riêng bias này ở cả C và F.

Đã qua 10 kiểm thử CPU, gồm đối chiếu baseline, trạng thái trung gian, CNN một token, tổng số đếm, đổi chỉ số nút kèm ánh xạ, padding, gradient và nạp lại trọng số. Smoke test riêng đã thực hiện 16 lượt nhỏ: 8 cấu hình × 2 bộ dữ liệu. Chưa chạy đầy đủ G1, chưa huấn luyện lại v5 theo p2/p3, chưa ghi checkpoint v9 phục vụ và chưa xác nhận trên tập độc lập. `README.md` trong gói kỹ thuật mô tả cách tái lập và các lệnh chủ động.

**Quyết định tiếp theo:** chạy B, L và M trước. Nếu M thắng L, dùng M làm nền cho phép thử ngữ cảnh; chỉ khi M+C vượt đối chứng tương đương mới gọi đó là tiến bộ của SMILESGNN hai nhánh. Hệ lai có đường ngắn hơn tới kỷ lục nội bộ, nhưng không được dùng thay bằng chứng rằng kiến trúc độc lập đã thắng.
