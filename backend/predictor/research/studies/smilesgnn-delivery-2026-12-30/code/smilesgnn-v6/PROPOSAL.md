# Đề xuất nghiên cứu SMILESGNN sau v6

**Câu hỏi chính.** Khi đã cung cấp đầy đủ thông tin nguyên tử cho GNN, việc học trên nhiều thứ tự duyệt SMILES còn cải thiện khả năng xếp hạng phân tử thuộc scaffold mới không?

Tôi chọn **Aug + tiền huấn luyện chung tại nguyên tử và cặp nguyên tử** làm hướng chính. `Aug` là điểm xuất phát đã đo. Các thử nghiệm P1–P4 bên dưới **chưa chạy**. Ưu tiên P1 rồi P2. Chỉ đưa P3 và P4 vào sau khi khóa mô hình. [Kết quả nền](REPORT.md)

## 1. Mô hình cũ bỏ lỡ gì?

Trong [v3](../v3-cases-run/smilesgnn-v3-cases/sgnn3/core.py#L381), Transformer hai lớp, rộng 96, gộp trung bình các token. GATv2 ba lớp nối biểu diễn qua các tầng rồi lấy trung bình và cực đại theo nút. `Z1_sg_d01` hạ dropout trong hai bộ mã hóa từ 0,4 xuống 0,1. Hai nhánh chỉ gặp nhau **sau khi mất chỉ số nguyên tử**. Nếu hai phân tử có các nhóm chức tương tự nhưng vị trí tương đối khác nhau, đầu ghép chỉ còn thấy phần thông tin mà mỗi nhánh đã tự giữ lại.

Có hai lưu ý từ mã và kết quả cũ.

1. Trên validation, đồ thị `Z1_g_d01` đã đạt 0,7938 / 0,7575, gần hoặc cao hơn hai nhánh `Z1_sg_d01` ở 0,7943 / 0,7527. Cặp `D_sge_anchor` và `D_ne_anchor` trong [phân tích loại chuỗi](../v3-cases-run/smilesgnn-v3-cases/analysis/da9_drop_sequence.py) còn đổi GATv2 thành GINE. Vì vậy hiệu giữa chúng không cô lập được tác dụng của chuỗi.
2. [Tokenizer v3](../v3-cases-run/smilesgnn-v3-cases/vendor/smiles_tokenizer.py) dùng lớp ký tự cho `Cl` và `Br`, tách thành hai token, đồng thời gộp dãy chữ số. Đây là trở ngại cho ghép đúng nguyên tử. Trong v6, `Cl`, `Br` và nguyên tử trong ngoặc vuông là từng token riêng. Dấu nhánh và liên kết được giữ. Mọi nhãn đóng vòng được quy về cùng một token. Nhờ vậy số hiệu vòng không trở thành mã nhận diện, nhưng CNN cũng không biết trực tiếp hai đầu nào đóng cùng vòng. Đây là một hạn chế cụ thể để P2 xử lý.

## 2. Lý thuyết và kiến trúc đã thử

**Giới hạn thông tin.** Gọi M là phân tử có đầy đủ thuộc tính đã ghi, G là đồ thị và S là SMILES sinh từ M. Nếu G giữ đủ thông tin liên quan của M và cách duyệt độc lập với nhãn khi biết G, thì I(Y, S | G) = 0. Thêm chuỗi không tạo phép đo hóa học mới. Với ít mẫu và hai bộ mã hóa hữu hạn, thứ tự duyệt vẫn có thể làm một số quan hệ dễ học hơn. Điều kiện trên cũng có thể bị vi phạm khi G bỏ thuộc tính như điện tích hoặc khi cách ghi mã hóa nguồn dữ liệu.

[GIN dùng trong v6](../v3-cases-run/smilesgnn-v3-cases/vendor/pretrained_gnn.py#L60) đọc số hiệu nguyên tử và chirality, còn cạnh mang loại và hướng liên kết. Điện tích hình thức, hydro ghi trong ngoặc và tính thơm của nguyên tử chưa có kênh riêng ở đầu vào nút. Một token như `[nH]` có thể giúp bằng chính thuộc tính cục bộ đó. `NoCtx` mạnh là lý do cần đối chứng GNN giàu thuộc tính. Nghiên cứu về [cách biểu diễn nguyên tử](https://link.springer.com/article/10.1186/s13321-023-00751-7) cũng xem lựa chọn thuộc tính như một biến thực nghiệm.

**Ghép trước khi gộp.** Trong [Pair](model.py), gọi π(i) là vị trí token của nguyên tử i theo thứ tự xuất của RDKit. Với mỗi chuỗi mới, tính lại π rồi kiểm tra đây là song ánh giữa nguyên tử và các vị trí nguyên tử.

~~~text
gᵢ = MLP(GIN₅(G)ᵢ)
sᵢ = CNN(S)π(i)
hᵢ = GELU(W [gᵢ, sᵢ, gᵢ ⊙ sᵢ] + b)
r  = [mean(h), sum(h)/√N, max(h), r₁, r₂, r₃, r₄]
rₖ = mean{tanh(Uhᵢ) ⊙ tanh(Vhⱼ) | d(i,j) thuộc dải k}
~~~

CNN gồm ba lớp tích chập một chiều có kết nối tắt, kernel 5, độ giãn 1, 2, 4. Cửa sổ lý thuyết là 29 token. Mỗi dải khoảng cách gồm 1–2, 3–5, 6–9 hoặc ít nhất 10 liên kết trên đường đi ngắn nhất. Bỏ cặp cùng nguyên tử và cặp khác mảnh. `Atom` bỏ bốn vector cặp. `Late` chỉ gộp từng nhánh. `Aug` lấy ngẫu nhiên một trong bốn cách viết mỗi lượt gặp một phân tử, đánh giá bằng canonical.

Phép gộp trên tập nút bất biến với việc đổi chỉ số mảng nếu đổi ánh xạ và ma trận khoảng cách tương ứng. CNN vẫn có thể nhạy với việc đổi đường duyệt. `sum/√N` giữ một phần tín hiệu kích thước, không có bảo đảm phân biệt mọi đa tập. [Xu và cộng sự](https://arxiv.org/abs/1810.00826) phân tích sức phân biệt của phép gộp láng giềng. [Graphormer](https://papers.neurips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf) dùng khoảng cách đường đi ngắn nhất trong attention. V6 dùng khoảng cách cho tích tương tác hạng thấp. Các lý thuyết này không bảo đảm tăng AUROC.

**Trao đổi hai chiều.** Trong [Bridge](bridge.py), cộng gᵢ vào embedding tại π(i) trước CNN, đưa đầu ra CNN về thứ tự nút rồi cập nhật qua hai lớp truyền thông điệp theo liên kết thật. Thông điệp là tổng láng giềng chia căn bậc hai của bậc nút. GIN ban đầu mang loại liên kết, hai bước mới chỉ dùng kề nhị phân. `OneWay` bỏ phép cộng đầu tiên, `Lex` thay CNN bằng MLP tại từng nguyên tử. Chênh lệch đo được không đủ để tiếp tục tăng số tầng.

## 3. Nhóm thí nghiệm đề xuất

### P1 · Tách thuộc tính nguyên tử khỏi ngữ cảnh chuỗi

**Mục tiêu** là xác định xem CNN có bổ sung thông tin mà một GNN được cung cấp đủ thuộc tính vẫn chưa học được hay không.

- Giữ GIN, đầu Pair, kích thước biểu diễn và lịch học. Thêm nhánh chiếu đặc trưng cục bộ cho từng nguyên tử gồm điện tích, tổng H, thơm, vòng, bậc, lai hóa và cấu hình lập thể khi xác định được. Dùng cùng thuộc tính này trong mọi bản.
- So bốn cấu hình cùng ngân sách tham số học được, chênh không quá khoảng 5%. P1a dùng đồ thị, P1b thêm MLP trên ký hiệu nguyên tử, P1c thêm CNN đọc canonical, P1d dùng cùng CNN học nhiều cách viết. Cho P1b thấy cùng lịch cách viết như P1d để kiểm soát thay đổi ký hiệu lập thể. Dùng thêm CNN đơn cùng bộ tách token.
- Phép thử chính là P1d trừ P1b. P1d trừ P1c đo riêng tác dụng của tăng cường dữ liệu. P1d trừ P1a cho biết giá trị tổng hợp của nhánh chuỗi. Nếu chỉ thắng P1a, chưa gán lợi ích cho ngữ cảnh.

### P2 · Học trước quan hệ giữa đường duyệt và liên kết

**Đề xuất chính để phát triển thành bài báo.** Khóa phân hoạch trước, dùng lại nguồn ZINC chưa gắn nhãn và lọc lại theo từng tập đánh giá. Thay việc chỉ học trước đồ thị bằng huấn luyện cả hai bộ mã hóa. Không đưa RF hoặc fingerprint vào đầu ra dự đoán nhãn.

1. Sinh hai cách duyệt khác nhau khi có thể. Ánh xạ mỗi lần về chỉ số nguyên tử. Mã hóa nhãn đóng vòng theo cặp, không học ý nghĩa của con số tùy ý.
2. Chọn các cặp nguyên tử gần nhau trên đồ thị nhưng xa nhau trên chuỗi, cùng mẫu đối chứng khớp loại nguyên tử và độ xa trên chuỗi. Dùng **riêng đầu ra chuỗi** dự đoán dải khoảng cách đồ thị. Loại số hiệu đóng vòng khỏi đầu vào phép dự đoán này. Không cấp trực tiếp ma trận khoảng cách hay embedding GIN cho đầu phụ đó.
3. Ở hướng ngược lại, che một phần thuộc tính cục bộ trước khi chạy GNN và dự đoán môi trường nguyên tử từ nút cùng ngữ cảnh chuỗi. Che cả ký hiệu đích để tránh chép đáp án. Huấn luyện thêm tính nhất quán giữa biểu diễn cùng nguyên tử qua hai phép duyệt. Giữ mục tiêu tái tạo nhằm tránh nghiệm biểu diễn hằng.
4. Tinh chỉnh cho từng bộ với cùng quy trình P1. So tiền huấn luyện riêng GIN, riêng CNN, hai nhánh học độc lập, và học chung. Cân bằng phân tử, tổng số bước và chi phí. So tiếp bản bỏ mục tiêu khoảng cách và bản bỏ nhất quán. Báo cả độ lệch xác suất sau khi viết lại.

Có tiền lệ rõ ràng. [DMP](https://arxiv.org/abs/2106.10234) học nhất quán giữa Transformer và GNN. [UniMAP](https://arxiv.org/abs/2310.14216) ghép ở cấp mảnh và phân tử. [MoleSG](https://pmc.ncbi.nlm.nih.gov/articles/PMC11129775/) khai thác che thông tin giữa hai cách biểu diễn. [Bjerrum](https://arxiv.org/abs/1703.07076) nghiên cứu nhiều SMILES cho cùng phân tử. Do vậy không nên tuyên bố tính mới chỉ vì có hai nhánh hay có ánh xạ nguyên tử. Điểm cần khảo sát tiếp là **lợi ích riêng của quan hệ xa trên chuỗi sau khi đã kiểm soát thông tin nguyên tử, kích thước mạng và cách chia hóa học**. Chưa xác minh đây là đóng góp đầu tiên trong tài liệu.

### P3 · Đầu dự đoán theo loại nhãn

- **hERG.** Nếu có thêm dữ liệu đã kiểm tra nguồn, tách đầu phụ dự đoán phần trăm ức chế ở nồng độ cố định khỏi đầu chính theo IC₅₀. So cùng lượng dữ liệu với baseline cây và GNN đơn. [hERGCentral](https://pmc.ncbi.nlm.nih.gov/articles/PMC3232635/) là nguồn ứng viên. [Sato và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC6034787/) chỉ ra khả năng bất đồng giữa phép đo một nồng độ và IC₅₀. Chưa tải hay kiểm tra độ trùng. Không dùng nó làm tập xác nhận IC₅₀ mặc định.
- **Tox21.** Mỗi tác vụ có một vector truy vấn riêng, lấy trung bình có trọng số trên các hᵢ của P2. Giữ thêm phần gộp chung, che nhãn thiếu rồi lấy trung bình loss theo tác vụ. So đầu tuyến tính chung, đầu riêng cùng dung lượng, và truy vấn riêng trên cùng backbone. [Nghiên cứu về chia sẻ biểu diễn và pooling theo tác vụ](https://link.springer.com/article/10.1186/s13321-025-01110-4) cung cấp cơ sở cho phép thử này. Báo cả 12 tác vụ, số dương và average precision.

### P4 · Chuyển giao sang ClinTox có kiểm soát

Chỉ sau khi khóa P1–P2. Loại parent của toàn CTS5 khỏi mọi tập học phụ. Đóng băng cả hai nhánh, gộp biểu diễn rồi thử hồi quy logistic L2 trên chuỗi, đồ thị và cả hai. Chọn hệ số điều chuẩn trên validation nội bộ từng fold. So với RF trên MACCS dùng cùng số dòng train. Báo AUROC gộp, từng fold, average precision, độ hiệu chuẩn và kiểm tra đổi cách viết. Không lấy kết quả trên ClinTox thô làm bằng chứng. [Thử nghiệm đổi định dạng đã lưu](../checkpoint-eval-2026-12-28/REPORT.md)

## 4. Điều kiện ra quyết định

- **Sàng lọc.** Chọn hERG làm tiêu chí chính. Đề xuất tiếp tục nếu lợi thế trung bình qua các fold so với từng đối chứng đơn và bản bỏ ngữ cảnh đạt ít nhất 0,010 AUROC, có cùng dấu ở đa số fold, và Tox21 không giảm quá 0,010. Cỡ chênh này là quy tắc thực dụng của dự án. So cả đơn và ensemble cùng số seed.
- **Xác nhận.** Trước khi chấm, khóa một mô hình, một nguồn mới chưa xem nhãn, loại assay, quy ước ngưỡng, xử lý mẫu có giới hạn đo, cách chuẩn hóa, trùng parent, thời gian và nguồn công bố. Ưu tiên bản ghi IC₅₀ mới cùng quy trình đo. Loại trùng với toàn bộ dữ liệu đã dùng, kể cả ChEMBL_37 ngoài và dữ liệu phụ. Kiểm toán mức gần, ước tính độ phân giải trước khi mở nhãn. Hiện chưa có nguồn độc lập đã thẩm định.
- **Mức bằng chứng.** Giữ biên 0,020 trên tiêu chí chính so với baseline fingerprint mạnh đã khóa, bootstrap ghép cặp theo phân tử và scaffold với khoảng 95% loại 0, kèm đối chứng bỏ nhánh. So riêng với RF, stack `S_b1` và ứng viên v5 dùng cùng dữ liệu. Nếu làm lại stack, tính lại dự đoán ngoài fold bên trong mỗi train con, không dùng các offset v4 cũ. Mọi phương pháp đều được dùng cùng dữ liệu phụ và ngân sách tìm tham số.
- **Phạm vi kết luận.** Thắng hERG không cho phép kết luận thắng Tox21 hoặc CTS5. Nếu phát biểu riêng nhiều kết quả chính, định trước cách điều chỉnh nhiều phép thử và kiểm tra từng endpoint trên dữ liệu phù hợp. Không dùng thêm seed để thay thế dữ liệu mới. [Protocol gốc](../v3-cases-run/smilesgnn-v3-cases/PROTOCOL.md)
