# SMILESGNN sau v9: bộ nhớ đồ thị cho hERG

GPT-6.3 Astra và Gemini Neon đã gửi báo cáo; Claude Opus 5.5 không hoàn tất. **Mình đề xuất dừng M+C và giữ KD8, bổ sung một nhánh bộ nhớ đồ thị GP2.** Mình đã chạy cấu hình này trên dữ liệu train hiện có: AUROC hERG tăng từ 0,84537 lên **0,85111** ở p2 và từ 0,84725 lên **0,85226** ở p3. Đây là kết quả của hệ lai, chưa phải một mạng đơn thắng leaderboard.

## Các mô hình đồng thuận

| Kết luận | GPT-6.3 Astra | Gemini Neon | Bằng chứng |
|---|:---:|:---:|---|
| Đọc cả năm tầng GIN chưa tốt hơn đọc tầng cuối với cùng số tham số. | ✓ | ✓ | Pilot G1: M − L = −0,00106 hERG và −0,00129 Tox21. |
| Tách riêng ngữ cảnh SMILES chưa giúp vượt CNN đầy đủ. | ✓ | ✓ | Pilot G2: M+C − M+F = +0,00017 và −0,00178; cả hai khoảng tin cậy chứa 0. |
| Trên hERG, thông tin cấu trúc tường minh bổ sung được cho điểm mạng. | ✓ | ✓ | Hai cách xây kernel khác nhau đều giúp khi ghép với mạng. Phương pháp nền: [graph kernel](https://pubmed.ncbi.nlm.nih.gov/16157471/) và [Tanimoto](https://papers.neurips.cc/paper_files/paper/2023/file/6a69d44b3386e50c06f7107ef4f29302-Paper-Conference.pdf). |
| Không nên thay mạng đa tác vụ Tox21 bằng 12 bộ kernel độc lập. | ✓ | ✓ | Trên p2, GPD đạt 0,74957 và kernel đa đặc trưng đạt khoảng 0,7363, đều dưới mạng đối chứng tương ứng. |
| Cần tách điểm CV nội bộ khỏi kỷ lục test cũ. | ✓ | ✓ | p2 và p3 chỉ đổi cách chia cùng các phân tử; xem [Cawley và Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) về sai lệch do chọn mô hình. |

## Các mô hình bất đồng

| Câu hỏi | GPT-6.3 Astra | Gemini Neon | Vì sao khác nhau |
|---|---|---|---|
| Nên giữ thông tin cấu trúc bằng cách nào? | Đếm chính xác lân cận, cặp xa và dùng thêm descriptor toàn phân tử. | Thêm biểu diễn vòng, tổng có dấu và kernel đếm lân cận. | Một bên kiểm tra trực tiếp quyết định của bộ phân loại, bên kia suy luận từ tương quan còn sót và giới hạn của GNN. |
| Khi nào nên tin kernel? | Trộn đều là đối chứng chính; kiểm tra phần hiệu chỉnh riêng. | Tăng trọng số kernel khi phân tử gần tập train. | Hiệu năng trong từng vùng không quyết định được thứ tự giữa hai phân tử thuộc hai vùng khác nhau. |
| Làm gì với Tox21? | Chưa có lý do thay mạng bằng GPD. | Chia sẻ thông tin giữa các tác vụ qua ma trận tương quan. | Hai báo cáo ban đầu đo hai phép khác nhau: khớp độc lập và trộn điểm sau dự đoán. |

## Phát hiện riêng

| Mô hình | Phát hiện | Ý nghĩa |
|---|---|---|
| GPT-6.3 Astra | Encoder GIN + CNN đóng băng tái tạo 128 tọa độ descriptor với R² khoảng 0,69 nhưng không cải thiện AUROC so với GP. | Tái tạo tốt không đảm bảo sửa đúng các cặp xếp sai. Bản nén dùng [xấp xỉ Nyström](https://www.jmlr.org/papers/volume6/drineas05a/drineas05a.pdf). |
| Gemini Neon | Trên hERG p2, RF nhỉnh hơn mạng ở nhóm rất gần train nhưng thua ở nhóm xa. Trên Tox21, trộn điểm giữa các tác vụ có tín hiệu. | Hai giả thuyết đáng thử riêng: cổng theo độ tương đồng và [kernel đa tác vụ](https://papers.neurips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf). |

## Phân tích và đề xuất kiến trúc

### V9 đã trả lời được câu hỏi nào?

Mình đã đối chiếu phiên Claude Code gần nhất của dự án, `fb9c35b3…`, kết thúc lúc 10:29:55 KST ngày 30/12/2026, với CSV của 72 lượt fit G1 và 96 lượt G2. GPT-6.3 Astra và Gemini Neon cùng xác nhận một ngoại lệ trong lời tổng kết của Claude Code: trên Tox21, M+C hơn M+A **0,00508**. Nhưng CI 95% là [−0,00597; +0,01119], chỉ 2/3 seed dương và M+C lại thua M+F, đối chứng có cùng số tham số. Vì vậy mình không đề xuất chạy G3 chỉ để cứu M+C. Nhánh cạnh G3 chưa được kiểm chứng, không phải đã bị bác bỏ.

Sai lầm cần tránh khi chuyển từ v9 sang v10 là lấy thành tích của bộ dò làm bằng chứng cho mạng đã fine-tune. Giữ encoder cố định rồi đổi đầu đọc chỉ cho biết tín hiệu có dễ đọc hơn hay không. Khi được cập nhật toàn bộ, chính mạng đối chứng cũng có thể học lại tín hiệu ấy. Hai mô hình đồng thuận về kết quả âm của v9 vì đều kiểm tra đúng đối chứng, chứ không phải vì có hai thí nghiệm độc lập.

### Kiến trúc đã chạy được

Mình lấy hai kênh đồ thị từ GPT-6.3 Astra và kiểm tra ý tưởng của Gemini Neon: không cần bảng descriptor toàn phân tử khi suy luận. Nhánh thứ nhất giữ nguyên P1d của SMILESGNN: GIN đọc đồ thị, CNN đọc SMILES, rồi ghép tại từng nguyên tử. KD8 là bản chưng cất `dist_C_ens`, C8 là bản học nhãn cứng `dist_C_hard`, còn A8 chỉ dùng token nguyên tử thay cho CNN ngữ cảnh. Nhánh thứ hai lưu hai loại số đếm. **G** đếm lân cận có gốc sau 0, 1, 2 lần cập nhật nhãn nút. **P** đếm cặp loại nguyên tử theo khoảng cách đường đi ngắn nhất, gộp từ 20 liên kết trở lên. Đây là hai bước 1-WL, không phải thuật toán 2-WL, kết hợp với [kernel đường đi ngắn nhất](https://ethz.ch/content/dam/ethz/special-interest/bsse/borgwardt-lab/documents/papers/BorKri05.pdf) và [kernel lân cận](https://jmlr.csail.mit.edu/papers/v12/shervashidze11a.html).

Sau `log1p` số đếm, đặt `H = T(G,G′) + T(P,P′)` với `T(u,v) = (u·v)/(||u||² + ||v||² − u·v)`. Trên mỗi fold, giải `(H_train + 2I)α = y_train − μ`, trong đó μ là tỷ lệ dương của phần train. Cho phân tử mới x, tính `m(x) = μ + H(x,train)α` rồi trả `s(x) = 0,5 p_KD8(x) + 0,5 m(x)`. Vì [Tanimoto dạng tích vô hướng là kernel nửa xác định dương](https://papers.neurips.cc/paper_files/paper/2023/file/6a69d44b3386e50c06f7107ef4f29302-Paper-Conference.pdf), cộng 2I cho nghiệm duy nhất. Bộ nhớ có thể đóng góp dương hoặc âm, không chỉ bỏ phiếu theo láng giềng gần nhất.

Trên 9.411 phân tử hERG, **KD8 + GP2** tăng +0,00574 ở p2, CI [0,00224; 0,00935], và +0,00501 ở p3, CI [0,00117; 0,00888]. Mức tăng dương ở 5/5 và 4/5 fold, cả ba seed đều dương, AP tăng +0,00637 và +0,00526. Điểm chính lấy trung bình dự đoán ba seed trước khi tính AUROC. Nếu chỉ dùng từng seed rồi lấy trung bình AUROC, hệ vẫn đạt 0,84891 và 0,85001. KD8 đã học từ teacher có RF, nhưng không chạy RF lúc suy luận. Nếu không muốn dùng teacher RF cả lúc học, **C8 + GP2** đạt 0,84979 và 0,85033.

### Những cơ chế không vượt qua đối chứng

Gemini Neon đề xuất cổng `w = 0,5 × similarity²`. Mình tái hiện được mức tăng +0,00612 và +0,00684 so với mạng gốc khi dùng hạng trong từng lô. Nhưng khi giữ nguyên hai thành viên và chỉ đổi cổng thành trộn đều, cổng lại thua 0,00117 và 0,00142. Với điểm GP2 và KD8 tính độc lập cho từng phân tử, cổng cũng không thắng. Do đó mình giữ 50:50, không kết luận đây là trọng số tối ưu.

Mình cũng kiểm tra đề xuất chuyển giao của GPT-6.3 Astra. Thêm kênh D từ 217 descriptor vào G và P tạo thành GPD. Khi giữ cùng đường chéo 3I, D giúp kernel tăng khoảng 0,009 ở cả hai phân hoạch. Nhưng cộng riêng phần chênh đó vào KD8 chỉ tăng 0,00129 và 0,00127. Mình thử tiếp một đầu đọc tuyến tính theo [RankRLS](https://link.springer.com/content/pdf/10.1007/s10994-008-5097-z.pdf), học từ các cặp dương–âm mà mạng và kernel xếp ngược nhau. Dùng A8 vì có đủ dự đoán ngoài fold bên trong, kết quả chỉ +0,00127 ở p2 và −0,00194 ở p3. Tại p3, đầu đọc sửa đúng 2,07% khối lượng cặp nhưng làm sai 2,27%. Đó là lý do chưa nên đầu tư vào chưng cất tuyến tính.

Cũng chưa thể quy lợi ích cho ngữ cảnh SMILES. Khi cả hai mạng đều có GP2, C8 chỉ hơn đối chứng dùng token nguyên tử +0,00068 và +0,00189; hai CI đều chứa 0. Mình cũng không đồng ý với lập luận rằng pooling cũ chắc chắn mất kích thước phân tử: nếu `a = sum/n` và `b = sum/√n`, thì `n = ||b||²/||a||²` khi a khác 0. Thêm tổng tường minh có thể giúp tối ưu, nhưng không chứng minh được mạng cũ thiếu thông tin ấy. [Giới hạn đếm của MPNN](https://proceedings.neurips.cc/paper/2020/hash/75877cb75154206c4e65e76b88a12712-Abstract.html) cũng không tự động áp dụng cho toàn bộ mạng có thêm chuỗi và đặc trưng vòng.

### Tox21 và quyết định tiếp theo

Điểm hữu ích nhất từ Gemini Neon cho Tox21 là quan hệ giữa 12 tác vụ. Phép đo ban đầu chuẩn hóa điểm trên cả lô rồi nhân ma trận tương quan, chưa giải hệ đa tác vụ. Mình đã giải lại theo [Bonilla và cộng sự](https://papers.neurips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf) với `K((x,t),(x′,u)) = K_mol(x,x′) Ω[t,u]`, chỉ trên 63.577 ô có nhãn. So với cùng GPD khớp độc lập, AUROC tăng +0,00639 và +0,00623. Nhưng khi ghép với `ft_joint_comp_TRcnn`, kết quả 0,78187 và 0,79205 vẫn thấp hơn RF ghép cùng mạng, 0,78578 và 0,79705. Vì vậy chưa thay mô hình Tox21.

Nếu cần một mạng Tox21 duy nhất, mình đề xuất thử phạt `||L⁻¹W||²` trên trọng số đầu ra, với `LLᵀ = Ω` và mỗi hàng W ứng với một tác vụ. Mình đã kiểm tra gradient trong `ContextTaskReadout`, chưa đo lợi ích sau fine-tune. Phải so với Ω bằng ma trận đơn vị và Ω bị hoán vị nhãn ở cùng mức điều chuẩn.

**Mình chọn KD8 + GP2 cho lần xác nhận hERG tiếp theo, không tuyên bố thắng leaderboard.** Hệ RF/2 + A8/4 + C8/4 vẫn đạt 0,85401 và 0,85392. Bản mới cần lưu đặc trưng của tập tham chiếu và trả điểm xếp hạng, không phải xác suất đã hiệu chuẩn. Nếu mục tiêu là một checkpoint thuần neural, hiện chưa có ứng viên thắng. Mình đã kiểm thử trên CPU, không mở lại nhãn test và không khởi chạy fine-tune GPU. Bước đáng làm là khóa cấu hình, dựng lại nền v5 trong cùng fold và dành dữ liệu chưa dùng cho xác nhận. Các khoảng tin cậy dùng 4.000 lượt bootstrap ghép cặp theo scaffold trên dự đoán cố định, không bao gồm biến thiên do huấn luyện lại hay chọn giữa nhiều cấu hình.
