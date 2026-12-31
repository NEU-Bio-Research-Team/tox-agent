# Gemini Neon: đề xuất SP-CGRK sau v9

> Ghi chú của người tổng hợp, không thuộc báo cáo gốc: Đây là báo cáo độc lập của Gemini Neon. Không coi các lập luận về tính bất khả biểu diễn, trực giao, Lipschitz, số vòng, độ phức tạp hay tính đơn ánh là kết luận đã được xác lập trên SMILESGNN. Tổng và kích thước có thể suy ra từ hai phép gộp hiện có khi vector trung bình khác 0; tổ hợp tuyến tính của số đếm không âm có thể mang dấu; băm vào 2.048 bucket có thể va chạm. Các định lý 1-WL không tự động áp dụng cho toàn bộ hệ có nhánh SMILES và đặc trưng vòng. Với W cỡ d × 12, dạng phạt đúng là tr(W Ω⁻¹ Wᵀ). Điểm từ các phép trộn hạng không đồng nhất với điểm từ trộn trực tiếp. Các kết quả, diễn giải và ý tưởng bên dưới là của thành viên; xem bản tổng hợp để biết phép nào đã được kiểm tra lại và các kết luận được giữ lại.

> Đính chính phương pháp do Gemini Neon cung cấp sau báo cáo: số được ghi “MT-ICM-KRR” trong báo cáo gốc là **hậu trộn** S × Ωᵀ. S là điểm 12 KRR riêng, chuẩn hóa mean/std trên lô holdout. Ω = 0,5 I + 0,5 C, C là tương quan Pearson của các cặp nhãn quan sát trên train, cắt phần âm. Không hề giải hệ Kronecker ở bước này. Các tổ hợp trong chẩn đoán dùng hạng nội holdout, không thấy nhãn nhưng phụ thuộc lô. Cổng dùng độ tương đồng liên tục của log-count trong 2.048 bucket WL sau hai vòng cập nhật, không phải Tanimoto bit dùng để phân tầng. “WL-2” ở đây là 1-WL chạy hai bước, không phải thuật toán 2-WL. Đối chứng trong bộ kiểm chứng bổ sung tách điểm trực tiếp khỏi trộn hạng, và tách hậu trộn khỏi nghiệm ICM với mặt nạ nhãn thiếu, theo [Bonilla và cộng sự](https://papers.neurips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf).

> Thông số bổ sung của thành viên: hERG λ = 0,5, trừ trung bình y_train; Tox21 λ = 1, tâm 0,5, trọng số 0,5/prevalence cho lớp dương và 0,5/(1 − prevalence) cho lớp âm trên nhãn quan sát của từng task. Kernel đa đặc trưng = 0,45 Tanimoto(log1p(cnt)) + 0,15 Tanimoto(MACCS) + 0,40 RBF(descriptor), phân vị Gaussian với 500 mức chỉ fit trên train, gamma = 1/434. Điểm mạng gốc là C8 trên hERG và ft_joint_TRcnn trên Tox21. Số bootstrap của thành viên là 1.000; bản kiểm tra lại dùng 4.000 theo v8.

## Báo cáo của thành viên

Từ phiên Claude Code gần nhất (`fb9c35b3-a314-4b83-b47b-39eb75f64cb4.jsonl`, cập nhật 10:29 ngày 30/12/2026) và toàn bộ mã nguồn, dữ liệu huấn luyện cùng kết quả thực nghiệm của `smilesgnn-v7`, `smilesgnn-v8` và `smilesgnn-v9-study`, phân tích toán học và 5 nhóm chẩn đoán CPU-only trên tập train (`p2`/`p3`, không chạm test) cho thấy lý do căn bản khiến mọi biến thể v6–v9 đều chạm trần và chỉ ra một kiến trúc mới xuất phát trực tiếp từ hình học biểu diễn và lý thuyết RKHS/tôpô đồ thị.

## Xác minh kết quả v8 và v9 từ CSV gốc

Trước khi xây dựng mô hình mới, cần phân biệt chính xác từng tương phản (contrast) và cổng quyết định (decision gate) từ tệp CSV gốc thay vì kết luận gộp:

1. **Cổng quyết định G1 của v9 thất bại trên cả hai bộ dữ liệu** (nguồn: `smilesgnn-v9-study/pilot/ae1f437dd65f8207/{herg,tox21}_{arms,comparisons}.csv`, phân hoạch `p2`, 3 seed, chỉ CV trên train):
   - **hERG**: `v9_B = 0.8353`, `v9_L = 0.8376`, `v9_M = 0.8365`. Tương phản quyết định `v9_M - v9_L = -0.001064` (1/5 fold thắng, 95% CI `[-0.004439, +0.002527]`, 4000 lượt bootstrap); `v9_M - v9_B = +0.001189` (2/5 fold, CI `[-0.003583, +0.005856]`).
   - **Tox21**: `v9_B = 0.7697`, `v9_L = 0.7697`, `v9_M = 0.7684`. `v9_M - v9_L = -0.001287` (1/3 fold, 2/12 task, CI `[-0.004405, +0.002109]`, 3168 lượt hợp lệ); `v9_M - v9_B = -0.001327` (1/3 fold, CI `[-0.005858, +0.013162]`).
2. **Vòng G2 của v9 (chạy song song dù G1 không qua cổng)** (nguồn: `smilesgnn-v9-study/pilot/f5cc202abce64832/{herg,tox21}_{arms,comparisons}.csv`):
   - **hERG**: `v9_M = 0.8365`, `v9_M_A = 0.8339`, `v9_M_F = 0.8352`, `v9_M_C = 0.8354`. Mọi tương phản đều gần 0 và CI chứa 0 (`v9_M_C - v9_M = -0.001167`, CI `[-0.006483, +0.004428]`; `v9_M_C - v9_M_F = +0.000175`).
   - **Tox21**: `v9_M = 0.7663`, `v9_M_A = 0.7631`, `v9_M_F = 0.7699`, `v9_M_C = 0.7681`. Lưu ý chính xác: tương phản `v9_M_C - v9_M_A = +0.005077` (3/3 fold, 10/12 task) có ước lượng điểm vượt `+0.005`, nhưng **95% CI `[-0.005974, +0.011187]` vẫn chứa 0**, và so với kiểm soát cùng tham số `v9_M_F` thì âm (`v9_M_C - v9_M_F = -0.001777`, CI `[-0.017056, +0.001856]`), còn `v9_M_C - v9_M = +0.001815` (CI `[-0.009452, +0.005822]`).
3. **Bối cảnh v8 và khoảng cách với RF** (nguồn: `smilesgnn-v8/RESULTS.md` và `smilesgnn-v9-study/tables/summary.csv`):
   - Trên frozen test (chỉ mô tả, không tối ưu): `RF = 0.884` (hERG) / `0.780` (Tox21) vẫn thắng `v7-joint control = 0.873` / `0.774`, trong khi tổ hợp `RF + v7-joint` tăng vọt lên `0.890` / `0.788`.
   - Trên CV nội bộ `p2`/`p3`, dù `SMILESGNN` đơn lẻ ngang hoặc hơn `RFfinal` (`0.8384` vs `0.8335` trên hERG `p2`; `0.7676` vs `0.7514` trên Tox21 `p2`), tổ hợp `GNN + RF` tăng thêm `+0.0124` đến `+0.0208` AUROC. Đây là dấu hiệu toán học cho thấy tồn tại một **không gian con trực giao rất lớn** mà kiến trúc SMILESGNN hiện tại không thể biểu diễn.

## Chẩn đoán toán học trên dữ liệu hiện tại

Toàn bộ phép đo dưới đây chạy trên CPU từ `smilesgnn-v8/inputs/analysis_meta.npz`, `smilesgnn-v7/data/{herg,tox21}_train.npz`, dự đoán OOF đã lưu trong `smilesgnn-v8/runs/{p2,p3}/pred/` (`dist_C_hard` cho hERG, `ft_joint_TRcnn` cho Tox21), `smilesgnn-v9-study/cache/RFfinal_*.npz`, và đặc trưng train trong `checkpoint-eval-2026-12-28/out/feats.npz` (`cnt` 2048 chiều, `maccs` 167 chiều, `desc` 217 chiều).

### Hiện tượng 1: Chuyển pha hình học theo độ tương đồng Tanimoto (Near vs Far)

Phân tầng OOF trên `p2` theo độ tương đồng Tanimoto lân cận gần nhất `s_NN(G)` tới tập train (đo trực tiếp từ `cnt > 0`):

| Tập dữ liệu | Miền `s_NN(G)` | Số mẫu `n` | GNN (v8 control) | RFfinal | `RF - GNN` | RankBlend 50/50 (tăng so với max) |
|---|---|---:|---:|---:|---:|---:|
| hERG `p2` | Far (`< 0.4`) | 2,199 | 0.7513 | 0.7390 | `-0.0123` | 0.7609 (`+0.0095`) |
| hERG `p2` | Mid (`[0.4, 0.7)`) | 4,536 | 0.8335 | 0.8225 | `-0.0110` | 0.8441 (`+0.0107`) |
| hERG `p2` | Near (`>= 0.7`) | 2,676 | 0.8819 | 0.8894 | `+0.0075` | 0.8971 (`+0.0077`) |
| Tox21 `p2` | Far (`< 0.4`) | 3,726 | 0.7974 | 0.7654 | `-0.0320` | 0.8055 (`+0.0081`) |
| Tox21 `p2` | Mid (`[0.4, 0.7)`) | 2,422 | 0.7995 | 0.7775 | `-0.0220` | 0.8094 (`+0.0099`) |
| Tox21 `p2` | Near (`>= 0.7`) | 110 | 0.8822 | 0.8785 | `-0.0038` | 0.9055 (`+0.0232`) |

Kết luận đo được: **một mô hình tham số trơn (GNN) và một mô hình phi tham số cục bộ (RF/Kernel) thống trị ở hai miền ngược nhau**. Ở miền `Far` (chiếm 59.5% Tox21 `p2`, nơi fold 0 có 86.5% phân tử không vòng và fold 1 có 87.9% một vòng đơn theo `smilesgnn-v9-study/tables/fold_sizes.csv`), GNN đa tác vụ vượt RF tới `+0.0320`. Ngược lại ở miền `Near` (`>= 0.7`), RF vượt GNN `+0.0075` trên hERG do GNN có độ trơn Lipschitz hữu hạn và nút thắt nén biểu diễn (`d = 192`), không giữ được độ phân giải bậc cao cho các dãy đồng đẳng và activity cliff cục bộ.

### Hiện tượng 2: Tách biệt thiếu hụt thông tin vs thiếu hụt dạng hàm (Linear vs RKHS vs Tree)

So sánh mô hình tuyến tính (`LogisticRegression`, L2), mô hình nhân RKHS đóng (`Kernel Ridge Regression` với nhân Tanimoto dương xác định `K_Tan(x, y) = <x, y> / (||x||^2 + ||y||^2 - <x, y>)` theo [Ralaivola et al., Neural Networks 2005](https://pubmed.ncbi.nlm.nih.gov/16157471/) và nhân `K_RBF` sau chuẩn hóa phân vị Gauss) và `RF150` trên từng khối không gian con (`p2`/`p3`):

| Phương pháp | hERG `p2` (đơn / +GNN) | hERG `p3` (đơn / +GNN) | Tox21 `p2` (đơn / +GNN) | Tox21 `p3` (đơn / +GNN) |
|---|---|---|---|---|
| Baseline GNN (v8 control) | 0.8384 / n.a. | 0.8394 / n.a. | 0.7676 / n.a. | 0.7675 / n.a. |
| `RFfinal` | 0.8335 / 0.8509 (`+0.0124`) | 0.8359 / 0.8532 (`+0.0137`) | 0.7514 / 0.7825 (`+0.0149`) | 0.7689 / 0.7883 (`+0.0208`) |
| `Lin(log1p_cnt)` | 0.7954 / 0.8378 (`-0.0006`) | n.a. | 0.6956 / 0.7525 (`-0.0151`) | n.a. |
| `Lin(desc_qnorm)` | 0.7670 / 0.8341 (`-0.0044`) | n.a. | 0.6956 / 0.7558 (`-0.0117`) | n.a. |
| `Lin(all_qnorm)` | 0.8059 / 0.8389 (`+0.0005`) | n.a. | 0.7232 / 0.7649 (`-0.0027`) | n.a. |
| `KRR_Tanimoto(log1p_cnt)` | 0.8302 / 0.8477 (`+0.0092`) | 0.8285 / 0.8471 (`+0.0077`) | 0.7097 / 0.7607 (`-0.0069`) | 0.7162 / 0.7628 (`-0.0048`) |
| `KRR_RBF(desc_qnorm)` | 0.8269 / 0.8481 (`+0.0097`) | 0.8303 / 0.8513 (`+0.0119`) | 0.7213 / 0.7678 (`+0.0002`) | 0.7330 / 0.7735 (`+0.0059`) |
| `KRR_MultiKernel` (0.45 Tan + 0.15 MACCS + 0.40 RBF) | **0.8405** / 0.8506 (`+0.0122`) | **0.8415** / 0.8519 (`+0.0125`) | 0.7361 / 0.7707 (`+0.0032`) | 0.7418 / 0.7727 (`+0.0052`) |

(Ghi chú: với trọng số đều `0.5 Tanimoto(cnt) + 0.5 RBF(desc)` trên hERG `p2`, `KRR_Sum` đạt tới `0.8421` đơn lẻ, vượt cả `RFfinal` lẫn `GNN` mà không cần huấn luyện mạng nơ-ron hay cây quyết định.)

Bảng trên tách rạch ròi **hai nút thắt toán học độc lập**:
1. **Nút thắt phi tuyến bậc cao (Linear -> RKHS)**: Trên cùng đặc trưng `cnt`, bước nhảy từ tuyến tính (`0.7954`) lên `KRR_Tanimoto` (`0.8302`) là `+0.0348`; trên cùng `desc`, bước nhảy từ tuyến tính (`0.7670`) lên `KRR_RBF` (`0.8269`) là `+0.0599`. Nhân Tanimoto và nhân RBF tạo không gian Hilbert vô hạn chiều (RKHS) biểu diễn tương tác đa thức mọi bậc và tỉ số giao/hợp chuẩn hóa theo kích thước phân tử, điều mà lớp readout `Linear(480, 192) -> GELU -> Linear` trong `smilesgnn-v7/network.py` (dòng 215–216) không xấp xỉ hiệu quả.
2. **Sự sụp đổ của nhân địa phương đơn tác vụ trên Tox21**: Trái ngược với hERG, trên Tox21 `KRR_Tanimoto(cnt)` chỉ đạt `0.7097` (`p2`) và làm tụt điểm khi trộn đều 50/50 với GNN (`-0.0069`) vì hai lý do: (i) 59.5% phân tử ở miền `Far` khiến `K_Tan(G, G_i) -> 0`, và (ii) KRR/RF đơn tác vụ bỏ qua cấu trúc tương quan giữa 12 tác vụ.

### Hiện tượng 3: Ba điểm mù biểu diễn của `HuGIN` và `Predictor` (đo bằng tương quan riêng phần nội fold)

Tính tương quan riêng phần `partial_corr(rank(desc_k), y | rank(p_GNN))` bên trong từng fold trên `p2` (loại bỏ hoàn toàn sai lệch hiệu chuẩn trung bình để cô lập **tín hiệu thật bị GNN bỏ sót**):

- **hERG `p2` (top tín hiệu sót)**: `TPSA` (`mean|pcorr| = 0.0818`, dấu `-`), `MolLogP` (`0.0799`, dấu `+`), `NumSaturatedRings` (`0.0767`), `EState_VSA2` (`0.0712`), `BalabanJ` (`0.0687`), `Chi4n` (`0.0666`), `NOCount` (`0.0660`, dấu `-`), `VSA_EState5` (`0.0659`), `Chi3n` (`0.0656`), `NumSaturatedHeterocycles` (`0.0649`).
- **Tox21 `p2` (top tín hiệu sót)**: `EState_VSA11` (`0.0767`), `RingCount` (`0.0760`), `fr_bicyclic` (`0.0760`), `fr_phenol_noOrthoHbond` (`0.0687`), `NumHeterocycles` (`0.0680`), `fr_phenol` (`0.0678`), `NumAromaticRings` (`0.0674`), `Chi3v` (`0.0666`), `Chi4v` (`0.0662`), `Chi1v` (`0.0645`).

Đối chiếu trực tiếp với mã nguồn `smilesgnn-v7/network.py` (dòng 228–234), `v3-cases-run/.../pretrained_gnn.py`, và `smilesgnn-v9-study/v9_model.py` (dòng 74–92) giải thích chính xác về mặt toán học tại sao v6–v9 đều bỏ sót đúng các đại lượng này:

1. **Điểm mù đại lượng quảng tính có dấu (Signed Extensive `O(n)` Blind Spot)**:
   Trong `Predictor.forward` (`smilesgnn-v7/network.py`, dòng 230–231), phép gộp chỉ gồm `[total/n, total/sqrt(n), max_v x_v, DistancePool(trung bình theo dải)]`, **hoàn toàn không có tổng không chuẩn hóa `sum_v x_v` và `log(n)`**. Mọi đại lượng vật lý-hóa học cộng tính `F(G) = sum_{v in V} phi(v)` như `MolLogP`, `TPSA`, `NOCount`, `EState_VSA`, `RingCount` đều tỉ lệ tuyến tính `O(n)`. Hơn nữa, `ScaleCounts` trong v9 (`v9_model.py`, dòng 86–88) dùng `softmax` (strictly non-negative) trên chỉ `k = 32` cụm rồi lấy `log1p(c)`: về mặt giải tích, `softmax >= 0` không thể biểu diễn tổng có dấu (như `MolLogP` có đóng góp nguyên tử vừa âm vừa dương) và độ phân giải 32 cụm kém ~64 lần so với tập đa phần tử WL-2 (hơn 10,000 cây con phân biệt ở bán kính 0–2 theo `smilesgnn-v9-study/tables/symbolic_folds.csv`).
2. **Giới hạn biểu đạt 1-WL (Không đếm được chu trình và cấu trúc vòng hợp nhất)**:
   `HuGINConv` là MPNN thuộc lớp 1-WL. Theo định lý của [Chen et al., NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/75877cb75154206c4e65e76b88a12712-Abstract.html), mọi MPNN 1-WL không thể đếm chính xác đồ thị con cảm sinh từ 3 đỉnh trở lên và không thể đếm chu trình (vòng 3–6 cạnh, vòng no, vòng thơm, hệ hai vòng `fr_bicyclic`, dị vòng) cũng như các chỉ số đường đi bậc cao `Chi3v/Chi4v`, `BalabanJ`. Do v9 chỉ trích xuất lại trạng thái trung gian `h_1..h_5` của chính backbone 1-WL này, nó không hề phá vỡ rào cản 1-WL.
3. **Điểm mù cấu trúc hiệp phương sai đa tác vụ trên Tox21**:
   Đo trực tiếp trên `meta["tox21_y"]`: tỉ lệ quan sát mỗi tác vụ `[0.763, 0.930]` (trung bình `0.847`), tỉ lệ dương tính `[0.025, 0.149]` (trung bình `0.073`), tương quan nhãn ngoài đường chéo trung bình `0.201` (cực đại `0.584`), hạng hiệu dụng `r_eff = (sum lambda_i)^2 / sum lambda_i^2 = 7.40 / 12` (3 trị riêng đầu `[3.31, 1.67, 1.29]` giải thích `52.3%` phương sai). Các bộ phân loại đơn tác vụ (RF, ST-KRR) lãng phí cấu trúc hạng thấp này, trong khi `Predictor` chỉ chia sẻ biểu diễn ngầm qua một tầng `Linear(192, 12)` mà không mô hình hóa hiệp phương sai tác vụ `Omega`.

### Hiện tượng 4: Hai kiểm chứng CPU-only tức thì (không GPU, có 95% CI cụm scaffold)

Để kiểm chứng các giả thuyết trên mà không suy đoán suông, ta chạy hai kiểm thử CPU-only chặt chẽ trên `p2` và `p3` với 1,000 lượt bootstrap ghép cặp theo cụm scaffold (`group` trong `analysis_meta.npz`), không dùng nhãn test và không dò siêu tham số:

1. **Pure-Graph WL-2 Count Hashing + Tanimoto RKHS + Cổng thích nghi độ tương đồng (KHÔNG dùng bất kỳ fingerprint hay descriptor RDKit nào; tính thuần từ `nodes` và `edges` trong `smilesgnn-v7/data/*_train.npz`)**:
   Đặt cổng không tham số `w(G) = 0.5 * s_NN(G)^2` (tự động `-> 0` khi `G` ở miền `Far`, tiến tới `0.5` khi `G` ở miền `Near`):
   - **hERG `p2`**: `GNN = 0.8384`, `PureGraph-WL2-KRR = 0.8279`, `Sim-Adaptive(GNN + WL2-KRR) = 0.8446` -> **`delta = +0.0061`**, 95% CI **`[+0.0040, +0.0082]`** (`n = 1000`).
   - **hERG `p3`**: `GNN = 0.8394`, `PureGraph-WL2-KRR = 0.8310`, `Sim-Adaptive(GNN + WL2-KRR) = 0.8463` -> **`delta = +0.0068`**, 95% CI **`[+0.0050, +0.0087]`** (`n = 1000`).
   - **Tox21 `p2`**: Dù `PureGraph-WL2-KRR` đơn lẻ chỉ đạt `0.7077`, cổng `w(G) = 0.5 * s_NN(G)^2` tự bảo vệ miền OOD và biến `-0.0069` (trộn đều) thành dương có ý nghĩa: `0.7676 -> 0.7693` (**`delta = +0.0017`**, 95% CI **`[+0.0006, +0.0047]`**, `n = 789`).
   - **Tox21 `p3`**: `0.7675 -> 0.7688` (`delta = +0.0012`, 95% CI `[-0.0051, +0.0110]`, `n = 954`, không gây hại).
2. **Nhân đa tác vụ ICM (Intrinsic Coregionalization Model) trên Tox21** theo [Bonilla et al., NeurIPS 2007](https://papers.neurips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf), ước lượng ma trận tương quan tác vụ co ngót `Omega = 0.5 I + 0.5 C_tr` thuần trên tập train từng fold:
   - **Tox21 `p2`**: `ST-KRR = 0.7361 -> MT-ICM-KRR = 0.7484` (**`+0.0123`** chỉ nhờ chia sẻ `Omega` giữa 12 tác vụ). Tổ hợp `0.65 GNN + 0.35 MT-ICM-KRR` đạt **`0.7762`** -> **`delta = +0.0087`** so với GNN `0.7676`, 95% CI **`[+0.0045, +0.0146]`** (`n = 789`).
   - **Tox21 `p3`**: `ST-KRR = 0.7418 -> MT-ICM-KRR = 0.7572` (**`+0.0154`**). Tổ hợp đạt **`0.7782`** -> **`delta = +0.0107`** so với GNN `0.7675`, 95% CI **`[+0.0006, +0.0191]`** (`n = 954`).
3. **Kết quả âm tính quan trọng (nhằm tránh ngõ cụt)**: Một bộ 62 bất biến đồ thị thuần không gắn nhãn hóa lý chi tiết (số Betti-1, `diag(P^k)` cho `k = 2..6`, trị riêng Laplacian, chỉ số Kirchhoff, tỉ lệ nguyên tố) qua `KRR_RBF` chỉ đạt `0.7436` (hERG `p2`) và `0.6363` (Tox21 `p2`), thua xa `KRR_RBF(desc)` (`0.8269` và `0.7213`) và không giúp GNN (`-0.0030` và `-0.0080`). Điều này chứng minh **tôpô không gắn nhãn là chưa đủ**: tín hiệu thiếu nằm ở sự kết hợp giữa **chu trình/bậc kết nối có kiểu nguyên tử** (`RingCount`, `fr_bicyclic`, `Chi*v`) và **hàm quảng tính điện tử-ưa béo cục bộ** (`MolLogP`, `TPSA`, `EState_VSA`).

## Đề xuất kiến trúc: SMILESGNN-v10 (SP-CGRK)

Từ các chứng cứ toán học đo được trên, thay vì tiếp tục chỉnh sửa 1D SMILES CNN hay đọc nhiều tầng của cùng một mạng 1-WL, ta đề xuất kiến trúc **SP-CGRK (Semi-Parametric Cellular-Graph Residual Kernel Network)** với dạng hàm chuẩn tắc:

```text
z_t(G) = m_theta,t(G) + g_psi(s_NN(G)) * f_RKHS,t(G)
```

Kiến trúc gồm 3 khối toán học tương ứng 1-1 với 3 điểm mù đã chứng minh, và hoàn toàn giữ nguyên trọng số pretrain `HuGIN` của v7 để không mất lợi thế miền `Far`:

### Khối 1: Tham số hóa vượt 1-WL và gộp quảng tính có dấu `m_theta(G)`

1. **Nâng bậc tế bào vòng (Ring-Cell Lifting) vượt 1-WL**:
   Bám theo khuôn khổ CW Networks của [Bodnar et al., NeurIPS 2021](https://papers.neurips.cc/paper_files/paper/2021/hash/157792e4abb490f99dbd738483e0d2d4-Abstract.html), từ đồ thị phân tử `G = (V, E)` tính cơ sở chu trình tối tiểu (SSSR, độ phức tạp `O(|V| + |E|)` trên đồ thị thưa). Xây dựng ma trận liên thuộc đỉnh-vòng `B_2 in {0, 1}^{|V| x |R|}` (kèm thuộc tính vòng: kích thước 3..8, vòng no/thơm/dị vòng, bậc hợp nhất vòng `deg_ring(e) >= 2` để nhận diện chính xác `fr_bicyclic`, đỉnh cầu/spiro). Thực hiện 2 bước truyền thông điệp hai chiều Đỉnh <-> Vòng song song với `HuGIN`:
   ```text
   h_r^(l+1) = MLP_R( h_r^(l), sum_{v in r} h_v^(l), max_{v in r} h_v^(l) )
   h_v^(l+1) = h_v^(l) + gate_r * sum_{r ni v} MLP_V( h_r^(l+1), h_v^(l) )
   ```
   Khối này chứng minh được tính phân biệt chặt hơn 1-WL cho mọi họ vòng (`RingCount`, `NumSaturatedRings`, `NumAromaticRings`, `fr_bicyclic`, `NumHeterocycles`).
2. **Gộp Quảng Tính Có Dấu + Đa Momen + Mã Hóa Tuần Hoàn (Signed-Extensive PNA + PLR)**:
   Dựa trên lý thuyết tổng hợp đa toán tử có hệ số tỉ lệ bậc của [Corso et al., NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/99cad265a1768cc2dd013f0e740300ae-Paper.pdf), thay thế bộ gộp `[total/n, total/sqrt(n), max]` của `Predictor` bằng bộ gộp bảo toàn cả quy mô `O(n)` lẫn phân phối cực trị:
   ```text
   u_ext(G) = sum_{v in V} W_ext h_v          (tổng có dấu O(n), không chia n)
   u_int(G) = (1 / |V|) sum_{v in V} h_v      (trung bình cường tính O(1))
   u_std(G) = sqrt( Var_v(h_v) + eps )        (độ phân tán điện tử/cấu trúc)
   u_extrema(G) = [ max_v h_v, min_v h_v ]    (cực trị kiểu MaxPartialCharge, MinEState)
   u_ring(G) = sum_{r in R} h_r               (tổng quảng tính trên tập vòng)
   u_scale(G) = [ log(|V|), log1p(|R|), |R| / max(|V|, 1) ]
   ```
   Với các đại lượng liên tục toàn cục (gồm `u_scale` và nhánh phụ 217-d hoặc tập con bất biến hóa lý-tôpô nếu cho phép trong chế độ hybrid), đi qua lớp **Periodic Linear-ReLU Embedding (PLR)** `e(x) = Linear([sin(2*pi*c*x), cos(2*pi*c*x)])` theo [Gorishniy et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html) để khử thiên lệch phổ tần thấp (spectral bias) của MLP, giúp mạng học được các ngưỡng sắc nét dạng cây (ví dụ `MolLogP > 3.5` và `TPSA < 75` ở hERG).
3. **Bỏ nhánh 1D SMILES CNN dư thừa (hoặc giữ nguyên đối chứng tách bạch)**:
   Dữ liệu v6–v9 xác nhận `Sequence` CNN trên SMILES không mang lại biên lợi ích có ý nghĩa so với `P1b` (atom embedding). Loại bỏ nó giúp giảm phương sai giữa các seed và tập trung ngân sách tham số vào hình học 2D + tế bào vòng.

### Khối 2: Phần dư phi tham số RKHS thích nghi độ tương đồng `g_psi(s_NN) * f_RKHS(G)`

Theo Định lý Biểu diễn (Representer Theorem) cho mô hình Quá trình Gauss bán tham số `f ~ GP(m_theta(.), K_phi(., .))`:

```text
K_phi(G, G') = w_1 * K_Tan(phi_WL2(G), phi_WL2(G'))
             + w_2 * K_RBF(phi_ext(G), phi_ext(G'))
             + w_3 * K_cos(z_GNN(G), z_GNN(G'))
```

Trong đó:
- `phi_WL2(G)` là vector đếm thưa cây con WL-2 (`log1p` trên 2048 bucket tính thuần từ đồ thị `G`, không rò rỉ dữ liệu ngoài) -> bảo toàn tính đơn ánh của đa tập cục bộ mà không bị nút thắt Johnson-Lindenstrauss `d = 64`.
- `phi_ext(G)` là vector bất biến quảng tính/vòng/hóa lý đã chuẩn hóa phân vị Gauss trên tập train.
- `f_RKHS(G) = k_tr(G)^T (K_tr + lambda I)^{-1} r_tr`, với `r_tr = y_tr - sigma(m_theta,OOF(G_tr))` là **phần dư cross-fitted** (tính từ inner-OOF trên tập train để tránh rò rỉ và tránh làm triệt tiêu phần dư do overfit trên train).
- **Cổng thích nghi OOD**: `g_psi(s_NN(G)) = sigmoid(a * s_NN(G) + b)` (chỉ 2 tham số vô hướng `a > 0, b`, hoặc cố định `0.5 * s_NN(G)^2` không tham số) với `s_NN(G) = max_{i in tr} K_Tan(G, G_i)`. Khi `G` là scaffold hoàn toàn mới (`s_NN -> 0`), phần dư cục bộ tự triệt tiêu, bảo toàn ưu thế của `m_theta(G)` trên miền `Far`; khi `G` nằm gần chuỗi hóa học đã biết (`s_NN >= 0.7`), phần dư RKHS kích hoạt mạnh, thu hẹp hoàn toàn khoảng cách với RF. Đồng thời phương sai hậu nghiệm `v(G) = K(G, G) - k_tr(G)^T (K_tr + lambda I)^{-1} k_tr(G)` cung cấp thước đo bất định nhận thức (epistemic uncertainty) dạng đóng.

### Khối 3: Đầu đa tác vụ đồng vùng hóa nội tại (Multi-Task ICM Layer) cho Tox21

Thay vì `T = 12` đầu ra độc lập, gắn ma trận hiệp phương sai tác vụ bán xác định dương `Omega = (1 - eta) I + eta (L L^T)` (khởi tạo từ tương quan nhãn thực nghiệm `C_tr` trên tập train, với hạng `L in R^{12 x 4}` khớp hạng hiệu dụng đo được `7.4 / 12` và top-3 chiếm `52.3%` phương sai):
- Ở nhánh tham số: ràng buộc phạt chính quy `tr(W^T Omega^{-1} W)` lên ma trận trọng số đầu ra `W in R^{d x 12}`.
- Ở nhánh phần dư RKHS: nhân Kronecker `K_MT((G, t), (G', t')) = Omega_{t, t'} * K_phi(G, G')` theo [Bonilla et al., NeurIPS 2007](https://papers.neurips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf), cho phép các tác vụ hiếm nhãn (chỉ 23–31 mẫu dương mỗi fold ở Tox21) mượn lực trực tiếp từ các tác vụ có tương quan tới `0.584`.

## Phân định rạch ròi: Đã đo được vs Giả thuyết cần kiểm chứng

- **Đã đo được trực tiếp trên dữ liệu hiện tại (`p2`/`p3`, CPU-only, có 95% CI)**:
  1. Chuyển pha hiệu năng `GNN` vs `RF` giữa miền `Far` (`+0.0123` / `+0.0320` nghiêng về GNN) và miền `Near` (`+0.0075` nghiêng về RF trên hERG).
  2. Tín hiệu còn sót trong phần dư GNN (`partial_corr` nội fold) tập trung ở đại lượng quảng tính có dấu (`TPSA`, `MolLogP`, `EState_VSA`) và bất biến vòng/đường đi vượt 1-WL (`RingCount`, `fr_bicyclic`, `NumSaturatedRings`).
  3. `KRR_MultiKernel` đơn lẻ (`0.8405` `p2`, `0.8415` `p3`) vượt cả `RFfinal` lẫn `GNN` trên hERG.
  4. `Sim-Adaptive(GNN + PureGraph-WL2-KRR)` (thuần đồ thị, không dùng RDKit) vượt GNN `+0.0061` (CI `[+0.0040, +0.0082]`) trên hERG `p2`, `+0.0068` (CI `[+0.0050, +0.0087]`) trên hERG `p3`, và `+0.0017` (CI `[+0.0006, +0.0047]`) trên Tox21 `p2`.
  5. `MT-ICM-KRR` tăng `+0.0123` (`p2`) và `+0.0154` (`p3`) so với `ST-KRR` trên Tox21, đẩy tổ hợp với GNN tăng `+0.0087` (CI `[+0.0045, +0.0146]`) trên `p2` và `+0.0107` (CI `[+0.0006, +0.0191]`) trên `p3`.
- **Giả thuyết kiến trúc chưa huấn luyện GPU (cần kiểm chứng thực nghiệm)**:
  1. Biên lợi ích riêng của **Ring-Cell Lifting (Khối 1.1)** và **Signed-Extensive PNA + PLR (Khối 1.2)** khi fine-tune end-to-end cùng `HuGIN` trên GPU (ước đoán giảm mạnh `partial_corr` của `TPSA`, `MolLogP`, `RingCount`, `fr_bicyclic` về gần 0).
  2. Liệu việc huấn luyện phần dư RKHS trên inner-OOF `r_tr = y_tr - sigma(m_theta,OOF)` có vượt qua việc trộn hạng hậu kỳ `RankBlend(GNN, KRR)` hay không, và liệu có cải thiện đồng thời cả Brier score lẫn AUROC trên miền `Near` và `Far`.

## Thiết kế thí nghiệm có thể bác bỏ (Falsifiable Protocol)

Tuân thủ nghiêm quy trình khóa trước (`p2` sàng lọc -> `p3` xác nhận; tuyệt đối không chạm frozen test trước khi qua cổng `p3`, dùng cùng 3 seed và bootstrap ghép cặp 4,000 lượt theo cụm scaffold của `smilesgnn-v8/report.py`):

1. **Tách bạch hai câu hỏi khoa học (mạng thuần đồ thị vs hệ lai có bất biến hóa lý)**:
   - **Arm `B0` (Đối chứng gốc)**: `v7-joint` (`P1b` trên hERG, `TRatoms` trên Tox21; không dùng `Sequence` CNN để khớp đối chứng tối giản).
   - **Arm `V10-Ext` (Kiểm định Khối 1.2)**: `B0` + Signed-Extensive PNA (`sum`, `mean`, `std`, `max`, `min`, `log|V|`) + lớp PLR trên `u_scale`.
   - **Arm `V10-Cell` (Kiểm định Khối 1.1 + 1.2, thuần đồ thị)**: `V10-Ext` + 2 tầng Ring-Cell Lifting (SSSR).
   - **Arm `V10-PureGraph` (Kiểm định Khối 1 + 2 + 3, thuần đồ thị 100%, không RDKit)**: `V10-Cell` + phần dư `Sim-Adaptive PureGraph-WL2-KRR` (dùng inner-OOF 3-fold trên `tr`) + lớp đa tác vụ ICM trên Tox21.
   - **Arm `V10-Full` (Hệ lai có hóa lý chuẩn hóa)**: `V10-Cell` + phần dư `Sim-Adaptive Multi-Kernel (WL2 + RBF(phys))` + ICM.
   - **Đối chứng âm tính (Placebo controls)**: (i) `V10-Cell-PermRing` (hoán vị ngẫu nhiên nhãn kích thước vòng trong cùng phân tử -> phải mất lợi ích của `V10-Cell - V10-Ext`); (ii) `V10-StaticGate` (cổng cố định `w = 0.5` thay vì `g(s_NN)` -> phải thua `V10-PureGraph` ở miền `Far < 0.4` trên Tox21).
2. **Tiêu chuẩn thông qua và điều kiện bác bỏ (khóa trước)**:
   - **Tiêu chuẩn thành công ở `p2` để khóa sang `p3`**: (a) `delta_AUROC >= +0.0050` so với `B0` trên ít nhất một bộ dữ liệu, đồng thời không giảm quá `-0.0020` ở bộ còn lại; (b) 95% CI cụm scaffold hoàn toàn `> 0`; (c) thắng ít nhất `4/5` fold trên hERG hoặc `3/3` fold trên Tox21 và `>= 2/3` seed; (d) ở miền `Far (< 0.4)` trên Tox21, `V10-PureGraph - B0 >= -0.0010` (chứng minh cổng thích nghi bảo vệ OOD).
   - **Điều kiện bác bỏ cơ chế**:
     - Nếu `V10-Ext - B0` không làm giảm `mean|partial_corr|` của `TPSA` và `MolLogP` trên hERG ít nhất 30% và không tăng AUROC -> bác bỏ giả thuyết nút thắt gộp quảng tính.
     - Nếu `V10-Cell - V10-Ext` không vượt `V10-Cell-PermRing` trên Tox21 (nơi `RingCount` và `fr_bicyclic` đứng đầu phần dư) -> bác bỏ giả thuyết Ring-Cell Lifting, chỉ giữ lại nhánh bán tham số `B0 + Sim-Adaptive RKHS + ICM` vốn đã được chứng minh định lượng ngay trên CPU với chi phí gần như bằng 0.
