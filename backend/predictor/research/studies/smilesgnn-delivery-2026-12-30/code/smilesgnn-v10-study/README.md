# SMILESGNN v10: prototype và bộ kiểm chứng

Bản nghiên cứu ngày 30/12/2026, sau G1/G2 v9. Cấu hình ưu tiên trên hERG là **KD8 + GP2**, gồm mạng đã chưng cất và bộ nhớ đồ thị có nghiệm ridge. Đây là một hệ lai có bộ tham chiếu, không phải một checkpoint neural mới. Nếu phải loại teacher RF cả lúc học, dùng **C8 + GP2** làm ứng viên riêng. Trên Tox21, giữ mạng hiện tại làm đối chứng; prior đầu ra có tương quan mới được kiểm thử tích hợp, chưa fine-tune.

## Đọc đầu tiên

| Câu hỏi | Tệp |
|---|---|
| Có nên theo tiếp kiến trúc nào? | `model-council-synthesis.md` |
| Phép thử nào có trước, phép nào là hậu kiểm? | `design.md` |
| G1, G2 của v9 thực sự cho kết quả gì? | `tables/v9_gates.csv`, 10 tương phản gốc trích từ hai pilot, không trộn hai lượt M |
| Kết quả nào dùng đúng đầu vào của mạng v7, không descriptor toàn phân tử? | `tables/memory_scores.csv`, `memory_contrasts.csv`, `memory_seeds.csv` |
| Nhánh nào đã có giao diện cho từng phân tử? | `v10_memory.py`: `GraphMemory.fit`, `predict`, `combine`, `score_batch` |
| Học đầu đọc trên những cặp bị xếp trái ngược có chuyển được lợi ích không? | `tables/transfer_scores.csv`, `transfer_contrasts.csv` |
| Cổng theo độ tương đồng có thắng trộn đều không? | `tables/mechanism_herg_contrasts.csv` và `mechanism_tox21_contrasts.csv` |
| ICM thật hay trộn sau dự đoán? | `mechanism.py`, `tables/mechanism_tox21_scores.csv`, `mechanism_tox21_solves.csv` |
| Làm sao kiểm tra các số mà không có máy nghiên cứu? | `check_tables.py`, chỉ cần NumPy và pandas |

Trong các cặp số, thứ tự luôn là p2 / p3, không phải train / test. P2 và p3 dùng lại các phân tử train. Mọi phép đo mới trong gói này dùng nhãn train, không chọn bằng nhãn validation, frozen test, external hoặc ClinTox. Mã cũ, checkpoint, cache và dữ liệu phân tử không có trong ZIP. Các báo cáo thành viên dùng phương pháp khác nhau; ưu tiên các bảng kiểm chứng và bản tổng hợp cho quyết định.

## Kết quả đối chứng

| hERG: score bằng trung bình xác suất ba seed của nhánh neural trước khi trộn | AUROC p2 / p3 | AP p2 / p3 |
|---|---:|---:|
| C8, P1d học nhãn cứng | 0,83844 / 0,83943 | 0,84432 / 0,84367 |
| KD8, P1d chưng cất | 0,84537 / 0,84725 | 0,85089 / 0,85034 |
| GP2, chỉ đồ thị | 0,84118 / 0,84116 | 0,84490 / 0,84258 |
| C8 + GP2 | 0,84979 / 0,85033 | 0,85507 / 0,85374 |
| **KD8 + GP2** | **0,85111 / 0,85226** | **0,85725 / 0,85561** |
| KD8 + GPD, cần descriptor | 0,85318 / 0,85424 | 0,85906 / 0,85753 |
| RF_cv/2 + A8/4 + C8/4, sáu lần forward neural | 0,85401 / 0,85392 | 0,86208 / 0,85890 |
| (GPD + C8 + RF_cv)/3, cần descriptor và RF | 0,85506 / 0,85567 | 0,86109 / 0,85975 |

C8 + GP2 không gọi RF và không dùng bảng 217 descriptor; KD8 + GP2 không gọi RF khi suy luận nhưng đã dùng tri thức teacher RF trong lúc học. Cả hai cần phân tích cấu trúc để có đầu vào v7 và cần lưu bộ nhớ tham chiếu. Không đồng nhất “không dùng descriptor toàn phân tử” với “không có đặc trưng thủ công” hoặc “không dùng RDKit để tiền xử lý”.

Chỉ tính **một seed neural + cùng GP2**, rồi trung bình AUROC của từng seed thay vì gộp dự đoán, KD8 riêng đạt 0,83768 / 0,83921 và KD8 + GP2 đạt 0,84891 / 0,85001. Cột `mean_seed_auroc` khác `auroc` trong `memory_scores.csv`. Chênh lệch giữa hai cột không phải tác dụng của một kiến trúc mới.

| Tox21: macro qua 12 task rồi trung bình fold | AUROC p2 / p3 | AP p2 / p3 |
|---|---:|---:|
| `ft_joint_comp_TRcnn`, viết tắt comp | 0,77736 / 0,78621 | 0,27718 / 0,29540 |
| Cùng GPD, cân bằng lớp, kernel độc lập | 0,74948 / 0,76259 | 0,26508 / 0,28601 |
| GPD với ICM, cùng trọng số và mask | 0,75587 / 0,76882 | 0,27360 / 0,29189 |
| 0,65 comp + 0,35 GPD-ICM | 0,78187 / 0,79205 | 0,29496 / 0,31464 |
| 0,5 comp + 0,5 RF_cv | 0,78578 / 0,79705 | 0,29902 / 0,31839 |

So sánh hai hệ cuối là so công thức hoàn chỉnh với trọng số khác nhau, không phải ablation cô lập riêng loại kernel. Kết quả ST và ICM có cùng bộ đầu vào, mask, trọng số và điều chuẩn mới cô lập được lợi ích của quan hệ giữa tác vụ. Mô hình ICM trực tiếp không thay được comp. Không gọi các điểm ngoài [0,1] là xác suất rủi ro.

## Kiểm tra nhanh

Từ thư mục cha của `smilesgnn-v10-study/`, ở máy bất kỳ đã cài NumPy và pandas:

```bash
python smilesgnn-v10-study/check_tables.py
```

Chương trình kiểm tra 770 dòng theo fold, 182 trung bình, 148 tương phản, từng seed, đẳng thức tăng/giảm AUROC theo cặp, 12 nghiệm ICM và sai số hai cách tính kernel. Đây là số hàng thống kê, không phải số mô hình độc lập. Để chạy lại phép đo, cần cấu trúc workspace và môi trường gốc ở mục sau.

## Tái lập trên máy nghiên cứu

Đặt thư mục này cạnh `smilesgnn-v6/`, `smilesgnn-v7/`, `smilesgnn-v8/`, `smilesgnn-v9-study/`, `v3-cases-run/` và `checkpoint-eval-2026-12-28/`. Mã gốc phải có kết quả các fold v8, teacher inner OOF, hai pilot v9 và pretrain `joint_s0`. Để bảo toàn snapshot, chạy trên một bản sao thư mục nghiên cứu mới: các script chỉ thay bảng tổng hợp trong thư mục v10.

```bash
PY=v3-cases-run/smilesgnn-v3-cases/.venv/bin/python
D=smilesgnn-v10-study
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$PY" -B "$D/test_math.py"
"$PY" -B "$D/smoke.py"
"$PY" -B "$D/kernel_audit.py" --dataset herg --threads 4
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -B "$D/kernel_audit.py" --dataset tox21 --threads 2
"$PY" -B "$D/transfer.py" --threads 4
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -B "$D/mechanism.py" --dataset herg --threads 2
"$PY" -B "$D/mechanism.py" --dataset tox21 --threads 4
"$PY" -B "$D/validate_memory.py"
"$PY" -B "$D/check_precision.py"
"$PY" -B "$D/check_tables.py"
```

Môi trường đã dùng: Python 3.13, NumPy 2.5.5, SciPy 1.18.1, pandas 2.3.3, scikit-learn 1.7.2, RDKit 2025.09.6, PyTorch 2.11.0, PyG 2.7.0, threadpoolctl 3.8.0. Không dùng `python -O` vì các kiểm tra tính toàn vẹn cần assertion. Chạy tuần tự nếu RAM hạn chế; một ma trận 9.411 × 9.411 float64 đã chiếm khoảng 708 MB và có nhiều bản tạm. Không chạy training GPU, không lưu checkpoint mới. Các số của mạng đến từ dự đoán ngoài fold đã lưu; smoke test chỉ kiểm tra giao diện, không chấm một mạng chưa fine-tune.

Nguồn số là CSV train và hash của v7/v8, `analysis_meta.npz`, `runs/{p2,p3}/pred/`, `runs/{p2,p3}/teachers/`, `smilesgnn-v9-study/pilot/{ae1f437dd65f8207,f5cc202abce64832}/`. Nhánh D lấy descriptor của parent từ cache cấu trúc v3. Mã kiểm tra thứ tự theo SMILES, parent và scaffold rời nhau giữa các fold. Trong phép đo hERG có 9.411 hàng, 4.683 dương, 2.804 scaffold. Tox21 có 6.258 hàng, 63.577 ô quan sát trên 75.096 ô, 4.499 nhãn dương, 441 scaffold. Một hàng Tox21 thiếu parent được gán giá trị trung vị của thang hạng chỉ trong D, không bị loại khỏi đánh giá.

## Mô hình hERG và giao diện suy luận

Kiến trúc có nhánh **mạng tham số** và nhánh **bộ nhớ không tham số**. Cả hai cùng dùng đồ thị v7. Nhánh mạng nhận thêm chuỗi SMILES theo ánh xạ token–nguyên tử. Nhánh bộ nhớ không đọc token. Không huấn luyện lại CNN hay lấy thông tin từ những phân tử khác trong batch cần chấm.

```text
x = (SMILES, nodes, edges)
p_N(x) = mean_seed sigmoid(P1d_seed(x))
G(x) = log1p(histogram nhãn nút sau 0, 1, 2 lần tinh chỉnh)
P(x) = log1p(histogram (loại i, loại j, min(khoảng cách, 20)))
T(u,v) = dot(u,v) / (norm2(u) + norm2(v) - dot(u,v))
H(x,z) = T(G(x),G(z)) + T(P(x),P(z))
alpha = solve(H_train + 2 I, y_train - mean_train)
m(x) = mean_train + H(x,train) alpha
score(x) = (p_N(x) + m(x))/2
```

`norm2` là bình phương chuẩn; nếu mẫu số bằng 0 thì đặt T bằng 0. Kết quả [Tripp và cộng sự](https://papers.neurips.cc/paper_files/paper/2023/file/6a69d44b3386e50c06f7107ef4f29302-Paper-Conference.pdf) hỗ trợ tính nửa xác định dương của Tanimoto dạng tích vô hướng. Quy ước vector rỗng thêm hàng và cột bằng 0, vẫn nửa xác định dương. Vì H là tổng hai kernel nửa xác định dương nên H + 2I xác định dương. Đây cũng là ridge λ = 1 áp lên H/2. Nghiệm được tính bằng Cholesky, không lấy nghịch đảo tường minh.

G dùng cả 10 thuộc tính nút và loại/hướng cạnh, hai vòng 1-WL, không phải thuật toán 2-WL. P dùng các cột 0,2,3,4,5,6,7 của nút, cặp không thứ tự, bỏ cặp khác thành phần liên thông. Khoảng cách theo đường đi ngắn nhất 2D, không phải khoảng cách 3D. Các tham chiếu phương pháp gồm [Shervashidze và cộng sự](https://jmlr.csail.mit.edu/papers/v12/shervashidze11a.html) và [Borgwardt và Kriegel](https://ethz.ch/content/dam/ethz/special-interest/bsse/borgwardt-lab/documents/papers/BorKri05.pdf). Đây là cách áp dụng trên dữ liệu hiện có, không tuyên bố phát minh mới về graph kernel.

```python
# Bên trong workspace có v10_memory.py trên sys.path.
# train_graphs: iterator của (nodes, edges, n) dưới dạng NumPy theo đúng quy ước v7.
# train_labels: các nhãn hERG của cùng tập fit, không bao gồm hàng sẽ được chấm.
from v10_memory import GraphMemory
memory = GraphMemory.fit(train_graphs, train_labels)
score = memory.score_batch(batch_v7, [model.eval() for model in fitted_P1d])
# Hoặc khi đã có điểm mạng: memory.combine(query_graphs, mean_seed_probs).
```

Trong CV, định danh tuple trên tất cả đồ thị là phép đổi tên tọa độ bảo toàn đẳng thức; không lọc tần số hay khớp từ vựng theo nhãn. `validate_memory.py` còn fit toàn bộ từ điển đúng outer-train p2 fold 0, rồi so với 1.885 dự đoán holdout và một truy vấn đơn. Các kiểu chưa gặp vẫn góp vào chuẩn của truy vấn nhưng không vào tích vô hướng. `check_precision.py` so hai mã độc lập trên mọi entry của ma trận và toàn bộ 10 fold. Chênh lệch lớn nhất ở điểm thô là 2,27e-14. Mỗi phân hoạch chỉ thay quan hệ đồng hạng của một cặp cùng lớp, nên AUROC không đổi còn AP riêng GP2 chênh dưới 6,2e-8 khi trung bình fold. Tệp `precision.csv` lưu kiểm tra này trước khi làm tròn.

Việc khớp đầy đủ dùng bộ nhớ bậc hai và giải hệ đặc bậc ba theo số mẫu. Khi triển khai cần lưu alpha, từ điển và đặc trưng thưa của tập tham chiếu; một truy vấn phải so với các tham chiếu này. Không phát hành bộ nhớ đã fit hay dữ liệu train. Nếu có ràng buộc riêng tư cấm lưu đại diện từng phân tử, bản này không đáp ứng. Không nén landmark hoặc đổi thang điểm mà không đánh giá lại.

## Các thí nghiệm bổ sung

### Phần bổ sung của descriptor

D là RBF trên mid-CDF của 217 cột, tính từ outer-train. Dùng mẫu số 2 lần tổng phương sai của các cột hạng trên tập fit. GP2 và GP3 dùng G+P lần lượt với đường chéo 2I và 3I; GPD dùng G+P+D với 3I. `GPD_raw` thay pipeline descriptor parent bằng pipeline tính trên SMILES gốc. `GPD4` tăng đường chéo thành 4I để đối chứng khi thêm kernel thứ tư từ encoder `joint_s0` độ rộng 576. `KD8_delta` cộng đúng GPD − GP3, không lấy hiệu hai phiên bản có mức điều chuẩn khác nhau.

Trên hERG, GPD − GP3 đạt +0,00902 / +0,00900 nhưng KD8_delta − KD8 chỉ +0,00129 / +0,00127. Do đó không đồng nhất đóng góp biên cho kernel với phần bù tối ưu cho mạng. Cách dùng nhiều kernel có tiền lệ ở [MultiDK](https://pubmed.ncbi.nlm.nih.gov/28328209/), nhưng kết quả về hERG ở đây đến từ các fold dự án.

### Chuyển giao trên cặp

`transfer.py` dùng A8 vì v8 có đủ teacher inner-OOF của A8, không có bộ tương ứng của KD8. Mỗi outer train được chia thành đúng bốn phần scaffold bên trong. Cả hai điểm của một cặp phải do cùng bộ mô hình không thấy cặp đó dự đoán. Giữ các cặp khác nhãn mà A8 và GPD xếp ngược nhau. Đặt q = điểm GPD trừ A8. Với X là biểu diễn joint_s0 576 chiều, L là Laplacian của cặp đã chuẩn hóa trace bằng n, nghiệm b thỏa (XᵀLX + I)b = XᵀLq. Đầu ra là A8 + 0,5 Xb. X được chuẩn hóa, chặn tại ±5 và chia căn số chiều, chỉ fit thống kê trên outer-train.

Đây là một đầu đọc tuyến tính có nghiệm đóng theo dạng [RankRLS](https://link.springer.com/content/pdf/10.1007/s10994-008-5097-z.pdf), không phải tối ưu trực tiếp AUROC và không phải chặn trên của mọi student. Tên `ctx_pair`, `atom_pair`, `ctx_point`, `ctx_shuffle` lần lượt là cặp có ngữ cảnh, cặp chỉ token tâm, hồi quy từng điểm và hoán vị teacher rồi dựng lại cặp. Mỗi fold đều kiểm tra AUROC mới trừ AUROC cũ đúng bằng tín dụng sửa đúng trừ tín dụng làm sai, mỗi cặp hòa được 0,5. Có thể đối chiếu phương pháp teacher ngoài fold với [ReMoD-Mol](https://pmc.ncbi.nlm.nih.gov/articles/PMC13817540/).

### Cổng thích nghi và Tox21

`mechanism.py` phân biệt `batch` (thứ hạng hoặc chuẩn hóa nội holdout, không dùng nhãn nhưng phụ thuộc lô) và `raw` (từng phân tử). Cổng là 0,5 lần bình phương tương đồng lớn nhất tới train. `WL` dùng 2.048 bucket có thể va chạm để kiểm tra đề xuất của Gemini Neon; `GP` dùng các khóa chính xác G và P. `N` chỉ C8 trên hERG nhưng là `ft_joint_TRcnn` trên Tox21. C8 trong `tox21_scores.csv` lại là `dist_C_hard`, không gộp hai lần fit. `RF` trong các bảng là RF_cv chứ không phải RF_final.

Kernel MK = 0,45 Tanimoto(log-count) + 0,15 Tanimoto(MACCS) + 0,40 RBF trên phân vị Gauss của 217 descriptor. Dùng 500 phân vị và gamma = 1/434. Chạy lại ở float64; một số giá trị báo cáo ban đầu của thành viên ở float32 chênh khoảng 0,0002. Các bảng `mechanism` dùng trọng số mỗi lớp tổng bằng n quan sát chia 2, dịch nhãn 0,5. Đây không phải cấu hình `wGPD` dùng căn bậc hai tỷ số âm/dương trong `kernel_audit.py`.

Với 12 tác vụ, C tính tương quan Pearson từng cặp nhãn cùng quan sát trên outer-train, cắt phần âm, đường chéo bằng 1. Ω = (I + C)/2. Từng Ω được kiểm tra xác định dương, không giả định mọi ma trận tương quan ghép từ những hàng khác nhau đều hợp lệ. Xếp vector theo phân tử rồi tác vụ, P chọn các ô có nhãn. Giải:

```text
(P (K ⊗ Ω) Pᵀ + diag(1 / w_observed)) alpha = y_observed - 0.5
score(x) = 0.5 + k(x, train) B Ωᵀ   với B = reshape(Pᵀ alpha)
```

Chỉ hệ số ứng với ô thiếu mới là 0, không biến nhãn thiếu thành âm. `MK_post_batch` nhân các đầu ra đã chuẩn hóa với Ω sau khi dự đoán. Nó không phải nghiệm trên. Nền lý thuyết là [Bonilla, Chai và Williams](https://papers.neurips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf). Nhân toán tử bằng K @ B @ Ωᵀ trên ma trận mỏng, dùng Cholesky từng task làm tiền điều kiện cho CG; cả 12 nghiệm đạt sai số tương đối dưới 1e-8, 13–15 bước.

`output_prior` trong `v10_memory.py` là giả thuyết tiếp theo, không có điểm fine-tune mới. Với W có 12 hàng và L Lᵀ = Ω, phạt trung bình bình phương L⁻¹ W. So Ω thật với I và Ω hoán vị đồng thời hàng/cột, cùng hệ số, cùng loss có mask, cùng lịch, cùng seed. Không lấy độ tương quan toàn tập để phạt trong fold. Không gọi cải thiện của kernel là cải thiện của GNN.

## Tiêu chí quyết định

Mức tăng kỹ thuật đang dùng là tối thiểu 0,005 AUROC, ít nhất 4/5 fold hERG hoặc 2/3 fold Tox21 dương, mọi seed dương nếu có, CI ghép cặp loại 0, AP không giảm quá 0,01. Đây là quyết định thăm dò trên dự án, không phải chuẩn công bố. CI lấy 4.000 bootstrap chung theo cụm scaffold, seed 2718 + fold, bỏ lượt thiếu một lớp ở bất kỳ task nào. Còn 4.000 lượt trên hERG, 3.168 / 3.827 trên Tox21. Không coi p2 và p3 là các tập độc lập, không gộp 10 fold thành 10 lần xác nhận.

Đối chứng mạnh trong lần này là các hệ v8 cùng dữ liệu. Chưa refit stack v5 đầy đủ trong p2/p3 và chưa chấm trên nguồn chưa từng dùng. Nhiều tương phản đã được xem, không hiệu chỉnh chọn mô hình; xem [Cawley và Talbot](https://www.jmlr.org/papers/v11/cawley10a.html). Nếu cần xác nhận, khóa bộ nhớ, backbone, seed, phép gộp, đối chứng và endpoint trước khi xem tập độc lập.
