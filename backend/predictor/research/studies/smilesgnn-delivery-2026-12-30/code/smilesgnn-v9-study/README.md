# SMILESGNN v9: prototype và bộ kiểm chứng

Đọc `smilesgnn-v9.md` để xem kết luận và cơ sở học thuật. Thư mục này độc lập với mã v6–v8: chỉ đọc các đầu vào cũ, ghi kết quả vào bên trong `smilesgnn-v9-study/`. Đây không phải một bản phát hành model đã huấn luyện.

## Dùng ngay

17 bảng CSV ở `tables/` chỉ chứa thống kê tổng hợp. Có thể kiểm tra tính nhất quán ở máy khác bằng Python có NumPy và pandas, không cần dữ liệu phân tử hay trọng số:

~~~bash
python smilesgnn-v9-study/check_tables.py
~~~

Kiểm tra gồm 18 vị trí trong bảng cuối phiên, 290 dòng lịch sử sau hợp nhất, 116 dòng chỉ số CV, 82 hiệu số ghép cặp và các đẳng thức phân rã theo cặp. Số dòng không phải số mô hình độc lập. Kiểm tra các bảng không thay thế bước tái tạo từ dữ liệu gốc.

## Cấu trúc trên máy nghiên cứu

Để chạy lại phép đo hoặc prototype, giải nén thư mục này bên cạnh `smilesgnn-v6/`, `smilesgnn-v7/`, `smilesgnn-v8/`, `v3-cases-run/`, `checkpoint-eval-2026-12-28/` và `master-discrimination-2026-12-29/`. Dùng thư mục cha làm working directory. Dữ liệu thô, file hội thoại, trọng số, cache từng phân tử, thư viện v3–v8 và môi trường Python không nằm trong ZIP.

Môi trường kiểm tra: Python 3.13.18, torch 2.11.0+cu130, torch-geometric 2.7.0, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.7.2, RDKit 2025.09.6. Các phép tính mới và smoke test dùng CPU. Các lần chạy không chỉ định `--run` không khởi động fine-tune đầy đủ.

~~~bash
PY=v3-cases-run/smilesgnn-v3-cases/.venv/bin/python
D=smilesgnn-v9-study
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES= "$PY" "$D/test_v9.py"
CUDA_VISIBLE_DEVICES= "$PY" "$D/pilot.py" --smoke --arms B L M M+A M+F M+C M+E M+E+C
"$PY" "$D/pilot.py"
~~~

`test_v9.py` kiểm tra nạp strict, đầu ra B so với hai đối chứng gốc, CNN một token, padding, hoán vị chỉ số nút, tổng khối lượng histogram, tham số đối chứng, gradient, lưu/nạp trong bộ nhớ và một lượt fit rất nhỏ bằng vòng lặp của v8. Smoke test không xuất metric. Không chạy với `python -O` vì sẽ tắt các assertion bảo vệ.

## Tái lập kiểm toán

Các lệnh sau tái tạo bảng trong thư mục nghiên cứu. Chúng không chọn cấu hình bằng test, không đọc nhãn test mới và không sửa file v6–v8. `diagnostics.py` chỉ dùng bảng test đã ghi khi dựng thứ hạng. `stress.py` dùng các chỉ số train từ kho đặc trưng cấu trúc, không đọc cột nhãn của kho đó.

~~~bash
PY=v3-cases-run/smilesgnn-v3-cases/.venv/bin/python
D=smilesgnn-v9-study
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$PY" "$D/rf_matched.py" --jobs 5
"$PY" "$D/diagnostics.py" --draws 4000
"$PY" "$D/stress.py"
"$PY" "$D/structure_probe.py"
"$PY" "$D/frozen_probe.py"
"$PY" "$D/matched_probe.py"
"$PY" "$D/check_tables.py"
~~~

`rf_matched.py` kiểm tra hash của train, thứ tự hàng, canonical SMILES của từng hàng so với cache và sự tách biệt scaffold. Nó lưu dự đoán từng fold ở `cache/`. Nếu dữ liệu, phiên bản sklearn hoặc script khác, chương trình dừng thay vì tự dùng lại cache không tương thích. Khi muốn tái lập với thay đổi, dùng bản sao thư mục nghiên cứu không chứa cache.

## Đọc bảng

| Tập tin trong `tables/` | Ý nghĩa |
|---|---|
| `session.csv` | Hai bảng 9 dòng từ báo cáo cuối. Đồng hạng ở độ chính xác ba chữ số. |
| `archive.csv` | 139 dòng master + 6 dòng v8 mới mỗi endpoint. `rank_min` và `rank_max` là giới hạn làm tròn, không phải CI. `ap_if_recorded` trống nếu chưa có AP cùng cách đánh giá. |
| `summary.csv`, `by_task_fold.csv` | Trung bình macro qua tác vụ rồi qua fold, và chi tiết từng tác vụ từng fold. |
| `contrasts.csv` | Hiệu AUROC `first - second`, số fold/tác vụ thắng, CI percentile theo nhóm scaffold. |
| `seeds.csv`, `fixed_budget.csv` | Điểm từng lần huấn luyện và thay số thành viên có ngữ cảnh trong ngân sách ba lượt dự đoán. Không trung bình xác suất chéo giữa các phân hoạch. |
| `fold_sizes.csv` | Số scaffold, tỷ trọng nhóm lớn nhất, mức hỗ trợ lớp dương thấp nhất. |
| `pair_errors.csv`, `pair_by_distance.csv` | Tỷ lệ đóng góp từng loại cặp dương/âm. Trong bảng khoảng cách, cộng ba giá trị `n_far` để lấy lại AUROC trên các parent đo được. Không lấy trung bình ba dòng đó. |
| `similarity.csv`, `slices.csv` | Tanimoto tối đa đến outer train; chỉ số theo khoảng cách và kích thước. Ô thiếu biểu thị lát cắt không có cả hai lớp. |
| `correction.csv` | Chênh lệch sau khi bỏ dịch chuyển odds do trọng số lớp dương. Khoảng tin cậy chỉ tính cho hỗn hợp có thể đổi thứ tự. |
| `atom_aliases.csv`, `symbolic_folds.csv` | Thống kê mơ hồ tầng đầu và logistic probe trên histogram ký hiệu kiểu WL. Không phải dự đoán mạng v9. |
| `frozen_folds.csv`, `matched_folds.csv` | Bộ dò tuyến tính trên checkpoint v7 đóng băng, sau đó kiểm tra cùng số chiều. 5 lát là 5 phép chiếu cùng nguồn, không phải 5 lần xác nhận độc lập. |

Trong bảng CV, `RF_cv` là rừng v6 đã lưu; `RF_final` là bản huấn luyện lại trong từng fold theo công thức cuối phiên, không phải điểm test. `A` và `C` viết tắt `dist_A_hard` và `dist_C_hard`. `_KD` là đích mềm của E2; `ft_` là lượt E3, không phải bản sao dự đoán E2. `RF_final+AC` gồm 50% rừng, 25% A và 25% C. `R_same/all`, `A_same/all`, `RA_same/all` là đầu logistic học từ dự đoán inner-OOF của rừng v6, đối chứng atom hoặc cả hai. `_same` dùng cột của chính tác vụ, `_all` dùng tất cả cột. Logit bị chặn xác suất ở 0,02 và 0,98, vì vậy ngay cả đầu đơn cũng có thể tạo thêm đồng hạng. Đây là kiểm tra xếp hạng, không phải xác suất lâm sàng đã hiệu chuẩn.

## Chạy thử nghiệm tiếp theo khi đã duyệt

Đây là các lệnh có chủ đích. `--run` sẽ thực sự huấn luyện; không lệnh nào trong khối này đã được dùng để tạo các bảng đi kèm. Nên kiểm tra tài nguyên máy trước, chạy tuần tự và xem kết quả vòng đầu trước khi quyết định vòng sau.

~~~bash
PY=v3-cases-run/smilesgnn-v3-cases/.venv/bin/python
D=smilesgnn-v9-study
# Kiểm tra kế hoạch trước: 72 fit nếu dùng hai bộ dữ liệu.
"$PY" "$D/pilot.py" --part p2 --arms B L M
# Có --run mới bắt đầu; giới hạn một endpoint trước nếu cần.
"$PY" "$D/pilot.py" --part p2 --datasets herg --arms B L M --run
# Sau khi quyết định kiểm tra đóng góp của ngữ cảnh:
"$PY" "$D/pilot.py" --part p2 --arms M M+A M+F M+C --run
~~~

`B` tái hiện P1b hoặc TRatoms. `L` có 5 bộ chiếu cùng đọc H5; `M` có cùng tham số nhưng đọc H1…H5. `+E` thêm nhánh root–edge, `+A` thêm MLP nguyên tử, `+F` dùng CNN đầy đủ, `+C` dùng hiệu giữa CNN có ngữ cảnh và chính CNN trên một token. `M+C` là mô hình hai nhánh được đề xuất. Cần so thêm với mạng v8 trên đúng fold và ngân sách; `B/L/M` tự chúng không phải mô hình dùng ngữ cảnh chuỗi.

Đầu ra `pilot/<mã cấu hình>/` lưu cấu hình, dự đoán OOF, loss, bảng điểm và các hiệu số đã khai báo. Không lưu trọng số cuối, không chấm test và không tự động chọn ứng viên. Đổi danh sách arm, seed hoặc partition sẽ tạo cấu hình khác, không dùng lại fit giữa các cấu hình. Không chạy đồng thời hai tiến trình có cùng cấu hình. Driver này phục vụ sàng lọc; chưa phải pipeline triển khai hoặc huấn luyện v5, distillation, loss theo cặp hay chấm tập ngoài.
