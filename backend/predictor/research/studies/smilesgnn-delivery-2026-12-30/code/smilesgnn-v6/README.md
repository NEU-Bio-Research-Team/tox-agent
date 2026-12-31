# Chạy lại nghiên cứu SMILESGNN v6

[Báo cáo](REPORT.md) · [Đề xuất kiến trúc](PROPOSAL.md) · [Trước sàng lọc](PLAN.md) · [Trước CV](CV_PLAN.md) · [Trước Bridge](BRIDGE_PLAN.md)

Mã tách riêng trong `smilesgnn-v6/`. Các lệnh dưới đây bắt đầu ở thư mục gốc workspace, dùng môi trường có sẵn. Cần giữ thư mục `v3-cases-run/smilesgnn-v3-cases/` và các kết quả gốc. Không tải mô hình từ mạng.

## 1. Tái tạo bảng từ dự đoán đã lưu

~~~bash
cd smilesgnn-v6
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
PY=../v3-cases-run/smilesgnn-v3-cases/.venv/bin/python
"$PY" -m unittest -v test_v6
"$PY" audit.py
"$PY" analyze.py
"$PY" followup.py
"$PY" figure.py
~~~

`audit.py` tạo lại cache nút nếu cần. `analyze.py` và `followup.py` có thể tính lại số từ file dự đoán mà không huấn luyện lại. `figure.py` dùng `tables/paired.csv`. Chạy trong Python 3.13.18, PyTorch 2.11.0+cu130, PyG 2.7.0, RDKit 2025.09.6, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.7.2, GPU RTX 3090. Cùng seed vẫn có thể có sai số số học trên GPU.

## 2. Huấn luyện lại ở thư mục riêng

Tiếp tục trong cùng shell. Các lệnh huấn luyện bỏ qua file đã hoàn tất cùng phiên bản. Thư mục mới giúp giữ toàn bộ bằng chứng ban đầu.

~~~bash
RERUN=$(mktemp -d ./rerun.XXXXXXXX)
"$PY" prepare.py
"$PY" screen.py --out "$RERUN/out"
"$PY" crossval.py rf --jobs 12 --out "$RERUN/cv"
"$PY" crossval.py models --out "$RERUN/cv"
"$PY" bridge.py --out "$RERUN/bridge"
"$PY" analyze.py --screen "$RERUN/out" --cv "$RERUN/cv" --output "$RERUN/tables"
"$PY" followup.py --cv "$RERUN/cv" --bridge "$RERUN/bridge" --output "$RERUN/tables"
~~~

Có thể đặt `V6_CACHE` trỏ tới thư mục tạm. Mặc định cache ở `.cache`. File cache ghi trạng thái GIN cuối theo nút ở float16. Trọng số gốc `ckpt/hu_multi.pt` được nạp strict, SHA-256 `f2bdc7564f2599dc7d1cca429d7bf6d95a63666630effd4043a44ba22a779248`. Các phép chạy v6 lưu dự đoán, không lưu bộ trọng số đã tinh chỉnh để phục vụ suy luận.

## 3. Quy tắc thực nghiệm

- `prepare.py` chỉ nhận train và val của từng bộ. Hai nhánh dùng SMILES của split gốc. GNN lấy đồ thị của chuỗi gốc và giữ nguyên khi CNN đổi cách viết. RDKit tạo canonical và ba lần đổi thứ tự xác định theo chuỗi. Các lần đổi có thể trùng nhau. Vị trí của nguyên tử dựa trên `_smilesAtomOutputOrder`. Mỗi chuỗi đều qua kiểm tra bao phủ token, hoán vị và nguyên tố. Từ vựng và chuẩn hóa nút chỉ dùng train tương ứng.
- `screen.py` huấn luyện 8 cấu hình × 2 bộ × 3 seed = 48. AdamW, lr 0,001, weight decay 0,005, cosine về 0,0001 trong 32 epoch, patience 7, batch tối đa 256, chuẩn gradient giới hạn 1. BCE có mặt nạ và lấy trung bình theo nhiệm vụ trong minibatch. Sử dụng canonical để chọn epoch. `out/*.json` lưu đường học, số tham số có thể học và kiểm tra gradient. `out/*.npz` lưu xác suất validation, trục đầu là cách viết với canonical tại vị trí 0.
- `crossval.py` huấn luyện 8 cấu hình × 8 fold dữ liệu × 3 seed = 192, cộng 5 rừng hERG và 36 rừng theo tác vụ Tox21. RF dùng đặc trưng parent chuẩn hóa như v4, đếm ECFP4 và atom-pair sau log1p, MACCS và descriptor biến đổi quantile khớp trên train con. Với một parent Tox21 không chuẩn hóa được, giữ dòng gốc cho GNN, dùng fingerprint 0 và trung vị descriptor train con cho RF. Rừng có 500 cây cho hERG, 300 cây cho từng tác vụ Tox21. `cv/*.npz` lưu chỉ số dòng giữ lại và xác suất theo seed.
- `bridge.py` huấn luyện 5 cấu hình × (8 fold + 2 validation) × 3 seed = 150. Cùng CV và 8 epoch đầu của lịch 32 epoch. Họ Bridge dùng ma trận kề liên kết thật, tách khỏi dải khoảng cách của Pair. `bridge/*.npz` có hai trục đầu là seed và lần viết lại. Các chỉ số `row` luôn tính trong file train cho CV, trong file val khi tên kết thúc bằng `_val`.
- Dự đoán cũ lấy đúng `Pv` và kiểm tra `Yv` khớp nhãn validation. RF trên validation dùng xác suất chưa cắt ngưỡng từ `F0|RF` trong `analysis/v5_base_preds.npz`. Đây là RF cùng công thức v4. `S_b1` lấy seed 0–2 từ `v4s_*`. `v5_stack` lấy seed 30–34. Các tệp gốc có thể chứa cả test, mã phân tích chỉ yêu cầu mảng validation và cột cấu trúc cần thiết.

## 4. Dữ liệu đầu ra

| Tệp trong `tables/` | Nội dung |
|---|---|
| `audit.csv` | Số dòng, nhãn, phân tử trùng và token mất |
| `summary.csv` | Validation theo seed, SD mẫu, gộp xác suất, đổi cách viết |
| `tasks.csv` | Từng nhãn, AUROC, average precision, Brier và hiệu chuẩn mô tả trên validation |
| `paired.csv` và `paired.svg` | Chênh AUROC ghép cặp, bootstrap theo dòng hoặc nhóm scaffold tổng quát |
| `subsets.csv` và `influence.csv` | Mức tương tự, kích thước, bỏ dòng trùng và kiểm tra ảnh hưởng của nhóm lớn nhất |
| `folds.csv` và `cv_mean.csv` | CV đợt đầu gồm từng seed, từng fold và trung bình fold |
| `combined.csv` và `combined_cv.csv` | Toàn bộ CV và kết quả validation riêng của họ Bridge |
| `combined_tasks.csv` và `cv_similarity.csv` | Điểm theo tác vụ và độ tương tự với train con |

Các bảng chi tiết ghi rõ số nhiệm vụ có đủ hai lớp trong mỗi lát cắt. Chỉ so macro 12 tác vụ khi đủ cả 12. Khoảng bootstrap giữ nguyên các mô hình đã học, không phải khoảng bất định của toàn quy trình chọn mô hình.
