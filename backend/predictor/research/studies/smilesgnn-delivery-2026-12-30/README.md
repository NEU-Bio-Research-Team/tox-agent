# SMILESGNN: gói bàn giao (2026-12-30)

Gồm checkpoint SMILESGNN mới, bảng kết quả, log chạy và artifact thí nghiệm từ v7 đến v10. Các checkpoint production hiện có (ChemBERTa, PubChem, MolFormer, GIN) nằm ở gói riêng `production-checkpoints-evaluated-2026-12-30.zip`.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `results/` | `LEADERBOARD.md` (bảng xếp hạng cuối), `RESULTS.md` (nhật ký kết quả), `RANKINGS*.md` và `ranking_*.csv` (AUROC và AUPRC), `FINAL_*.md` (từng phép chấm test), `v8_cv_reports/` (CV p2 và p3), `v9/`, `v10/` (báo cáo và bảng của phiên Perplexity), `checkpoint-eval/` (đánh giá checkpoint trước đó) |
| `checkpoints/smilesgnn_heads/` | **24 trọng số SMILESGNN đã fine-tune** (hERG, Tox21, ClinTox; 3 seed mỗi mô hình) và `load_checkpoint.py` |
| `serve/` | **`smilesgnn_service.py`** (điểm vào duy nhất: kiểm tra SMILES, chuẩn hóa ClinTox, chấm điểm, hiệu chuẩn, nhãn), `selftest.py` và `golden.json` (kiểm tra sau khi chuyển) |
| `checkpoints/decision/` | Hiệu chuẩn Platt và ngưỡng Youden (hERG, Tox21 trên validation; ClinTox từ CV) |
| `SERVING.md`, `requirements.lock.txt` | Mô hình mặc định theo endpoint, cách đọc đầu ra, việc còn lại phía bạn; phiên bản môi trường đã kiểm |
| `checkpoints/hybrid/` | **RF và bộ nhớ GP2 đã fit** (hERG, Tox21, ClinTox) và `hybrid_models.py` để tính điểm các hệ lai (xem `checkpoints/hybrid/README.md`) |
| `checkpoints/pretrained/` | Trọng số tiền huấn luyện: `v7_joint_s0` (checkpoint gốc của mọi mô hình), `v8_joint_s1`, `v8_joint_half_s0/s1`, `v8_joint_comp_s0/s1`, `v8_graph_s0`, `v8_sequence_s0`, `v8_independent_s0` (kèm `history.json`) |
| `code/` | Mã `smilesgnn-v6` đến `v10` (kèm `export_hybrids.py`, `export_checkpoints.py`), `v3-cases-run/.../vendor`, bảng phân hoạch p2/p3 và băm đầu vào của v8 |
| `logs/` | Log v8 (schedule, distill, pretrain, masking, p3, ClinTox, production), log pilot v9, log v7 |
| `artifacts/` | Dự đoán CV p2/p3 và teacher của v8, kết quả chấm test và embedding production (`v8_final`), dự đoán pilot v9 |
| `MANIFEST.sha256` | SHA-256 của mọi tệp trong gói |

## Bắt đầu nhanh

```bash
pip install -r requirements.lock.txt   # hoặc dùng môi trường tương đương
python serve/selftest.py                # phải in PASSED
python serve/smilesgnn_service.py herg "CCO" "c1ccccc1O"
```

Đọc `SERVING.md` trước khi tích hợp.

## Dùng checkpoint SMILESGNN trực tiếp

```bash
cd smilesgnn-delivery-2026-12-30
python checkpoints/smilesgnn_heads/load_checkpoint.py checkpoints/smilesgnn_heads/herg/dist_C_hard_s0.pt "CCO" "c1ccccc1O"
```

Cần Python 3.11 trở lên, torch, torch_geometric, rdkit và numpy (môi trường đã dùng: Python 3.13, torch 2.11, torch-geometric 2.7, RDKit 2025.09). Có thể đặt `SMILESGNN_CODE` nếu `code/` không nằm cạnh `checkpoints/`. Đầu ra là xác suất sigmoid, dạng (n, số tác vụ). Nên lấy trung bình 3 seed.

| Tệp (3 seed `_s0..2`) | Mô hình | Đầu vào | Ghi chú |
|---|---|---|---|
| `herg/dist_C_hard` | P1d từ v7 joint, mất mát plain | SMILES canonical | mạng SMILESGNN đơn tốt nhất trên hERG |
| `herg/dist_C_ens` | như trên, thêm nhãn mềm chưng cất (RF + atom-net) | SMILES canonical | |
| `herg/ft_joint_half_P1d` | P1d từ `joint_half` | SMILES canonical | |
| `tox21/ft_joint_TRcnn` | TRcnn từ v7 joint | SMILES canonical | mạng đơn tốt nhất trên Tox21 |
| `tox21/ft_joint_half_TRcnn`, `ft_joint_comp_TRcnn` | TRcnn từ `joint_half` và `joint_comp` | SMILES canonical | |
| `clintox/P1d_joint_comp_aug` | P1d từ `joint_comp`, huấn luyện kèm SMILES ngẫu nhiên | **SMILES đã chuẩn hóa** | tốt nhất trên CV `cts5` (0.780, một lần chạy) |
| `clintox/P1d_joint_std` | P1d từ v7 joint | SMILES đã chuẩn hóa | |

Tox21 dùng mất mát cân bằng lớp nên xác suất bị lệch (pos_weight): dùng để xếp hạng, không phải rủi ro đã hiệu chuẩn.

ClinTox: bắt buộc chuẩn hóa chuỗi (`rdMolStandardize`: normalise, giữ mảnh hữu cơ lớn nhất, trung hòa điện tích, canonical; hàm `standardise` trong `code/smilesgnn-v8/final_test_clintox.py`). Chuỗi gốc cho điểm vô nghĩa, vì nhãn split paper gắn với cách viết phân tử.

## Kết quả chính (xem `results/LEADERBOARD.md`)

- Mọi số là mô tả trên test đã dùng nhiều lần và các cấu hình GP2 được chọn sau khi thấy CV. Đây không phải xác nhận độc lập.
- **hERG:** hạng 1 đến 7 ngang nhau (RF + C8 0.890, C8 + GP2 0.889, GP2 một mình 0.887). Mạng SMILESGNN đơn tốt nhất (C8) đạt 0.873, hạng 11/20, thấp hơn RF (0.884).
- **Tox21:** hạng 1 đến 9 ngang nhau (RF + TRcnn 0.788, RF 0.780). Mạng đơn tốt nhất (TRcnn) đạt 0.774, hạng 10/22.
- **ClinTox:** năm phiên bản đánh giá; chỉ CV `cts5` (chuỗi đã chuẩn hóa, 59 dương) vừa sạch vừa đủ lớn. Ở đó `P1d_joint_comp_aug` 0.780, RF + GP2 0.758, RF 0.750, các probe production 0.70 đến 0.73. Khác biệt chưa tách khỏi nhiễu một cách chắc chắn.
- Các cải tiến của v8 (chưng cất, mask khác, lịch học), v9 (M, M+C, M+E) và v10 (output prior, ICM trong mạng) đều null trên test hoặc không bền. Tiền huấn luyện joint của v7 là cải tiến thật và bền.

## Giới hạn cần biết trước khi triển khai

1. **Trọng số fine-tune được huấn luyện lại để xuất**, trên toàn bộ dữ liệu train (ClinTox: 1.459 phân tử), vì các lần chạy đánh giá chỉ lưu dự đoán. GPU không tái lập bit-for-bit: mô hình xuất tương đương mô hình đã chấm nhưng một seed có thể lệch 0.003 đến 0.008 AUROC (đã kiểm: C8 s0 0.859 so với 0.862; Spearman 0.95 đến 0.98). Số trong bảng là trung bình 3 seed.
2. **RF và GP2 đã fit nằm trong `checkpoints/hybrid/`.** hERG RF/GP2 tái hiện điểm đã chấm chính xác; Tox21 RF lệch 0.001 macro AUROC do một descriptor RDKit lệch 0.002 ở hai phân tử train. Các tệp là pickle: dùng đúng phiên bản trong `VERSIONS.txt`. Chúng chứa biểu diễn của phân tử train.
3. **Không đóng gói dữ liệu** (CSV split, cache đặc trưng, corpus ZINC). Mã v8 đọc chúng từ `v3-cases-run/.../data/splits` và `smilesgnn-v7/data`; chỉ `vocab.json`, `audit.json`, `zinc.json` được kèm theo.
4. ClinTox của gói này huấn luyện trên toàn bộ dữ liệu nên **không còn tập giữ lại** để kiểm tra chính các trọng số đó; con số đáng tin là CV `cts5` ở trên.
5. Checkpoint ClinTox của dự án `Tox_pred` (GIN, MolFormer-XL, multimodal) và 180 checkpoint downstream của v7 (huấn luyện trên split val) **không** nằm trong gói.
6. `MANIFEST.sha256` của `code/smilesgnn-v8` là bản gốc khi bàn giao v8; `s8pre.py` đã được sửa một điều kiện (nạp `joint` seed > 0 từ `runs/pre`) nên không còn khớp.
