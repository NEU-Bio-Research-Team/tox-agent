# Áp dụng quy trình SMILESGNN lên các checkpoint hiện có (2026-12-28)

Viết cho: chủ dự án. Mọi số có script và log trong `scripts/` và `out/` cùng thư mục.

## 0. Đã làm gì, và không đụng vào đâu

Quy trình lấy từ nghiên cứu SMILESGNN: (1) nạp checkpoint `strict=True` và tái hiện số đã ghi; (2) chấm trên split đóng băng với khoảng tin cậy bootstrap ghép cặp và so với RF; (3) kiểm tra độ nhạy với cách viết chuỗi (phép đối chứng đã lộ ra sự nhiễm định dạng của ClinTox).

Dữ liệu: split scaffold đóng băng (hERG 9411 / 1344 / 2690, Tox21 6258 / 782 / 783, ClinTox split gốc của paper 1184 / 148 / 148). **Không chấm tập hERG ngoài (đã dùng hết) và không đụng phân tử xác nhận của explainer.** Các test đóng băng đã dùng nhiều lần, nên mọi số là mô tả; không có gì được chọn bằng chúng. Các tổ hợp ensemble được cố định trong `scripts/perf_table.py` trước khi đọc kết quả.

## 1. MolFormer: đã lấy và nạp được

- Repo công khai `ibm-research/MoLFormer-XL-both-10pct` (id cũ `ibm/...` chuyển hướng). File ghim ở commit `7b12d946c181a37f6012b9dc3b002275de070314` trong `molformer_hf/` (hash trong `molformer_hf/SHA256SUMS`). **Commit này là suy luận từ ngày tháng** (HEAD lúc huấn luyện; hai commit sau là 02/07 và 23/07/2026), chưa kiểm chứng bằng hash.
- Không cần `trust_remote_code` và không sửa handoff: `scripts/molformer_eval.py` đăng ký lớp MolFormer đã ghim vào `AutoConfig/AutoModel` rồi dùng nguyên lớp dual-head của handoff. Cả hai checkpoint nạp `strict=True` ("All keys matched").
- Tokenizer: `tokenizer.json` đã lưu là tokenizer nhanh tự chứa (thêm `<bos>`/`<eos>`); cấu hình đã lưu trỏ tới lớp từ xa nên dựng trực tiếp từ `tokenizer.json`.
- **`deterministic_eval` mặc định là `False`**: mỗi lần suy luận rút lại đặc trưng ngẫu nhiên, nên xác suất hERG của từng phân tử dao động trung bình 0,045 giữa các lần (full) và 0,020 (quick), dù AUROC chỉ dao động 0,003 và 0,002. Dùng `deterministic_eval=True` (buffer đã lưu trong checkpoint) cho kết quả tái lập và AUROC không đổi.

| | hERG test (đã ghi) | hERG test (tái hiện) | Tox21 (đã ghi) | Tox21 (tái hiện) |
|---|---|---|---|---|
| MolFormer-full | 0,8565 | 0,8567 | 0,7387 | 0,7362 |
| MolFormer-quick | 0,7904 | 0,7832 | 0,7272 | 0,7278 |

Ensemble ChemBERTa-v1 + MolFormer-full (trung bình xác suất hERG): 0,8671, so với 0,8691 đã ghi cho `dualhead_ensemble3/5/6` (cùng hai thành viên hERG). Chênh 0,002.

## 2. Hiệu năng trên split đóng băng

Khoảng tin cậy 95% bootstrap theo phân tử test (hERG B=2000, Tox21 B=1000). Bảng đầy đủ: `out/PERF_TABLES.md`, `out/perf_table.csv`.

| Mô hình | hERG test | so với RF | Tox21 macro | so với RF |
|---|---|---|---|---|
| SMILESGNN gốc (chuỗi + đồ thị) | 0,762 | | 0,711 | |
| Bản chuỗi + đồ thị tốt nhất của v3 (`Z1_sg_d01`) | 0,813 | | 0,744 | |
| Mạng đầu vào fingerprint `F_b` (ECFP6 + FCFP4 + atom-pair + MACCS + descriptor; không có nhánh chuỗi hay đồ thị, **không phải SMILESGNN**) | 0,879 | | 0,748 | |
| ChemBERTa-quick | 0,795 | -0,089 | 0,704 | -0,076 |
| MolFormer-quick | 0,783 | -0,101 | 0,728 | -0,052 |
| ChemBERTa-v1 (đang phục vụ) | 0,837 [0,822; 0,852] | -0,047 | 0,759 [0,728; 0,789] | -0,021 [-0,042; +0,003] |
| PubChem-v1 | 0,840 | -0,044 | 0,737 | -0,043 |
| **MolFormer-full** | **0,857** [0,842; 0,871] | -0,027 [-0,038; -0,017] | 0,736 [0,703; 0,768] | -0,044 [-0,071; -0,020] |
| Ensemble ChemBERTa-v1 + MolFormer-full | 0,867 | -0,017 | 0,763 | -0,018 |
| Ensemble 3 (thêm PubChem-v1) | 0,871 | -0,013 [-0,021; -0,005] | 0,771 | -0,009 [-0,028; +0,010] |
| **RF** (ECFP4 đếm + MACCS + descriptor) | **0,884** [0,871; 0,896] | | **0,780** [0,750; 0,808] | |
| RF + MolFormer-full (trung bình hạng) | 0,886 | +0,002 [-0,003; +0,007] | 0,778 | -0,002 |
| Bản tốt nhất của nghiên cứu v3: stack `S_b1` = logit RF + phần dư MLP, **không có nhánh chuỗi hay đồ thị, không còn là SMILESGNN**; mã thí nghiệm | 0,890 | +0,006 (so với RF của báo cáo này); +0,010 so với RF cố định của v3 | 0,781 | |

- MolFormer-full tốt hơn ChemBERTa-v1 trên hERG test: +0,019 [+0,007; +0,031]. **Trên validation hai mô hình bằng nhau (0,827 so với 0,826)**, nên lợi thế này chỉ thấy ở test và có thể nhỏ hơn.
- Trên Tox21 MolFormer-full kém ChemBERTa-v1 (-0,023, khoảng chứa 0 sát biên).
- Không checkpoint nào, kể cả ensemble 3 mô hình, vượt RF trên hERG. Thêm MolFormer vào RF không tăng điểm (+0,002, khoảng chứa 0), giống ChemBERTa.
- Theo độ gần với train (hERG): với phân tử xa train (Tanimoto lớn nhất < 0,35, n=230) MolFormer 0,711, ChemBERTa 0,690, RF 0,753, ensemble 0,717. Mọi mô hình đều tụt, RF tụt ít nhất.
- Ensemble tham chiếu của hệ thống cũ (`dualhead_ensemble5/6`, Tox21 0,773 đến 0,780) cần AttentiveFP, GPS, XGBoost, GIN. Chúng **không chạy được ở đây** (venv handoff không có `torch_geometric` và `xgboost`; các pickle XGBoost chưa được mở). Số Tox21 của ensemble ở bảng chỉ gồm các thành viên transformer.

## 3. Độ nhạy với cách viết chuỗi

### ClinTox: checkpoint SMILESGNN đã khôi phục (148 mẫu test, 10 mẫu dương)

Cùng checkpoint, cùng tokenizer dựng lại, cùng nhãn; chỉ đổi chuỗi SMILES (`out/clintox_probe.log`).

| Điều kiện | Đổi cái gì | AUROC [95% CI] | P(độc) mẫu dương / âm |
|---|---|---|---|
| Gốc (số đã đo 0,9993) | | 0,999 [0,996; 1,000] | 0,871 / 0,082 |
| Canonical, cùng phân tử | chỉ cách viết | 0,693 [0,569; 0,814] | 0,150 / 0,080 |
| Giữ thứ tự nguyên tử, writer RDKit | chỉ cách viết | 0,728 [0,599; 0,851] | 0,146 / 0,078 |
| Thứ tự nguyên tử ngẫu nhiên (2 lần) | chỉ cách viết | 0,668; 0,681 | 0,148 / 0,079 |
| Chỉ trung hoà điện tích, giữ thứ tự | điện tích | 0,539 [0,377; 0,711] | 0,146 / 0,091 |
| Chuẩn hoá đầy đủ, giữ thứ tự | điện tích + mảnh | 0,445 [0,289; 0,595] | 0,069 / 0,091 |
| Chuẩn hoá đầy đủ, canonical (hàm `standardise` của v3) | cả ba | 0,404 [0,262; 0,548] | 0,071 / 0,095 |

Trong test: mẫu dương 1/10 có `.`, 0/10 có điện tích; mẫu âm 0/138 có `.`, 91/138 có điện tích. Không phân tử test nào có tiền thân trùng với train hoặc val sau chuẩn hoá, nên không có rò rỉ này.

**Đọc:** chỉ viết lại cùng phân tử đã đưa 0,999 xuống khoảng 0,67 đến 0,73 và kéo điểm mẫu dương từ 0,87 xuống 0,15; sau chuẩn hoá hoá học, AUROC về mức ngẫu nhiên (khoảng tin cậy chứa 0,5) vì chỉ có 10 mẫu dương. Điều này kiểm chứng suy luận trước đó chưa được kiểm chứng (checkpoint chủ yếu đọc định dạng).

### hERG / Tox21: ba checkpoint dual-head (test, canonical so với thứ tự nguyên tử ngẫu nhiên)

| | hERG | Tox21 macro |
|---|---|---|
| ChemBERTa-v1 | 0,837 → 0,815 (-0,023 [-0,032; -0,014]) | 0,759 → 0,736 (-0,024) |
| PubChem-v1 | 0,840 → 0,758 (-0,083 [-0,101; -0,065]) | 0,737 → 0,690 (-0,047) |
| MolFormer-full | 0,857 → 0,785 (-0,072 [-0,087; -0,057]) | 0,736 → 0,689 (-0,047) |

Phần giảm này chỉ chứng tỏ mô hình phụ thuộc cách viết chuỗi; bản phục vụ luôn canonical hoá đầu vào nên không ảnh hưởng đến dịch vụ, nhưng cho thấy điểm token của explainer phản ánh một phần thứ tự chuỗi. Thứ tự ngẫu nhiên nằm ngoài phân phối huấn luyện, nên mức giảm không hoàn toàn là "đọc định dạng" như ở ClinTox, nơi chính cách viết của tập dữ liệu gắn với nhãn.

## 4. Giới hạn

- Lợi thế của MolFormer-full trên hERG chỉ thấy ở test, không thấy ở validation; các test đóng băng đã dùng nhiều lần.
- Revision MolFormer là suy luận từ ngày tháng. Mã chạy trong venv handoff (transformers 4.56.2), mã từ xa đã được người chủ cho phép.
- ClinTox: 10 mẫu dương, khoảng tin cậy rộng. Các checkpoint ClinTox khác (`~/Tox_pred/results/`: MolFormer-XL, ChemBERTa, GIN) chưa chấm, vì cần mã và fold CV của dự án đó.
- Chưa chạy explainer trên MolFormer. Nếu chạy, phải đặt `deterministic_eval=True`, nếu không các điểm occlusion mang nhiễu đặc trưng ngẫu nhiên.
- Chưa sửa registry, provider hay handoff. Muốn phục vụ MolFormer cần: mục registry với hash các file (`best_model.pt` `327e56ad…`, `config.yaml`, ngưỡng, tokenizer, `base_model/` gồm config và hai file mã đã ghim), và provider đăng ký lớp MolFormer đặt `deterministic_eval=True` (hoặc truyền `trust_remote_code` kèm mã vendored).

## 5. Chạy lại

```
H=<handoff>/.venv/bin/python        # CPU, transformers 4.56.2
$H -I scripts/featB.py              # đặc trưng RF (đường dẫn trong file)
$H -I scripts/molformer_eval.py     # nạp strict + chấm MolFormer, 2 chế độ
$H -I scripts/perf_table.py         # RF, bảng, bootstrap, ensemble
$H -I scripts/robust_smiles.py      # độ nhạy cách viết chuỗi, dual-head
<v3>/.venv/bin/python -I scripts/clintox_probe.py <v3-bundle> <smilesgnn_model/best_model.pt>
```
