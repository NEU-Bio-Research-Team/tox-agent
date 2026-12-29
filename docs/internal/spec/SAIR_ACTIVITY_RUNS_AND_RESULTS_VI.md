# SAIR Activity Prediction — phương pháp và kết quả đã chạy

**Kết luận.** Giữ **LightGBM + Morgan ECFP4 bit + 11 RDKit descriptors + protein length/AAC** (`lightgbm-morgan-aac`) làm baseline nghiên cứu. Trên **cluster-v2 full**, model đạt **MAE 0,9960**, còn A0 100k đạt **MAE 0,99902** và **Recall@50% 65,11%** trên test. A1/A2 PSICHIC đã hoàn tất và dừng ở pilot. A0 100k là bản đề xuất cho tích hợp nội bộ, với quyết định chuyển sang toxicity do người dùng thực hiện. Artifact vẫn có `admitted: false`.

[Tra cứu mã nguồn và lệnh chạy](../../../backend/predictor/research/sair/README.md) · [Runbook A0/A1/A2](SAIR_INTERACTION_V3_RUNBOOK_VI.md)

## 1. Dữ liệu, EDA và cách chia tập

Raw SAIR có 8.803.710 dòng, 9 Parquet row groups, 49 cột và khoảng 605 MiB. Dataset revision là `8ab398166696ea8387fe099e925bfc76da319b60`. SHA-256 raw là `10f76e8c9baf6ebd43d9a1bbab97c07a8e6da16311f8990db3e9635bb928ab28`. Các cột activity cốt lõi là `entry_id`, `protein`, `sequence`, `SMILES`, `source`, `description`, `potency`, `assay`, `pIC50` và `family`. Phần còn lại gồm 3 cột metadata và 36 cột pose/3D. Các model dưới đây dùng SMILES và protein sequence.

- **Phase-1 ban đầu.** Sau khử lặp pose và phép đo, còn 1.760.742 phép đo duy nhất. Bảng v1 gộp theo entry, có 1.048.857 pair rows và 1.012.874 hàng đủ điều kiện, với ngưỡng bất đồng `pIC50 span > 1,0`. Split exact-sequence v1 có 828.976 train, 92.842 validation và 91.056 test.
- **Phase-1 v2.** Xác minh schema, checksum và identity, khử trùng phép đo, gộp median trong từng `entry_id + source + assay`. Chuẩn hóa ligand, lưu connectivity/scaffold, giữ count/std/span, loại ligand lỗi hoặc vượt ngưỡng bất đồng theo manifest. Cluster-v2 dùng span > 1,0, MMseqs2 v18, identity 30%, coverage 80% theo báo cáo gốc. Một `activity_row_id` xác định một hàng hoạt tính.
- **EDA.** Lấy 90.000 raw rows theo batch qua cả 9 row groups với seed 17. Mẫu có 2.013 hàng lặp trên các cột activity, 87.987 phép đo sau dedup, 3.845 description bị thiếu, 3.306 sequence và 80.340 SMILES. Median pIC50 là 6,7011, active rate tại pIC50 ≥ 7 là 43,20%, median chiều dài protein là 579 residue. Bảng 87.048 hàng sau gộp dùng span > 2,0, có 86.903 hàng đủ điều kiện. Lấy mẫu raw trước khi gộp có thể mất replicate và đánh giá thấp bất đồng assay.

| View | Train | Validation | Calibration | Test | Group |
|---|---:|---:|---:|---:|---|
| Exact-v2 full | 1.068.448 | 148.901 | 168.478 | 140.628 | 5.149 exact sequences |
| MMseqs cluster-v2 full | 1.088.467 | 164.255 | 149.056 | 124.677 | 2.243 protein clusters |
| EDA exact-sequence | 57.706 | 11.092 | 9.039 | 9.066 | 3.306 exact sequences |

Các view có zero crossing theo group tương ứng. Comparisons chỉ có ý nghĩa trực tiếp khi dùng cùng split và cùng số dòng train. Validation chọn model, calibration dùng cho interval/ngưỡng, test báo cáo kết quả. Pilot 100k dùng sample deterministic và bootstrap theo protein group.

## 2. Cách các model đã được chạy

| Nhóm | Thiết lập chính |
|---|---|
| HGB B0 và HGB v2 | `HistGradientBoostingRegressor` trên RDKit descriptors và log-length/AAC. B0 gốc dùng 100k train + 25k validation + 25k test, interval residual và applicability theo descriptor bounds. |
| LightGBM v2 | Objective L1, early stopping theo validation. Bit-Morgan radius 2, 2.048 chiều dạng CSR cộng 11 RDKit descriptors và 21 protein features. Ablation bỏ Morgan hoặc bỏ RDKit để đo đóng góp ligand. |
| ESM pilot | ESM-2 35M `facebook/esm2_t12_35M_UR50D`, revision `6fbf070e65b0b7291e7bbcd451118c216cff79d8`. Mean pooling theo residue với overlap cho chuỗi dài, PCA 480 → 128 fit trên protein train duy nhất. So hai cấu hình ligand descriptors hoặc Morgan + RDKit. |
| Phase 2 | Thử sample weighting theo quality, family và tích hai weight. Quality weight dùng căn số phép đo chia cho `1 + std²`. Family weight dùng nghịch đảo căn tần suất. Clip và chuẩn hóa mean bằng 1. Profile regularized dùng 2.500 trees, learning rate 0,025 và 31 leaves. K-mer ghép thêm 64 chiều signed hash 2/3-mer chuẩn hóa L2. |
| Classical ML | Cùng feature baseline. XGBoost dùng histogram L1/pseudo-Huber và CatBoost dùng MAE/Huber. LinearSVR, SGD Huber/epsilon và RBF-SVR dùng sparse MaxAbsScaler. Smoke 5k giới hạn cả các tập đánh giá. Pilot 25k và 100k dùng các tập đánh giá đầy đủ. |
| EDA-driven | LightGBM bit/count-Morgan, count + assay one-hot fit trên train và count + classifier LightGBM riêng. Cấu hình dual có regressor và classifier độc lập. Chọn ngưỡng score trên calibration với recall mục tiêu 0,75. |

Count-Morgan lưu số lần xuất hiện substructure, và assay one-hot tăng feature từ 2.080 lên 2.085. PSICHIC, ngưỡng sàng lọc, Ranker và ba MLP cơ bản được báo cáo ở mục 7–11. Đặc trưng 3D và fine-tuning ESM-2/ChemBERTa vẫn là hướng nghiên cứu.

## 3. Baseline gốc, exact pilot và tiêu chí đánh giá

B0 gốc có test MAE **1,024**, RMSE **1,250**, R² **0,143**, Pearson **0,406**. Interval 90% có half-width khoảng 2,040 và test coverage 0,902. Exact-v2 pilot 100k có test MAE **0,9956** cho HGB, **0,9929** cho LightGBM descriptors, **0,9358** cho Morgan-only và **0,9306** cho Morgan + RDKit + AAC.

Bộ metric gồm MAE, RMSE, R², Pearson/Spearman, macro theo target/family/assay, target-centered ranking, activity cliff, screening và conformal coverage/width. Ligand Tanimoto và protein ESM-cosine đã có công cụ applicability riêng. Phần audit theo các bin OOD và cold-both vẫn còn thiếu.

Scientific gate của runner yêu cầu **target macro MAE giảm ít nhất 5%**, CI 95% của paired test MAE delta nằm phía cải thiện, R²/Spearman toàn cục giữ được và worst-family MAE tăng tối đa 10%. Bootstrap lấy lại mẫu 1.000 lần theo `protein_split_group`. Vượt gate nghiên cứu vẫn cần phê duyệt riêng để serving.

## 4. Kết quả benchmark trước EDA

### Exact-v2 full

| Model | MAE | RMSE | R2 | Spearman | Family macro MAE |
|---|---:|---:|---:|---:|---:|
| HGB + descriptors + AAC | 0,9861 | 1,2101 | 0,1462 | 0,4048 | 0,9649 |
| LightGBM + descriptors + AAC | 0,9941 | 1,2151 | 0,1391 | 0,3808 | 0,9790 |
| LightGBM + Morgan-only + AAC | 0,9415 | 1,1586 | 0,2174 | 0,4748 | 0,9147 |
| **LightGBM + Morgan + RDKit + AAC** | **0,9283** | **1,1446** | **0,2362** | **0,4819** | **0,8965** |

### MMseqs cluster-v2 full

| Model | MAE | RMSE | R2 | Spearman | Family macro MAE |
|---|---:|---:|---:|---:|---:|
| HGB + descriptors + AAC | 1,0449 | 1,2837 | 0,0654 | 0,2917 | 0,9899 |
| LightGBM + descriptors + AAC | 1,0216 | 1,2445 | 0,1216 | 0,3526 | 0,9824 |
| LightGBM + Morgan-only + AAC | 1,0205 | 1,2460 | 0,1194 | 0,3543 | 0,9524 |
| **LightGBM + Morgan + RDKit + AAC** | **0,9960** | **1,2206** | **0,1549** | **0,3974** | **0,9430** |

Baseline được chọn cải thiện cluster MAE 0,0245 so với Morgan-only, CI95
`[-0,0397, -0,0080]`. Family macro MAE giảm khoảng 1%, còn **target macro MAE** tăng từ 0,9779 lên 0,9810. Gate tính trên target macro MAE, nên model vẫn ở mức research baseline.

### ESM-2 35M trên exact-v2 pilot 100k

| Model | MAE | R2 | Spearman | Kết luận |
|---|---:|---:|---:|---|
| LightGBM + descriptors + ESM | 0,9851 | 0,1496 | 0,3877 | Lợi ích nhỏ, CI chứa 0 |
| LightGBM + Morgan + RDKit + ESM | 0,9493 | 0,2073 | 0,4566 | Kém AAC baseline |

Mean-pooled ESM ghép trực tiếp vào tree model không cải thiện đủ để chạy full
hoặc mở ESM-2 150M.

### Phase 2 cluster pilot 100k

| Model | Val MAE | Test MAE | Test R² | Test Spearman | Paired Δ MAE [CI95] |
|---|---:|---:|---:|---:|---|
| **Morgan + RDKit + AAC baseline** | **0,9907** | 0,9990 | 0,1493 | 0,3837 | Đối chứng |
| + quality weight | 0,9943 | 1,0021 | 0,1425 | 0,3730 | +0,00305 [−0,01043, 0,02007] |
| + family weight | 0,9955 | 1,0046 | 0,1433 | 0,3717 | +0,00557 [−0,00602, 0,01669] |
| + quality-family weight | 0,9913 | 1,0033 | 0,1439 | 0,3700 | −0,00131 [−0,00632, 0,00474] |
| Regularized LightGBM | 0,9949 | 1,0000 | 0,1443 | 0,3716 | +0,00094 [−0,01314, 0,01412] |
| AAC + k-mer | 0,9946 | **0,9963** | **0,1556** | **0,4005** | −0,00270 [−0,02050, 0,01535] |
| k-mer + family weight | 0,9973 | 0,9996 | 0,1520 | 0,3927 | +0,00333 [−0,00682, 0,01269] |

So sánh mặc định với baseline. Quality-family so với family, k-mer-family so với k-mer. K-mer tốt nhất trên test, còn validation MAE và CI chưa xác nhận lợi ích. Cả sáu ứng viên đều dưới scientific gate.

### Classical ML trên cluster-v2

#### Smoke 5k

Smoke dùng 5.000 train và deterministic subset 5.000 hàng cho mỗi partition.
Kết quả này dùng để kiểm tra đường chạy và loại model không khả thi, không dùng
để promote.

| Model | Val MAE | Test MAE | Test R2 | Fit | Quyết định |
|---|---:|---:|---:|---:|---|
| LightGBM baseline | **0,9914** | 1,0205 | 0,1379 | 1,0 giây | Đi tiếp |
| XGBoost L1 | 0,9976 | **1,0162** | **0,1424** | 12,3 giây | Đi tiếp 25k |
| CatBoost MAE | 1,0015 | 1,0311 | 0,1247 | 4,9 giây | Đi tiếp 25k |
| SGD Huber | 1,0305 | 1,0443 | 0,0662 | 0,1 giây | Dừng |
| RBF-SVR | 1,0513 | 1,0416 | 0,0937 | 9,3 giây | Dừng; 4.689/5.000 support vectors |
| SGD epsilon | 1,1483 | 1,1364 | -0,1122 | 0,3 giây | Dừng |
| LinearSVR | 1,3073 | 1,3723 | -0,6132 | 0,1 giây | Dừng |

Hai smoke run XGBoost pseudo-Huber và CatBoost Huber phát hiện robust-loss
khởi tạo không phù hợp với miền pIC50 nên không dùng số liệu để so sánh. Sau
khi sửa median `base_score`/target centering, hai model được test lại từ 25k.

#### Cluster pilot 25k

Vòng này dùng full validation/calibration/test và bootstrap 1.000 lần.

| Model | Val MAE | Val R2 | Test MAE | Test R2 | Test Spearman | PR-AUC | Fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM baseline | 0,9964 | 0,1300 | **0,9922** | 0,1606 | 0,3988 | 0,5833 | **2,4 giây** |
| XGBoost pseudo-Huber | 1,0030 | 0,1257 | 0,9925 | **0,1619** | **0,3991** | **0,5846** | 265,2 giây |
| XGBoost L1 | 0,9964 | 0,1327 | 1,0002 | 0,1495 | 0,3796 | 0,5794 | 370,6 giây |
| CatBoost MAE | **0,9883** | **0,1462** | 1,0018 | 0,1439 | 0,3724 | 0,5682 | 22,9 giây |
| CatBoost Huber | 0,9919 | 0,1453 | 1,0038 | 0,1454 | 0,3762 | 0,5671 | 17,0 giây |

CatBoost MAE/Huber và XGBoost L1 đi tiếp 100k theo validation. XGBoost
pseudo-Huber dừng dù test gần hòa baseline để tránh chọn model theo test.

#### Cluster pilot 100k

| Model | Val MAE | Val R2 | Test MAE | Test R2 | Test Spearman | Fit |
|---|---:|---:|---:|---:|---:|---:|
| **LightGBM baseline** | 0,9907 | 0,1368 | **0,9990** | **0,1493** | **0,3837** | **5,4 giây** |
| CatBoost Huber | **0,9854** | **0,1487** | 1,0047 | 0,1424 | 0,3731 | 42,7 giây |
| XGBoost L1 | 0,9961 | 0,1353 | 1,0059 | 0,1403 | 0,3661 | 291,7 giây |
| CatBoost MAE | 0,9971 | 0,1301 | 1,0068 | 0,1393 | 0,3636 | 24,8 giây |

CatBoost Huber chỉ cải thiện validation MAE 0,54%. Trên test nó kém baseline
0,00570 MAE với CI95 `[-0,01288; 0,02517]`. XGBoost và CatBoost không được
promote; thay regressor mà giữ nguyên feature không tạo bước tiến ổn định.

| Candidate 100k | Test delta MAE | CI95 | Strict gate |
|---|---:|---:|:---:|
| CatBoost Huber | +0,00570 | [-0,01288; 0,02517] | Fail |
| XGBoost L1 | +0,00683 | [-0,00938; 0,02331] | Fail |
| CatBoost MAE | +0,00775 | [-0,01617; 0,02964] | Fail |

Không candidate nào đạt continuation gate, vì vậy không chạy 300k/full.

### Sàng lọc trên cluster pilot với ngưỡng dự đoán 7,0

Đây là threshold trên prediction hồi quy, không phải classifier được train riêng.

| Model | ROC-AUC | PR-AUC | Recall | Nhận xét |
|---|---:|---:|---:|---|
| LightGBM baseline | 0,6820 | 0,5783 | 0,2564 | Baseline chung |
| + quality weight | 0,6782 | 0,5664 | 0,2328 | Ranking và recall giảm |
| + family weight | 0,6765 | 0,5674 | 0,2533 | Ranking và recall giảm |
| + quality-family weight | 0,6774 | 0,5712 | 0,2638 | Recall tăng nhẹ |
| regularized LightGBM | 0,6784 | 0,5755 | **0,3146** | Recall Phase 2 cao nhất |
| AAC + k-mer | **0,6924** | **0,5844** | 0,2069 | Ranking tốt, bỏ sót nhiều active |
| k-mer + family weight | 0,6871 | 0,5763 | 0,2197 | Recall thấp |
| CatBoost Huber | 0,6791 | 0,5774 | 0,2546 | Không hơn baseline |
| XGBoost L1 | 0,6765 | 0,5626 | 0,2666 | PR-AUC giảm |
| CatBoost MAE | 0,6745 | 0,5579 | 0,3145 | Recall tăng nhưng ranking giảm |

Recall chỉ 20,69-31,46%; threshold 7,0 hiện chưa phù hợp làm cổng production
trước toxicity.

### Learning curve trên exact-v2

| Train rows | HGB MAE | HGB R2 | Morgan + RDKit + AAC MAE | Morgan + RDKit + AAC R2 |
|---:|---:|---:|---:|---:|
| 25.000 | 0,9901 | 0,1402 | 0,9340 | 0,2272 |
| 100.000 | 0,9956 | 0,1299 | 0,9306 | 0,2312 |
| 250.000 | 0,9885 | 0,1368 | 0,9328 | 0,2303 |
| 1.068.448 | 0,9861 | 0,1462 | **0,9283** | **0,2362** |

Từ 100k lên full, baseline chỉ cải thiện MAE khoảng 0,0024. Tăng thêm dữ liệu
cùng phân phối khó tạo bước nhảy lớn.


Phase 2 dùng cùng baseline và có sáu ứng viên. Best k-mer nâng activity-cliff direction accuracy từ 0,5084 lên 0,5155. Kinase vẫn là family khó nhất trong vòng đó, MAE khoảng 1,11–1,16. Trên cluster-v2 full, baseline có activity-cliff direction accuracy 0,5129 và khoảng dự đoán 90% rộng khoảng 4,1 pIC50.

## 5. Kết quả EDA-driven

Smoke fit ban đầu khi khảo sát EDA dùng cách chia exact-sequence khác, với 25.000 train, 9.912 validation và 8.079 test. Bit-Morgan đạt MAE 0,9842, RMSE 1,2084, R² 0,1836 và Spearman 0,4267. Bảng bên dưới dùng split của `eda-pilot-v1` đã khóa, gồm 9.066 test rows.

| Train | Cấu hình | Val MAE | Test MAE | Test R² | Test Spearman |
|---:|---|---:|---:|---:|---:|
| 25.000 | Bit-Morgan | 1,0072 | 0,9725 | 0,2177 | 0,4832 |
| 25.000 | Count-Morgan | 0,9896 | 0,9675 | 0,2170 | 0,4938 |
| 25.000 | Count + assay | 0,9901 | 0,9664 | 0,2210 | 0,4961 |
| 25.000 | Count + classifier, kết quả regression | 0,9896 | 0,9675 | 0,2170 | 0,4938 |
| 57.706 | **Bit-Morgan** | 1,0055 | **0,9603** | **0,2292** | **0,5104** |
| 57.706 | Count-Morgan | 0,9915 | 0,9617 | 0,2257 | 0,5077 |
| 57.706 | Count + classifier, kết quả regression | 0,9915 | 0,9617 | 0,2257 | 0,5077 |

- Count-Morgan giảm validation MAE 1,75% ở 25k. Paired test delta so với bit là −0,00500, CI95 [−0,01591, 0,00554]. Ở 57.706 dòng, delta đảo chiều thành +0,00139, CI95 [−0,00918, 0,01185].
- Assay one-hot **làm tăng** validation MAE từ 0,9896 lên 0,9901, khoảng 0,05%. Paired test delta so với count là −0,00108, CI95 [−0,00811, 0,00685]. Thử nghiệm dừng ở 25k. Việc dùng assay context khi inference cũng cần hợp đồng đầu vào riêng.
- Bit baseline ở 57.706 dòng có RMSE 1,1792, target macro MAE 0,9770 và coverage 90,87% với half-width 1,9474. Count có target macro MAE 0,9784, family macro MAE 0,9624 so với 0,9658 của bit.

| Sàng lọc trên cùng 9.066 test rows | Ngưỡng score | PR-AUC | Precision | Recall | Đi tiếp | Active bỏ sót |
|---|---:|---:|---:|---:|---:|---:|
| Bit-Morgan, ngưỡng cố định | 7,0000 | 0,6325 | 67,69% | 27,84% | 1.504 | 2.639 |
| **Bit-Morgan, ngưỡng hiệu chỉnh** | **6,4410** | **0,6325** | **58,76%** | **70,33%** | **4.377** | **1.085** |
| Count-Morgan, ngưỡng hiệu chỉnh | 6,4053 | 0,6344 | 58,50% | 70,03% | 4.378 | 1.096 |
| Classifier riêng, ngưỡng hiệu chỉnh | 0,4189 | 0,5700 | 53,03% | 73,07% | 5.039 | 985 |

Classifier 25k có test PR-AUC 0,6001 và recall 70,25% tại ngưỡng 0,3468. Ở vòng lớn, hiệu chỉnh bit baseline giữ thêm 1.554 dòng active so với ngưỡng 7,0. Khối lượng chuyển tiếp tăng 2,9 lần. Hiệu chỉnh thay điểm vận hành trên cùng ranking nên PR-AUC của bit giữ nguyên. Nhãn active trong mọi phép so sánh vẫn là **pIC50 thực đo ≥ 7,0**.

## 6. Tái lập, artifact và trạng thái tích hợp

Chạy từ repo root với Python trong `drug-tox-env` và `PYTHONPATH=backend/predictor/research`. Runner hiện hữu là `python -m sair.benchmark`, nhận `--phase1`, `--phase1-manifest`, `--out`, `--models`, `--train-limits`, `--bootstrap`, `--activity-threshold` và `--screening-target-recall`. Dùng `--train-limits 0` để lấy toàn bộ train. Các vòng ESM dùng thêm `--esm-cache`. EDA sample được tạo bởi `sair.prepare_eda_pilot` với 90.000 dòng, seed 17 và span 2,0. Kế hoạch mới có lệnh đối chứng cluster-v2 tái lập trực tiếp.

| Nhóm kết quả | Thư mục dưới `data/sair/results/` | Nơi tìm |
|---|---|---|
| Exact pilot, full và learning curve | `exact-pilot-100k`, `exact-full`, `learning-curve` | Checkout NhatMinh |
| ESM và cluster | `esm-pilot-100k`, `cluster-full`, `phase2-cluster-pilot-100k` | Checkout NhatMinh |
| Classical ML | `ml-smoke-5k`, `ml-pilot-25k`, `ml-pilot-100k` | Checkout hiện tại |
| EDA | `eda-driven-pilot-25k`, `eda-driven-pilot-full` | Checkout hiện tại |

Checkout NhatMinh nằm tại `/home/mluser/BRT-FDA/NhatMinh/tox-agent`. Dữ liệu EDA nằm ở `data/sair/processed/eda-pilot-v1.parquet` và manifest `data/sair/metadata/eda-pilot-v1.manifest.json`. Benchmark 25k dùng bốn ID `lightgbm-morgan-aac`, `lightgbm-count-morgan-aac`, `lightgbm-count-morgan-aac-assay` và `lightgbm-count-morgan-aac-dual`. Vòng 57.706 dùng `--train-limits 0` và ba ID sau khi bỏ assay one-hot.

| Artifact | SHA-256 |
|---|---|
| Phase 2 cluster 100k report | `d6e929f7c9b0d0a7c2cf1f2e161200b1bce1233f0cc0a23a2c116760c47d4cde` |
| Classical ML smoke 5k report | `be7b8d505dd899ed56e917f1c20b7640f019cc5ce3900d3146d98266d0612566` |
| Classical ML 25k report | `f0d0171b315b64f6e1029e9cfbdab841cfcd3a1d1050d604113ffdd312427fd7` |
| Classical ML 100k report | `51467cddec5e2c8048e6b114f0b18ba3b96c18df7b9cfd96db4710878a74357a` |
| EDA parquet | `ced56215efe029cad687f01fe28f590f05f72b4dc879ba5bd5b40ba34f67f4d0` |
| EDA 25k report | `f8cddb80dfd7031f3ec6472e28c7d32ab851057583a1793584c39e3cfd20e306` |
| EDA 57.706 report | `c44b89f6f53e90b49a583076ce212aecec33dbaedcfac954394a1024ede103bd` |

Mỗi thư mục có `benchmark_report.json`. Các vòng có prediction lưu kèm ID dòng, nhãn, score và protein group trong `.npz`. Model research được lưu riêng và gắn `admitted: false`. Phase 2 mất khoảng 24 phút và peak RSS 11,3 GiB. Ba vòng classical ML mất khoảng 13, 24 và 19 phút, peak RSS 9,3–9,4 GiB. EDA peak RSS khoảng 1,9 GiB. Kiểm thử đã ghi nhận sau EDA là 18 SAIR tests pass và toàn bộ predictor **249 pass, 44 skip**. Các skip liên quan artifact toxicity/split manifest. Kết quả test này là lịch sử của lần triển khai EDA.

Danh mục mã nguồn và lệnh tái lập nằm trong [README của SAIR](../../../backend/predictor/research/sair/README.md). Các script tái lập được lưu trong mã nguồn. Thư mục `data/sair/results/` chứa output cục bộ, gồm cả bản script lịch sử đi kèm lượt chạy. Môi trường research cần các dependency tùy chọn. Các kiểm tra reload PSICHIC và đối chiếu dự đoán pilot được ghi ở mục 7–11.

Control plane đã có `predictor/activity_schemas.py` và các domain module `activity.py`, `prioritisation.py` và `screening.py`. Các phần này định nghĩa activity contract, snapshot và state machine với `PRIORITISE`, `REVIEW`, `LOW_PRIORITY`. API serving, persistence, orchestration/idempotency và kiểm thử đầu cuối vẫn là phần triển khai sau admission. Kết quả activity và toxicity có semantics riêng. Bản ghi toxicity bị bỏ qua được lưu là `not_run`. [ADR về ranh giới activity–toxicity](../../adr/0013-activity-guided-screening-boundary.md)

Kế hoạch thực hiện tiếp nằm trong [SAIR Interaction v3](SAIR_INTERACTION_V3_RUNBOOK_VI.md).

## 7. SAIR-Interaction v3 — lượt triển khai đầu

Đã xác minh lại SHA-256 của frozen cluster-v2 từ checkout NhatMinh. LightGBM **A0 100k** tái lập đúng validation MAE **0,9907**, test MAE **0,9990**, R² **0,1493** và Spearman **0,3837** trên 124.677 dòng test. Run mất 18 phút 08 giây, peak RSS khoảng 10,52 GiB. [JSON A0](../../../data/sair/results/interaction-v3-a0-100k/benchmark_report.json)

| Quy tắc sàng lọc A0 | Precision test | Recall test | Đi tiếp | Active bỏ sót |
|---|---:|---:|---:|---:|
| Ngưỡng dự đoán 7,0000 | 63,16% | 25,64% | 20.999 | 38.461 |
| Ngưỡng 6,2335, fit để đạt recall 75% trên calibration | 49,60% | 83,89% | 87.482 | 8.334 |
| Ngân sách top 30% | 58,45% | 42,27% | 37.403 | 29.861 |
| Ngân sách top 50% | 54,02% | 65,11% | 62.338 | 18.046 |

PR-AUC của score A0 là **0,5783**. Với ngưỡng 6,2335, tỷ lệ chuyển tiếp tăng từ 61,16% trên calibration lên 70,17% trên test. Mốc 6,2335 và ngưỡng 6,4410 của EDA thuộc hai protocol riêng. Giữ recall cao trên cluster-v2 hiện đòi hỏi chuyển phần lớn dòng test sang giai đoạn toxicity.

Adapter PSICHIC đã chạy forward/backward GPU trên graph synthetic và thực hiện train, reload, calibration/test riêng trên canary thật 32 train và 16 dòng mỗi tập đánh giá. Canary xử lý chuỗi dài đến 1.988 residue, chênh lệch prediction sau reload tối đa 3,58×10⁻⁷. Đây là bằng chứng về đường chạy và kích thước input.

### Smoke PSICHIC 5k

Hai model dùng cùng 5.000 train, 500 validation và seed 17. Các ID, nhãn và cluster trong hai file prediction validation đã được đối chiếu trực tiếp.

| Model / epoch | Val MAE | Val RMSE | Val R² | Val Spearman |
|---|---:|---:|---:|---:|
| LightGBM bit-Morgan | 1,02530 | **1,23986** | **0,16886** | **0,41319** |
| PSICHIC epoch 1 | 1,04853 | 1,25464 | 0,14892 | 0,42803 |
| PSICHIC epoch 2, checkpoint được chọn | 1,03866 | 1,26554 | 0,13408 | 0,38173 |
| PSICHIC epoch 3 | 1,05309 | 1,27098 | 0,12661 | 0,40779 |

Checkpoint epoch 2 có MAE **cao hơn LightGBM 1,30%**. Đây là kết quả của lượt chạy lại với seed huấn luyện được đặt sau khi chuẩn bị graph. Lượt thử ban đầu đặt seed trước khi khởi tạo ESM và đạt MAE 1,02517 ở epoch 3. Hai điểm PSICHIC đến từ hai cách khởi tạo khác nhau. Kết luận chính dùng lượt chạy lại theo code bàn giao.

- **Chi phí thực đo.** Lượt đầu với cache nguội mất 13 phút 42 giây, chuẩn bị graph khoảng 175 giây, peak VRAM được PyTorch cấp phát **11,20 GiB**, peak RSS **5,74 GiB**. Lượt chạy lại dùng cache sẵn, chuẩn bị khoảng 11 giây, mỗi epoch 122–130 giây ở batch 4, peak VRAM khoảng **1,49 GiB**, peak RSS **3,69 GiB**. Ngoại suy tuyến tính trên cùng throughput cho 100k dòng là khoảng 41–43 phút/epoch, chưa tính validation đầy đủ và trích xuất thêm feature.
- **Coverage và artifact.** Tạo 4.968 ligand graphs và 1.051 protein graphs cho train, 500 ligand và 139 protein cho validation. Log tiền xử lý có 0 lỗi ở cả hai tập. Chuỗi dài nhất 2.000 residue. Cache protein tại thời điểm kết thúc khoảng **1,94 GiB**. Prediction sai lệch tối đa sau reload **1,43×10⁻⁶**.
- **Kết quả lưu.** [PSICHIC report sau sửa seed](../../../data/sair/results/interaction-v3-smoke-seed-fixed/report.json) · [Lượt thử PSICHIC ban đầu](../../../data/sair/results/interaction-v3-smoke-train/report.json) · [LightGBM smoke validation](../../../data/sair/results/interaction-v3-smoke-baseline/report.json) · [Canary evaluation](../../../data/sair/results/interaction-v3-canary-eval/report.json)

### Đánh giá checkpoint 5k trên calibration và test

Đã nạp checkpoint epoch 2 của lượt sửa seed và hoàn tất đánh giá trên 500 dòng calibration, 500 dòng test. LightGBM dùng cùng manifest. Đã kiểm tra khớp ID, nhãn, group và thứ tự prediction của hai model. Cả hai tập PSICHIC có 0 dòng lỗi tiền xử lý. Lượt đánh giá PSICHIC mất khoảng 57 giây.

| Model | Test MAE | Test R² | Test Spearman | PR-AUC | Recall top 30% | Recall top 50% |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | **1,03469** | **0,1580** | **0,3843** | **0,5673** | 36,97% | 65,88% |
| PSICHIC | 1,03954 | 0,1393 | 0,3744 | 0,5608 | **44,08%** | **67,30%** |

Paired bootstrap 1.000 lần theo 72 cụm protein cho chênh lệch test MAE PSICHIC − LightGBM là **+0,00485**, CI 95% **[−0,02913, +0,03956]**. Khi chuyển 150 dòng (top 30%), PSICHIC giữ **93 active**, LightGBM giữ **78**. Chênh lệch recall **+7,11 điểm %**, CI 95% theo bootstrap khám phá **[+1,39, +13,09] điểm %**. Ở top 50%, chênh lệch là **+1,42 điểm %**, CI **[−6,77, +7,69] điểm %**. Đây là các phép so sánh chẩn đoán trên một seed và test giới hạn, với nhiều mức ngân sách được khảo sát.

Ở điểm vận hành chọn theo recall 75% trên calibration, LightGBM đạt recall test **91,00%** khi chuyển **73,2%** số dòng. PSICHIC đạt **83,41%** khi chuyển **67,6%**. Hai điểm này có chi phí chuyển tiếp khác nhau. Bảng top-k dùng cùng số dòng chuyển tiếp cho cả hai model.

[PSICHIC held-out](../../../data/sair/results/interaction-v3-smoke-seed-fixed-eval/report.json) · [LightGBM held-out](../../../data/sair/results/interaction-v3-smoke-baseline-eval/report.json) · [Bootstrap ghép cặp](../../../data/sair/results/interaction-v3-smoke-paired/report.json)

**Quyết định sau smoke.** PSICHIC khả thi về kỹ thuật trên RTX 3090. LightGBM giữ vai trò baseline. Lợi ích ở ngân sách top 30% cần kiểm chứng trên quy mô lớn hơn. Predictor suite ghi nhận **251 pass, 44 skip** ở lần triển khai code. Ruff và `git diff --check` đều đạt.

## 8. A1 và A2 trên cluster-v2, 100k train

Vòng này mở theo yêu cầu tiếp tục A1/A2 sau smoke. Dùng seed 17 cho lượt đầu, batch 16, tối đa 3 epoch, patience 2 và chọn checkpoint theo validation MAE. LightGBM A0 là đối chứng của PSICHIC A1. A2 chạy lại cả LightGBM và PSICHIC trên cùng tập train đã lọc để đo tác động của curation trong từng họ model. Cả hai tập train có đúng 100.000 dòng. Validation 164.255, calibration 149.056 và test 124.677 dòng giữ nguyên checksum giữa A1 và A2. Đây là benchmark nghiên cứu. Kết quả một seed cần được đọc cùng giới hạn đó.

**Quy tắc A2.** Dùng thống kê `pic50_span` sẵn có trong từng nhóm `entry_id + source + assay` và lọc train với span ≤ 0,5. So với pool v2 hiện tại, loại 23.288/1.088.467 dòng đủ điều kiện (2,14%) rồi lấy mẫu deterministic bằng cùng salt. Mẫu A2 thay 2.119/100.000 dòng so với A1. Các nhãn còn lại giữ nguyên median. Quy tắc này chỉ thử tác động của bất đồng phép đo quan sát được. Metadata hiện có chưa đủ để phân biệt nhãn censored hoặc tái dựng điều kiện assay. [Manifest A1](../../../data/sair/results/interaction-v3-a1-rows/rows.json) · [Manifest A2 và thống kê theo assay/family/target](../../../data/sair/results/interaction-v3-a2-rows/rows.json)

**LightGBM A2 đã hoàn tất.** Validation MAE 0,99463, test MAE 1,00203, R² 0,1435, Spearman 0,3744 và PR-AUC 0,5756. So với LightGBM A0, chênh lệch test MAE **+0,00302**, CI 95% **[−0,00898, +0,01511]** qua 1.000 lần bootstrap theo 202 cụm protein. Recall top 30%/50% là **41,87% / 64,71%**, so với **42,27% / 65,11%** ở A0. Kết quả không cho thấy curation giúp LightGBM ở cùng ngân sách. [LightGBM A2](../../../data/sair/results/interaction-v3-a2-lightgbm/report.json) · [So sánh với A0](../../../data/sair/results/interaction-v3-a2-lightgbm-vs-a0/report.json)

**Kiểm tra lượt chạy tiếp.** Lượt PSICHIC A1 đầu tiên dừng trước khi ghi báo cáo huấn luyện. Lượt chạy lại hoàn tất ba epoch với validation MAE lần lượt là 1,00418, **0,99319** và 1,02316 trên 164.255 dòng. A1 đã lưu checkpoint epoch 2 và toàn bộ prediction validation. Sai lệch tuyệt đối lớn nhất khi nạp lại checkpoint là 2,86 × 10⁻⁶. SHA-256 của từng split validation, calibration và test khớp giữa A1 và A2. Cả 124.677 ID và nhãn test cũng khớp với artifact A0. Dịch vụ dự phòng đã hoàn tất đánh giá A1 và chuyển sang huấn luyện A2 sau khi bộ điều phối cũ lỗi lúc bàn giao. [Log train A1](../../../data/sair/results/interaction-v3-a1-a2-run/a1-train-retry.log) · [Log đánh giá A1](../../../data/sair/results/interaction-v3-a1-a2-run/a1-eval.log) · [Trạng thái](../../../data/sair/results/interaction-v3-a1-a2-run/status.json)

**Kết quả held-out A1.** Test MAE **1,02649**, R² **0,09891** và Spearman **0,31898**. Chênh lệch recall so với A0 ở top 30% là **−2,53 điểm %** (CI 97,5% [−16,93, +12,88]) và ở top 50% là **−2,02 điểm %** (CI 97,5% [−16,03, +10,86]). A1 chưa vượt scientific gate và chưa đạt tiêu chí mở thêm seed. [Báo cáo held-out A1](../../../data/sair/results/interaction-v3-a1-eval/report.json)

**Huấn luyện A2 PSICHIC.** Validation MAE của ba epoch lần lượt là 1,02207, **0,99583** và 1,06552 trên 164.255 dòng. Epoch 2 được dùng để chấm tập held-out. [Log train A2](../../../data/sair/results/interaction-v3-a1-a2-run/a2-train.log)

**Đầu ra dùng để chốt vòng pilot.** Với mỗi lượt PSICHIC, dịch vụ kiểm tra cuối đối chiếu `best.pt`, báo cáo train, dự đoán validation, báo cáo held-out và dự đoán calibration/test. Ba so sánh gồm A1 với LightGBM A0, PSICHIC A2 với PSICHIC A1, và PSICHIC A2 với LightGBM A2 trên đúng thứ tự 124.677 dòng test. Hai bộ kiểm thử SAIR cho phần xử lý dữ liệu và benchmark đạt 21 pass trong lần kiểm tra tiếp tục. Vòng này dùng seed 17. Lượt xác nhận nhiều seed được mô tả riêng trong runbook. [Runbook](SAIR_INTERACTION_V3_RUNBOOK_VI.md#4-các-bước-chạy-và-điểm-dừng) · [Log kiểm tra cuối](../../../data/sair/results/interaction-v3-a1-a2-run/verify.log)

<!-- sair-a1-a2-start -->
**Tiến độ PSICHIC.** A1 hoàn tất · A2 hoàn tất

| Model | Epoch chọn | Validation MAE | Test MAE | PR-AUC test | Recall top 30% / 50% |
|---|---:|---:|---:|---:|---:|
| A0 LightGBM | — | 0,99071 | 0,99902 | 0,57831 | 42,27% / 65,11% |
| A2 LightGBM | — | 0,99463 | 1,00203 | 0,57558 | 41,87% / 64,71% |
| A1 PSICHIC | 2 | 0,99319 | 1,02649 | 0,54832 | 39,73% / 63,09% |
| A2 PSICHIC | 2 | 0,99583 | 1,03599 | 0,53894 | 41,17% / 63,18% |

- A1 PSICHIC chuẩn bị graph 328 giây, chạy 3 epoch và dùng VRAM peak 4.60 GiB. [Train report](../../../data/sair/results/interaction-v3-a1-train-retry/report.json) · [Held-out report](../../../data/sair/results/interaction-v3-a1-eval/report.json). ΔMAE so với A0 0,02747, CI 95% [-0,02821, 0,08249].

- A2 PSICHIC chuẩn bị graph 315 giây, chạy 3 epoch và dùng VRAM peak 11.20 GiB. [Train report](../../../data/sair/results/interaction-v3-a2-train/report.json) · [Held-out report](../../../data/sair/results/interaction-v3-a2-eval/report.json)

- PSICHIC A2 so với A1 có ΔMAE 0,00951, CI 95% [-0,06109, 0,06810]. [Bootstrap](../../../data/sair/results/interaction-v3-a2-psichic-vs-a1/report.json)

- PSICHIC A2 so với LightGBM A2 có ΔMAE 0,03396, CI 95% [-0,00872, 0,07342]. [Bootstrap](../../../data/sair/results/interaction-v3-a2-psichic-vs-lightgbm/report.json)

Các kết quả trên thuộc pilot 100k một seed. Artifact vẫn ở trạng thái nghiên cứu.
<!-- sair-a1-a2-end -->

<!-- sair-a1-a2-verification-start -->
**Kiểm tra cuối pilot.** Đã đối chiếu checksum checkpoint, manifest và toàn bộ dự đoán với ID/nhãn khóa của validation, calibration và test cho cả hai lượt PSICHIC. MAE tính lại từ prediction test khớp báo cáo. Cả hai artifact có `admitted: false`.

| So sánh | Scientific gate |
|---|---|
| A1 PSICHIC so với A0 | Chưa đạt |
| A2 PSICHIC so với A1 | Chưa đạt |
| A2 PSICHIC so với A2 LightGBM | Chưa đạt |
<!-- sair-a1-a2-verification-end -->

<!-- sair-a1-a2-decision-start -->
### Quyết định sau benchmark 100k

So sánh từng PSICHIC với A0 ở cùng ngân sách top 30% và top 50%. Chênh lệch recall dùng 2.000 bootstrap ghép cặp theo cụm, với tập được chọn cố định. CI 97,5% ở từng mức điều chỉnh cho hai mức ngân sách. Thử thêm hai seed nếu một mức có cận dưới recall dương và cận trên CI 95% của ΔMAE so với A0 ≤ 0,01 pIC50. Kết quả áp dụng cho pilot trên split đã khóa.

| Model | ΔMAE so với A0 | CI 95% ΔMAE | Δ recall top 30% / 50% | Thêm seed |
|---|---:|---:|---:|---|
| A1 PSICHIC | +0.02747 | [-0.02821, +0.08249] | -2.53 [-16.93, +12.88] điểm % / -2.02 [-16.03, +10.86] điểm % | Dừng ở pilot |
| A2 PSICHIC | +0.03698 | [-0.00599, +0.07754] | -1.09 [-17.75, +19.80] điểm % / -1.93 [-18.40, +14.00] điểm % | Dừng ở pilot |

Giữ LightGBM A0 làm đối chứng nghiên cứu và dùng kết quả hiệu chỉnh ở mục 9 để chọn ngưỡng theo ngân sách chuyển tiếp.

[JSON quyết định](../../../data/sair/results/interaction-v3-a1-a2-screening-decision/report.json)
<!-- sair-a1-a2-decision-end -->

## 9. Hiệu chỉnh ngưỡng sàng lọc trên cluster-v2

Giữ nhãn active là pIC50 thực đo ≥ 7,0. Dùng checkpoint LightGBM A0 đã lưu và đối chiếu lại dự đoán test. Chọn ngưỡng trên calibration cho recall mục tiêu 70%, 75% và 80%. Trên test, báo recall, precision, số dòng chuyển tiếp và số active bỏ sót. Chạy thêm classifier nhị phân LightGBM với cùng đặc trưng và split nếu A0 có recall dưới 70% ở ngân sách top 50%. Top 50% là mốc so sánh nghiên cứu. Ngân sách vận hành thực cần được xác nhận riêng.

<!-- sair-screening-followup-start -->
**Trạng thái.** Đã hoàn tất đánh giá CPU.

| Model | Recall mục tiêu trên calibration | Ngưỡng score | Recall test | Precision test | Đi tiếp | Active bỏ sót |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM A0 | 70,00% | 6,3176 | 79,81% | 50,71% | 81.406 (65,29%) | 10.445 |
| LightGBM A0 | 75,00% | 6,2335 | 83,89% | 49,60% | 87.482 (70,17%) | 8.334 |
| LightGBM A0 | 80,00% | 6,1289 | 88,33% | 48,41% | 94.363 (75,69%) | 6.038 |
| LightGBM classifier | 70,00% | 0,3237 | 82,77% | 49,97% | 85.669 (68,71%) | 8.910 |
| LightGBM classifier | 75,00% | 0,3018 | 87,12% | 48,85% | 92.248 (73,99%) | 6.663 |
| LightGBM classifier | 80,00% | 0,2802 | 90,32% | 47,71% | 97.923 (78,54%) | 5.005 |

| Model | PR-AUC test | Recall top 30% | Recall top 50% |
|---|---:|---:|---:|
| LightGBM A0 | 0,57831 | 42,27% | 65,11% |
| LightGBM classifier | 0,57016 | 41,91% | 64,25% |

Classifier có recall thấp hơn A0 **0,86 điểm %** ở top 50%. CI 97,5% là **[−5,68, +4,13] điểm %**, tính qua 2.000 bootstrap ghép cặp theo cụm protein với tập được chọn cố định. Ở top 30%, chênh lệch là **−0,35 điểm %**, CI 97,5% **[−5,77, +5,18] điểm %**. Cả hai model đều dưới recall 70% khi chuyển tối đa 50% dòng test.

Ngưỡng test trong bảng được lấy từ calibration. Các tỷ lệ tính theo dòng ligand–target–assay. Trong ba ngưỡng A0 đã thử, **6,3176** có khối lượng chuyển tiếp thấp nhất và đạt recall test 79,81%. Dùng kết quả này làm mốc nghiên cứu nếu có thể chuyển tiếp khoảng 65% số dòng. Kết quả classifier một seed chưa cho thấy lợi ích ở cùng ngân sách.

[Kết quả JSON](../../../data/sair/results/interaction-v3-a0-screening-followup/report.json) · [Mã tái lập](../../../backend/predictor/research/sair/experiments/screening.py) · [Log](../../../data/sair/results/interaction-v3-a1-a2-run/screening.log)
<!-- sair-screening-followup-end -->

## 10. Phân tích active bị bỏ sót và pilot xếp hạng

So sánh trên validation cluster-v2 đã khóa, với nhãn active pIC50 ≥ 7,0 và ngân sách top 50% số dòng. A0 dùng model đã lưu. Độ tương đồng ligand là Tanimoto ECFP4 lớn nhất với ligand trong đúng tập train 100k. Pilot dùng cùng Morgan, RDKit và AAC như A0, với LambdaRank trên các nhóm target–assay có cả active và inactive. Test đã qua nhiều vòng và được giữ ngoài việc chọn cấu hình pilot này.

Trong bốn chiều phân tích, nhóm enzyme đóng góp phần thiếu lớn nhất theo họ protein, còn ChEMBL biochemical đóng góp nhiều nhất theo assay. Lỗi theo Tanimoto tập trung ở dải 0,4–0,7. Nhóm tương đồng dưới 0,4 vẫn đạt recall 75,71%. Các chiều dùng cùng tập dòng và có thể chồng lấp. Pilot chọn hướng target–assay vì 24.132 trong 24.315 active A0 bỏ sót nằm ở nhóm validation có cả active và inactive.

[Mã phân tích và pilot](../../../backend/predictor/research/sair/experiments/ranking.py) · [Mã tính Tanimoto](../../../backend/predictor/research/sair/experiments/exact_tanimoto.cpp)

<!-- sair-ranking-followup-start -->
A0 giữ được **47.184/71.499 active** ở top 50% validation, recall **65,99%**. Số active bỏ sót là **24.315**. Để đạt recall 70% ở cùng ngân sách cần giữ thêm **2.866 active**.

Cột cuối là phần chênh lệch recall so với mốc 70% do từng nhóm đóng góp. Giá trị dương cho biết nhóm bỏ sót nhiều hơn 30% active của nhóm đó. Các nhóm trong mỗi chiều cộng thành khoảng thiếu recall chung. Bảng hiển thị nhóm lớn nhất theo số active bỏ sót trong các chiều có nhiều nhóm.

| Chiều phân tích | Nhóm | Active | Bỏ sót | Recall | Tỷ trọng số bỏ sót | Phần thiếu (điểm %) |
|---|---|---:|---:|---:|---:|---:|
| Họ protein | `enzyme` | 12.930 | 9.495 | 26,57% | 39,05% | 7,85 |
| Họ protein | `kinase` | 35.402 | 7.754 | 78,10% | 31,89% | -4,01 |
| Họ protein | `other` | 13.390 | 4.068 | 69,62% | 16,73% | 0,07 |
| Họ protein | `phosphatase` | 3.441 | 1.712 | 50,25% | 7,04% | 0,95 |
| Loại assay | `BindingDB\|na` | 41.391 | 12.734 | 69,23% | 52,37% | 0,44 |
| Loại assay | `ChEMBL\|biochem` | 19.944 | 8.200 | 58,88% | 33,72% | 3,10 |
| Loại assay | `ChEMBL\|cell` | 9.801 | 3.192 | 67,43% | 13,13% | 0,35 |
| Loại assay | `ChEMBL\|homogenate` | 363 | 189 | 47,93% | 0,78% | 0,11 |
| Tanimoto ECFP4 | `[0.4,0.7)` | 27.100 | 11.459 | 57,72% | 47,13% | 4,66 |
| Tanimoto ECFP4 | `<0.4` | 29.652 | 7.201 | 75,71% | 29,62% | -2,37 |
| Tanimoto ECFP4 | `>=0.7` | 14.747 | 5.655 | 61,65% | 23,26% | 1,72 |
| pIC50 thực đo | `[7,7.5)` | 21.115 | 8.967 | 57,53% | 36,88% | 3,68 |
| pIC50 thực đo | `[8,9)` | 26.174 | 7.110 | 72,84% | 29,24% | -1,04 |
| pIC50 thực đo | `[7.5,8)` | 17.505 | 6.242 | 64,34% | 25,67% | 1,39 |
| pIC50 thực đo | `>=9` | 6.705 | 1.996 | 70,23% | 8,21% | -0,02 |

LambdaRank huấn luyện trên 90.569 dòng thuộc 2.300 nhóm target–assay có cả active và inactive. Các nhóm validation loại này chứa 24.132 dòng active A0 bỏ sót.

| Model | PR-AUC validation | Recall top 50% | Active giữ được |
|---|---:|---:|---:|
| LightGBM A0 | 0,59212 | 65,99% | 47.184 |
| LightGBM Ranker | 0,60792 | 65,35% | 46.728 |

Δ recall **-0,64 điểm %**, CI 95% **[-8,19, 7,86] điểm %** qua 2.000 bootstrap ghép cặp trên 238 cụm protein với tập được chọn cố định.

Giữ A0. Pilot xếp hạng chưa chứng minh cải thiện recall trên validation.

Với cùng 82.127 dòng được chọn, Ranker giữ thêm **2.013 active enzyme**. Số active giữ được giảm ở `other` (**−1.141**), GPCR (**−1.127**) và kinase (**−431**). Theo Tanimoto, Ranker giữ thêm **666** active ở dải 0,4–0,7 và giảm **972** active ở dải ≥ 0,7. Tổng chênh lệch là **−456 active**. Các số liệu theo nhóm mô tả cùng một phép so sánh trên validation.

[JSON đầy đủ](../../../data/sair/results/interaction-v3-ranking-pilot/report.json) · [Dữ liệu phân tích validation](../../../data/sair/results/interaction-v3-ranking-pilot/a0-validation-audit.parquet) · [Log](../../../data/sair/results/interaction-v3-a1-a2-run/ranking.log) · [Prediction validation](../../../data/sair/results/interaction-v3-ranking-pilot/predictions-validation.parquet)
<!-- sair-ranking-followup-end -->

## 11. Pilot deep learning cơ bản trên cluster-v2

So sánh MLP thường, two-tower concat và two-tower gated với LightGBM hồi quy L1 được fit trên cùng mẫu 25.000 dòng lấy từ train A1 100k. Cả bốn dùng Morgan ECFP4 bit, RDKit descriptors và protein length/AAC. Dùng đủ 164.255 dòng validation và 124.677 dòng test của cluster-v2. MLP dùng MaxAbsScaler fit trên train, AdamW và Smooth L1. Chọn checkpoint theo validation MAE và chọn kiến trúc DL theo recall validation với ngân sách top 50%. Test cluster-v2 đã được xem ở các vòng trước. Kết quả vòng này dùng để định hướng nghiên cứu.

<!-- sair-basic-dl-start -->
**Trạng thái.** Đã hoàn tất bốn lượt và đối chiếu lại dự đoán, ID, nhãn và chỉ số.

| Model | Validation MAE | Recall top 50% validation | Test MAE | PR-AUC test | Recall top 50% test | Fit (giây) |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM L1 | 1,00170 | 64,97% | 0,99764 | 0,56788 | 65,09% | 2,4 |
| MLP thường | 1,02478 | 61,49% | 1,02897 | 0,52558 | 62,79% | 3,4 |
| Two-tower concat | 1,03655 | 61,09% | 1,03446 | 0,51735 | 62,65% | 3,1 |
| Two-tower gated | 1,03644 | 61,22% | 1,03273 | 0,51926 | 62,94% | 3,0 |

Trong ba mạng, **MLP thường** có recall validation cao nhất. Chênh lệch so với LightGBM là **-3,48 điểm %**, CI 95% **[-10,12, 3,33] điểm %** từ 2.000 bootstrap ghép cặp theo cụm protein với tập được chọn cố định. CI chứa 0 nên lượt này chưa xác nhận cải thiện recall.

[JSON và bootstrap](../../../data/sair/results/basic-dl-cluster-pilot-25k/report.json) · [Mã tái lập](../../../backend/predictor/research/sair/experiments/basic_dl.py) · [Log](../../../data/sair/results/interaction-v3-a1-a2-run/basic-dl.log)
<!-- sair-basic-dl-end -->
