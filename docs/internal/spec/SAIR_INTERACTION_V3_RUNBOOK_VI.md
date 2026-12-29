# SAIR-Interaction v3 — runbook tái lập

**Trạng thái hiện tại.** A0, smoke PSICHIC, A1 100k và hai lượt A2 100k đã hoàn tất trên MMseqs cluster-v2. A2 gồm LightGBM và PSICHIC trên cùng mẫu train đã lọc. Giữ A0 làm baseline và dừng PSICHIC ở pilot một seed. [Báo cáo kết quả](SAIR_ACTIVITY_RUNS_AND_RESULTS_VI.md#8-a1-và-a2-trên-cluster-v2-100k-train) · [Danh mục mã nguồn SAIR](../../../backend/predictor/research/sair/README.md)

## 1. Phạm vi và giả thuyết

| Hướng | Vai trò |
|---|---|
| PSICHIC | Run chính. So sánh học tương tác ligand motif–protein residue cluster với LightGBM trên đúng cùng dữ liệu. |
| CS-DTA-inspired | Đối chứng khi cần giải thích tín hiệu. Giữ cùng các encoder trong phép so sánh nội bộ, chạy đầu dự đoán gộp vector và đầu attention để tách đóng góp tương tác. |
| Assay-aware curation | Thí nghiệm riêng trên tập train, áp dụng cùng quy tắc cho LightGBM và PSICHIC. |
| PCIM-DTA-inspired gating | Ablation sau khi backbone cho tín hiệu. Bản PCIM-DTA đầy đủ dùng conformer 3D, ngoài phạm vi run đầu. |
| BALM-style PEFT | Hướng sau cho pretrained encoders. Đánh giá đóng góp riêng khi frozen encoder không đủ hoặc cần kiểm chứng hiệu quả adaptation. |

ESM pilot cũ dùng mean pooling + PCA. PSICHIC gốc giữ embedding 1.280 chiều ở từng residue từ ESM-2 650M và xây graph từ predicted contacts. Kết quả Davis/KIBA/BindingDB-Kd trong các paper dùng nhãn và split khác SAIR pIC50. Mục tiêu **MAE ≤ 0,85, RMSE ≤ 1,10, R² ≥ 0,30, Spearman ≥ 0,55** là mốc nghiên cứu dài hạn. [PSICHIC](https://github.com/huankoh/PSICHIC) · [CS-DTA](https://doi.org/10.3389/fchem.2026.1834317) · [PCIM-DTA](https://doi.org/10.1093/bioinformatics/btag646) · [BALM](https://github.com/meyresearch/BALM)

PSICHIC regression kiểm tra giả thuyết học tương tác ở cấp residue. Pilot MLP cơ bản dùng Morgan, RDKit và AAC đã hoàn tất và có kết quả ở mục 11 của báo cáo. MLP với cache ESM-2 35M và PEFT là những cấu hình nghiên cứu riêng.

## 2. Đầu vào và provenance phải chốt trước run

- **Frozen dataset** nằm tại `processed/phase1-cluster-v2.parquet` bên dưới `SAIR_DATA`. SHA-256 đã đối chiếu với manifest và benchmark 100k là `1d236ea65ea71f7ff0cbdbbc5e498d101a98a979ce188c16373f8717f81a0b90`.
- Manifest nằm tại `metadata/phase1-cluster-v2-manifest.json` bên dưới `SAIR_DATA`. Cluster map là `protein-clusters-mmseqs2-18-id30.json` cùng thư mục, kèm `.manifest.json`. SHA-256 map theo manifest là `ca30e08fbe0883ef8b9e12eeb8b7655fdb6d1c2775a288e3a7367ae832b876a7`. MMseqs2 chỉ cần khi tái dựng cụm hoặc thêm protocol mới.
- Giữ nguyên **1.088.467 train, 164.255 validation, 149.056 calibration, 124.677 test** sau lọc `training_eligible`. Manifest có 5.149 normalized sequences, 2.243 clusters và zero crossing. Nếu checksum lệch hoặc mất artifact, dừng phép so sánh với benchmark cũ cho đến khi xác định nguyên nhân. Split tái tạo với rule khác cần ID riêng.
- Khóa danh sách `activity_row_id` cho từng split và cỡ pilot. Lấy đúng sample của runner với `stable_sample`, salt `sair-sequence-benchmark-v1:17:100000` và seed lấy mẫu 17. Hash danh sách ID, label và group để đối chiếu baseline, PSICHIC và các seed huấn luyện. Giữ tập validation/calibration/test cố định. Khi smoke phải giới hạn tập đánh giá, ghi rõ số dòng và quy tắc chọn riêng.
- Dùng `standardized_smiles`, `protein_sequence`, `pic50_median` và `protein_split_group`. Giữ target/family/assay context để audit và chấm metric. Mapping thẳng từ ID về prediction, tránh join theo SMILES đơn lẻ. Kiểm tra null, finite, duplicate, ordering, normalize sequence và protein/cluster crossing trước khi fit.
- Dùng kiến trúc PSICHIC với ESM cố định và graph backbone/head **huấn luyện từ khởi tạo ngẫu nhiên trên SAIR** cho so sánh chính. Ghi revision/nguồn ESM và checksum trọng số. Checkpoint supervised có sẵn chỉ dùng cho một phép thử transfer riêng sau khi kiểm tra nhãn, provenance và overlap theo ligand connectivity/scaffold, sequence/cluster, cặp ligand–target và assay/source. Nếu thiếu dữ liệu để audit overlap, chỉ báo transfer dạng thăm dò.

## 3. Môi trường và preflight

Pilot đã chạy trên RTX 3090 24 GiB. Kiểm tra VRAM và dung lượng đĩa trước mỗi lượt. Dùng Python, CUDA, PyTorch, PyG extensions, RDKit và `fair-esm` tương thích. Kiểm tra import bằng đúng interpreter dùng để chạy. [Mã nguồn PSICHIC](https://github.com/huankoh/PSICHIC)

Với 2.941.321 residue của 5.149 sequence, tensor embedding FP16 1.280D khoảng **7,01 GiB**. Dense contact maps FP32 cần thêm khoảng **8,50 GiB** nếu giữ toàn bộ. Đây là kích thước dữ liệu thuần, chưa bao gồm ligand graphs, file tạm, checkpoint, GPU activations và overhead. Cache theo ligand/sequence identity, shard theo tài nguyên, lưu edge list thưa, ghi version/key và cho phép tiếp tục từ shard đã xác minh. Cache ESM-2 35M mean-pooled dùng được cho đối chứng MLP hiện hữu. PSICHIC gốc cần cache residue/contact riêng. [Tiền xử lý protein upstream](https://raw.githubusercontent.com/huankoh/PSICHIC/main/utils/protein_init.py)

## 4. Các bước chạy và điểm dừng

| Run | Cấu hình | Mục đích và điều kiện |
|---|---|---|
| **A0** | LightGBM bit-Morgan 100k | Tái lập baseline trên đúng 100k rows. Mốc lịch sử validation MAE **0,9907**, test MAE **0,9990**, R² **0,1493**, Spearman **0,3837**. Chạy thêm đánh giá ngưỡng trên calibration cluster-v2. |
| **Smoke** | PSICHIC regression, 5k–10k train | Dùng dữ liệu quen thuộc với adapter, thử train và reload. Ghi preprocessing failure rate, snapshot tài nguyên, VRAM/RSS đỉnh, cache bytes, thời gian/epoch, inference throughput. Đo riêng chuỗi dài. Chốt batch, precision và ngân sách 100k từ các phép đo. |
| **A1** | PSICHIC gốc, 100k, nhãn v2 | ESM frozen, một đầu hồi quy. Dùng loss hồi quy mặc định MSE của upstream cho run chính và ghi đầy đủ auxiliary clustering/regularization của backbone. Huber chỉ đưa vào phép thử riêng nếu cần. Chọn checkpoint theo validation. Dùng tối thiểu 3 seed huấn luyện cho cấu hình xác nhận đã chốt, với danh sách train IDs cố định. |
| **A2** | LightGBM và PSICHIC, train đã qua assay curation | Hai model dùng đúng cùng danh sách train được lọc hoặc quy đổi nhãn theo cùng policy. So song song với A0/A1. Nếu số dòng giảm đáng kể, thêm đối chứng train chưa lọc cùng cỡ để ước lượng ảnh hưởng của lượng dữ liệu. Giữ nguyên validation/calibration/test frozen, báo coverage và phân bố mẫu bị loại. |
| **A3, tùy kết quả** | Đối chứng interaction | Ưu tiên phép so sánh cùng encoder và dữ liệu, thay riêng đầu gộp vector bằng interaction. Wrapper concat/gated hiện hữu là một đối chứng chi phí thấp nếu dùng cache 35M và metric cùng split. Attention một chiều, conditional gating và PEFT là các ablation riêng. |
| **Full, có điều kiện** | Candidate đã chốt + baseline full | Mở khi validation cho tín hiệu và chi phí khả thi. Chấm primary test theo protocol frozen. Mốc đối chứng lịch sử full là **MAE 0,9960**, **R² 0,1549**, **Spearman 0,3974**. |

Lệnh tái chạy A0 và tạo tập A1 nằm trong [README SAIR](../../../backend/predictor/research/sair/README.md#chạy-benchmark-hiện-tại).

CLI A0 xuất metric test cùng report. Khi chọn cấu hình, dùng validation. CLI PSICHIC tách chuẩn bị dữ liệu, train/validation và đánh giá cuối. Các mốc cluster-v2 là benchmark lịch sử. Xác nhận cho release cần một held-out view độc lập, chẳng hạn scaffold/double-cold.

## 5. Checklist khi mở một lượt chạy mới

1. **Adapter SAIR sang PSICHIC.** Kiểm tra trường và hash, xuất bảng ID và split đã khóa, chuẩn hóa đầu vào giống pipeline cũ. Chốt quy tắc chunk/merge chuỗi dài và tracking coverage. Graph preprocessing lỗi được ghi theo ID và lý do. Báo metric trên tập chung cho mọi model, tỷ lệ bao phủ trên tập frozen đầy đủ và mẫu bị thiếu theo family. Trường hợp độ phủ khác biệt phải giải trình trước gate.
2. **Feature cache và training.** Ligand graph dùng atom/bond/motif từ SMILES. Protein graph dùng residue features và predicted contacts. Khóa revision, kích thước embedding, chế độ precision, graph schema, cache manifest và chiều input của config. Pin optimizer/config, seed, batch, checkpoint criterion và resume state. Đo dải chuỗi dài đến khoảng 2.000 residue và kiểm tra ánh xạ residue sau chunking. Phiên bản 35M chỉ được ghi là ablation riêng.
3. **Assay curation dùng cho A2.** Kiểm tra duplicate do pose và tương thích source/assay/construct trước khi aggregate. Raw parquet có `source`, `assay`, `description`, `potency` và `pIC50`. Hai cột riêng `assay_id` và `measurement_relation` chưa có, nên chỉ xử lý nhãn censored khi provenance đủ để khôi phục quan hệ và đơn vị. Giữ phép đo dạng giới hạn ở nhóm riêng hoặc dùng loss có xử lý censoring sau validation, đồng thời kiểm tra quy ước dấu khi đổi sang pIC50. Chốt quy tắc trên train, ghi mã lý do lọc, báo retained fraction theo target/family/source/assay và so sánh trên cùng held-out rows. Chỉ đưa assay làm input nếu inference có context tương ứng.
4. **Adapter đánh giá.** Dùng `sair.metrics` và output hợp đồng chung với LightGBM. Lưu prediction đã căn theo row ID trên validation/calibration/test, nhãn thật, group, target/family/assay, score và trạng thái ngoài miền hoặc lỗi. Tính paired bootstrap 1.000 lần theo protein cluster, báo kết quả từng seed và độ dao động. Fit conformal interval riêng trên calibration và báo empirical coverage, width cùng subgroup/OOD diagnostics.
5. **Kiểm thử trước khi mở 100k.** Bắt mismatch hash/split, ID trùng, graph lỗi, chuỗi dài, missing labels, score không hữu hạn, preprocessing cache sai version và prediction order bị lệch. Chạy synthetic nhỏ, rồi chạy thật với train/validation trên smoke. So prediction trước/sau reload trong tolerance đã ghi. Kiểm tra bất biến là calibration không được dùng chọn model và test không được dùng chọn ngưỡng.

## 6. Screening protocol và tiêu chí quyết định

- **Nhãn nghiên cứu** là pIC50 thực đo ≥ 7,0. **Ngưỡng score** được chọn riêng cho mỗi model trên calibration tập frozen. Báo điểm vận hành theo recall mục tiêu 0,70/0,75/0,80 cùng recall tại ngân sách top 30% và 50% dòng chuyển tiếp, với quy tắc xử lý đồng điểm cố định. Báo precision, PR-AUC, ROC-AUC, số active bỏ sót, confusion counts, enrichment và số/tỷ lệ chuyển tiếp. Top-k xếp hạng và cutoff cố định khi serving cần ghi tách riêng.
- Benchmark ghi global MAE/RMSE/R²/Pearson/Spearman, target macro, family macro, worst-family, assay, activity-cliff direction/delta MAE, per-target ranking và similarity/OOD. Đối chiếu precision/recall giữa các family ở cùng ngân sách. Điểm ngưỡng **6,441** trong báo cáo cũ là mốc riêng của EDA exact-sequence.
- **Gate mở rộng tham khảo:** validation MAE giảm ít nhất 1% so với đối chứng cùng cỡ train, đồng thời kiểm tra ranking và family trên validation, xem độ ổn định qua seed rồi mới quyết định full. Gate này và ngân sách CPU/GPU cần ghi trước khi vào run.
- **Gate xác nhận nghiên cứu:** target macro MAE giảm ≥ 5%, paired CI95 của test MAE delta (candidate − baseline) có cận trên < 0, R² và Spearman toàn cục không giảm, worst-family MAE tăng ≤ 10%. Ghi thất bại theo từng điều kiện. Mục tiêu screening cần được đánh giá riêng với trade-off về số dòng đi toxicity. Artifact chỉ chuyển trạng thái sau quy trình admission.

## 7. Đầu ra cần bàn giao và ranh giới tích hợp

Mỗi run cần có cấu hình và version môi trường, frozen row manifest và data SHA, log/timing/peak memory, tóm tắt coverage/lỗi, metrics JSON, predictions theo split, model checkpoint, ngưỡng calibration và quyết định theo gate. Ghi checksum và cách tái lập. Artifact research mang `admitted: false`. Báo cáo kết quả cần phân biệt smoke, pilot 100k, full và các phép ablation/transfer.

Activity predictor và hERG/Tox21 có hợp đồng riêng. Sau scientific review, workflow production còn cần registry/provenance, artifact verification và prediction parity, activity provider/API, policy theo target/assay có phiên bản, persistence, worker idempotent, integration tests và UI/report. Khi uncertainty cao, OOD hoặc lỗi model, ghi `REVIEW` hoặc trạng thái lỗi theo policy. Toxicity bị bỏ qua là `not_run`. [ADR về workflow](../../adr/0013-activity-guided-screening-boundary.md)

Luồng dự kiến sau admission gồm `POST /v1/activity/predictions`, tạo/xem screening qua `POST /v1/screenings` và `GET /v1/screenings/{screening_id}`, rồi tiếp tục qua `POST /v1/screenings/{screening_id}/continue-to-toxicity`. Control plane điều phối hai snapshot liên kết. Quyết định tiếp tục ở trạng thái `REVIEW` hoặc `LOW_PRIORITY` cần policy/override có actor và lý do. UI, report và observability cần phân biệt trạng thái hoàn thành, lỗi và bỏ qua. Việc public API phụ thuộc kết quả benchmark và quy trình admission riêng.

## 8. CLI triển khai vòng đầu

`interaction_data.py` khóa từng tập bằng SHA-256. `interaction_psichic.py` dùng graph, ESM và backbone của [PSICHIC tại commit đã pin](https://github.com/huankoh/PSICHIC/tree/cc445aa28d044c6212023705208b1a7704a00622). `interaction_v3.py` tách train/validation khỏi đánh giá cuối. Backprop dùng MSE cộng loss phụ của PSICHIC. Checkpoint tốt nhất được chọn theo validation MAE và so prediction sau khi tải lại. Graph lỗi làm dừng run và lưu row ID cùng nguyên nhân.

Lệnh dưới đây tái tạo smoke. Các thư mục output phải mới. Dùng một checkout upstream sạch và hai file ESM-2 chính thức cùng tên `esm2_t33_650M_UR50D.pt` và `esm2_t33_650M_UR50D-contact-regression.pt`. CLI xác minh checksum của cả hai file. Môi trường lần chạy đầu là Python 3.10, Torch 2.4.0+cu121, PyG 2.7.0, torch-scatter 2.1.2+pt24cu121, torch-sparse 0.6.18+pt24cu121, fair-esm 2.0.0 và RDKit 2025.09.6. Các import của upstream còn cần Biopython, lifelines và reprint. Trỏ `PSICHIC_DEPENDENCIES` đến thư mục dependency riêng nếu không cài vào env.

Lấy checkout tại commit đã pin. Các phiên bản bổ sung đã dùng là Biopython 1.85, lifelines 0.30.0, reprint 0.6.0, colorama 0.4.6, readchar 4.2.1, autograd 1.7.0, autograd-gamma 0.5.0, formulaic 1.1.1, interface-meta 1.3.0 và wrapt 1.17.2. [Trọng số ESM-2 650M](https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt) · [Contact regression](https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t33_650M_UR50D-contact-regression.pt)

```bash
SAIR_DATA=/path/to/data/sair
SAIR_PYTHON=python
PSICHIC_ROOT=/path/to/psichic-checkout
PSICHIC_DEPENDENCIES=/path/to/psichic-dependencies
SAIR_FEATURES=data/sair/features/interaction-v3
SAIR_RESULTS=data/sair/results/interaction-v3-repro
export PYTHONPATH="backend/predictor/research:$PSICHIC_DEPENDENCIES"

"$SAIR_PYTHON" -m sair.interaction_v3 freeze \
  --phase1 "$SAIR_DATA/processed/phase1-cluster-v2.parquet" \
  --manifest "$SAIR_DATA/metadata/phase1-cluster-v2-manifest.json" \
  --out "$SAIR_RESULTS/rows" --train-rows 5000 --evaluation-rows 500

"$SAIR_PYTHON" -m sair.interaction_v3 baseline-validation \
  --rows "$SAIR_RESULTS/rows" --out "$SAIR_RESULTS/lightgbm"

"$SAIR_PYTHON" -m sair.interaction_v3 train \
  --rows "$SAIR_RESULTS/rows" --upstream "$PSICHIC_ROOT" \
  --weights "$SAIR_FEATURES/weights" --cache "$SAIR_FEATURES/proteins" \
  --out "$SAIR_RESULTS/psichic" --epochs 3 --patience 2 --batch-size 4 --seed 17
```

`evaluate` nhận `--rows`, `--upstream`, `--weights`, `--cache`, `--checkpoint` trỏ đến `best.pt` và một `--out` mới. Có thể truyền đồng thời `--baseline-predictions` và `--baseline-report` từ `sair.benchmark` để tính paired bootstrap và scientific gate trên cùng protocol.

### Tái lập A1/A2 100k

1. Chạy `freeze` với `--train-rows 100000 --evaluation-rows 0` để tạo A1. Dùng batch 16 cho `train` và `evaluate`. Lượt lịch sử dùng seed 17, tối đa 3 epoch và patience 2. Khi đánh giá A1, trỏ `--baseline-predictions` và `--baseline-report` vào `predictions-lightgbm-morgan-aac-n100000.npz` và `benchmark_report.json` của A0.
2. Tạo tập A2 bằng `curate-assay --phase1 <parquet> --rows <a1-rows> --out <a2-rows> --max-span 0.5`. Curation giữ nguyên các tập đánh giá và lấy lại đủ 100.000 dòng train.
3. Chạy `baseline-evaluate` trên A2 để có đối chứng LightGBM. Chạy `train` và `evaluate` trên A2 để có kết quả PSICHIC. Mỗi lệnh ghi vào thư mục riêng.
4. Dùng `compare --candidate <held-out-candidate> --reference <held-out-reference> --out <comparison>` để đối chiếu các prediction calibration/test có cùng ID và nhãn.

`best.pt` dùng để chạy `evaluate` riêng. Nếu train bị ngắt, cần chạy lại bước train vì checkpoint chỉ lưu trọng số tốt nhất. [Kết quả A1/A2](SAIR_ACTIVITY_RUNS_AND_RESULTS_VI.md#8-a1-và-a2-trên-cluster-v2-100k-train)
