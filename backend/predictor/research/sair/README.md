# SAIR Activity Prediction

Pipeline nghiên cứu pIC50 từ SMILES và chuỗi protein. Bản đối chứng hiện tại là
**LightGBM A0 100k** (`lightgbm-morgan-aac`) trên MMseqs cluster-v2. Artifact A0
đang ở trạng thái nghiên cứu (`admitted: false`). App hiện phục vụ dự đoán độc
tính qua luồng riêng.

## Bắt đầu ở đâu

| Cần sửa hoặc tra cứu | File |
|---|---|
| Kiểm tra raw Parquet, làm sạch và gộp nhãn theo assay | [inspect_schema.py](inspect_schema.py), [prepare_phase1.py](prepare_phase1.py), [prepare_eda_pilot.py](prepare_eda_pilot.py) |
| Tạo cụm, khóa tập dữ liệu, checksum và lấy mẫu cố định | [protein_clusters.py](protein_clusters.py), [interaction_data.py](interaction_data.py), [dataset_io.py](dataset_io.py), [contracts.py](contracts.py) |
| Đặc trưng ligand và protein, cache ESM, phạm vi áp dụng | [features.py](features.py), [embeddings.py](embeddings.py), [applicability.py](applicability.py) |
| Cấu hình model, chạy benchmark và tính điểm | [models.py](models.py), [benchmark.py](benchmark.py), [metrics.py](metrics.py) |
| Baseline HGB lịch sử | [baseline.py](baseline.py) |
| PSICHIC A1/A2, graph và checkpoint | [interaction_v3.py](interaction_v3.py), [interaction_psichic.py](interaction_psichic.py) |
| Hiệu chỉnh ngưỡng và classifier, phân tích bỏ sót và Ranker, pilot DL cơ bản | [experiments/screening.py](experiments/screening.py), [experiments/ranking.py](experiments/ranking.py), [experiments/basic_dl.py](experiments/basic_dl.py) |
| Hợp đồng activity và chính sách chuyển sang toxicity | [activity_schemas.py](../../../control/src/toxagent/predictor/activity_schemas.py), [prioritisation.py](../../../control/src/toxagent/domain/prioritisation.py), [screening.py](../../../control/src/toxagent/domain/screening.py), [ADR](../../../../docs/adr/0013-activity-guided-screening-boundary.md) |

[Báo cáo kết quả](../../../../docs/internal/spec/SAIR_ACTIVITY_RUNS_AND_RESULTS_VI.md) ghi số liệu đã xác minh. [Runbook A0/A1/A2](../../../../docs/internal/spec/SAIR_INTERACTION_V3_RUNBOOK_VI.md) ghi điều kiện tái lập và tiêu chí đánh giá.

Luồng dữ liệu

```text
data/sair/raw/sair.parquet
  -> inspect_schema
  -> prepare_phase1
  -> Phase-1 parquet + manifest (exact-sequence hoặc MMseqs cluster-v2)
  -> benchmark / interaction_v3 / experiments
  -> research-only model artifact + metric report
```

## Môi trường

Từ repo root, cài dependencies và thêm thư mục research vào đường dẫn import.

```bash
python -m pip install -e 'backend/predictor[sair]'
export PYTHONPATH=backend/predictor/research
```

Các dependency SAIR là optional để production predictor không bắt buộc mang
theo stack xử lý Parquet và huấn luyện.

## Chạy benchmark hiện tại

Từ repo root, dùng cặp Parquet/manifest cluster-v2 đã khóa. Trỏ `SAIR_DATA` đến
thư mục chứa hai thư mục con `processed/` và `metadata/`. Chọn đường dẫn output
mới cho mỗi lượt chạy.

```bash
SAIR_DATA=/path/to/data/sair
python -m sair.benchmark \
  --phase1 "$SAIR_DATA/processed/phase1-cluster-v2.parquet" \
  --phase1-manifest "$SAIR_DATA/metadata/phase1-cluster-v2-manifest.json" \
  --out data/sair/results/repro-a0-100k \
  --models lightgbm-morgan-aac --train-limits 100000 --seed 17 --bootstrap 1000

python -m sair.interaction_v3 freeze \
  --phase1 "$SAIR_DATA/processed/phase1-cluster-v2.parquet" \
  --manifest "$SAIR_DATA/metadata/phase1-cluster-v2-manifest.json" \
  --out data/sair/results/repro-a1-rows --train-rows 100000 --evaluation-rows 0
```

Để tái chạy ba thử nghiệm hạ nguồn, dùng thư mục A1 đã khóa và thư mục A0 có
`benchmark_report.json`, artifact `.joblib` và predictions `.npz` tương ứng.
`--out` phải là thư mục mới. Dùng artifact từ nguồn đáng tin cậy khi nạp joblib.

```bash
A1_ROWS=data/sair/results/repro-a1-rows
A0_RUN=data/sair/results/repro-a0-100k

python -m sair.experiments.screening \
  --rows "$A1_ROWS" --baseline "$A0_RUN" --out data/sair/results/repro-screening

SAIR_SCRATCH=$(mktemp -d)
g++ -std=c++17 -O3 -march=native -fopenmp \
  backend/predictor/research/sair/experiments/exact_tanimoto.cpp \
  -o "$SAIR_SCRATCH/exact-tanimoto"
OMP_NUM_THREADS=6 python -m sair.experiments.ranking \
  --rows "$A1_ROWS" --baseline "$A0_RUN" --tanimoto "$SAIR_SCRATCH/exact-tanimoto" \
  --out data/sair/results/repro-ranking

python -m sair.experiments.basic_dl \
  --rows "$A1_ROWS" --out data/sair/results/repro-basic-dl
```

## Chuẩn bị dữ liệu và chạy baseline HGB

Ví dụ này tạo split theo exact-sequence bằng ETL hiện tại rồi chạy HGB.
Để đối chiếu A0, dùng bộ cluster-v2 đã khóa ở phần trên.

Revision và checksum của raw Parquet đã dùng

- revision: `8ab398166696ea8387fe099e925bfc76da319b60`
- SHA-256: `10f76e8c9baf6ebd43d9a1bbab97c07a8e6da16311f8990db3e9635bb928ab28`

```bash
python -m sair.inspect_schema \
  --dataset data/sair/raw/sair.parquet \
  --out data/sair/metadata/sair-schema-report.json \
  --dataset-version 8ab398166696ea8387fe099e925bfc76da319b60

python -m sair.prepare_phase1 \
  --source data/sair/raw/sair.parquet \
  --output data/sair/processed/phase1_pairs.parquet \
  --manifest data/sair/metadata/phase1-manifest.json \
  --dataset-revision 8ab398166696ea8387fe099e925bfc76da319b60 \
  --dataset-sha256 10f76e8c9baf6ebd43d9a1bbab97c07a8e6da16311f8990db3e9635bb928ab28 \
  --max-label-span 1.0 \
  --split-salt toxagent-sair-exact-sequence-example

python -m sair.baseline \
  --phase1 data/sair/processed/phase1_pairs.parquet \
  --phase1-manifest data/sair/metadata/phase1-manifest.json \
  --artifact data/sair/artifacts/sair-descriptor-hgb-b0.joblib \
  --report data/sair/metadata/sair-descriptor-hgb-b0-report.json
```

Tất cả output nằm dưới `data/`, đã được Git ignore. Manifest và report chứa
checksum để phát hiện input hoặc artifact không khớp.

## Kiểm thử

Chạy từ repo root với `pytest` trong môi trường research, hoặc cài thêm extra `dev`.

```bash
python -m pytest backend/predictor/tests/unit/test_sair_*.py
```
