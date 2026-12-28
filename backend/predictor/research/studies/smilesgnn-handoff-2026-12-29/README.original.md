# SMILESGNN — gói bàn giao từ session Codex mới nhất (2026-12-29)

Gói này gom kết quả của session Codex `01a2bd23-15f7-7ae0-ad96-8adcf68efcdc` ("Tổng kết kết quả v7", cwd `/home/mluser/BRT-FDA/MinhQuang/smilesgnn`, 2026-12-28 23:52 → 2026-12-29 01:51 KST) để mang về máy chính. Chỉ có kết quả đã lưu, script và checkpoint tiền huấn luyện. Phần dữ liệu lớn và 180 checkpoint tinh chỉnh không nằm trong gói (xem mục 4).

## 1. Session đó đã làm gì

1. **Tổng kết v7** sau khi `joint` và `p1` chạy xong (180 mô hình, chỉ dùng validation và CV trong train): v7 không vượt RF và không vượt v6.
2. **Cứu vãn v7 trên CV nội bộ** (`smilesgnn-v7/runs/rescue_cv_2026-12-29/`): tinh chỉnh P1b/P1d dài hơn (16 epoch), BCE cân bằng nhãn dương cho Tox21, đầu đọc theo tác vụ, truy vấn pooling chung, ghép với RF, rồi lặp lại trên một phân hoạch scaffold thứ hai trong cùng tập train.
3. **Dựng master discrimination table** (`master-discrimination-2026-12-29/`): gom metric từ log và dự đoán đã lưu của v3–v7 và các checkpoint phục vụ (ChemBERTa, PubChem, MolFormer), tính AUROC/AP và hạng trong từng cohort. Script dựng bảng không huấn luyện lại mô hình nào.

Bản đọc được của cuộc trò chuyện: [session/codex-session-01a2bd23-transcript.md](session/codex-session-01a2bd23-transcript.md).

## 2. Kết quả chính (CV scaffold trong train, 3 seed, không dùng test đóng băng và không dùng tập hERG ngoài)

| | hERG AUROC (5 fold) | Tox21 AUROC (3 fold) |
|---|---:|---:|
| RF | 0,8395 | 0,7821 |
| v7 P1d gốc | 0,8296 | 0,7611 |
| v7 P1b 16 epoch (hERG) / P1b cân bằng (Tox21) | 0,8396 | 0,7865 |
| RF + P1b (cấu hình mới), trung bình 50/50 | 0,8531 | 0,8057 |

Trên phân hoạch scaffold thứ hai: hERG `P1b + P1d` (6 mô hình) 0,8437 so với RF 0,8375; Tox21 đầu đọc theo tác vụ 0,7707 so với RF 0,7455.

Master table, hạng dẫn đầu từng cohort theo AUROC: hERG frozen test v5 `S_b1` 0,8951; Tox21 frozen test v5 improved base + level 2 0,7954; ClinTox CTS5 RF-MACCS 0,8070; hERG ngoài ChEMBL37 v4 `S_bn1` 0,6996. Các cohort CV của v7 là cohort riêng.

## 3. Phải đọc trước khi dùng các con số này

- **Chọn cấu hình và chấm điểm trên cùng các fold CV.** Các cấu hình "cứu vãn" (16 epoch, BCE cân bằng, đầu đọc theo tác vụ) được chọn trên chính các fold này, nên điểm lạc quan. Phân hoạch thứ hai dùng chung tập train nên chỉ là kiểm tra lặp, không phải dữ liệu độc lập. Khoảng bootstrap của các chênh lệch nhỏ (ví dụ P1d so với RF trên hERG, +0,0024) chứa 0.
- **Chưa có test đóng băng hay hERG ngoài cho v7 cứu vãn.** Cần xác nhận trên test trước khi nêu kết luận.
- **Chưa chạy `comparisons`** (5 chế độ tiền huấn luyện khác và đối chứng khởi tạo ngẫu nhiên). Chưa quy được lợi ích cho tiền huấn luyện chung. Có một đối chứng nhỏ: P1b khởi tạo từ checkpoint `joint` hơn P1b khởi tạo ngẫu nhiên 0,027 AUROC trên hERG (5/5 fold), nhưng chưa thay thế được `comparisons`.
- **Hạng chỉ có nghĩa trong từng cohort.** Không so hạng giữa cohort CV, frozen test, external và ClinTox. Điểm ClinTox 0,9993 trên split gốc nằm ở tab chẩn đoán định dạng, ngoài hạng CTS5.
- v7 và v6 khác nhau ở bộ lọc ZINC và chi tiết huấn luyện, nên so v7 với v6 chưa khớp tuyệt đối.

## 4. Nội dung gói và cách ghép vào máy chính

Giải nén **ở thư mục gốc workspace** của máy chính. Các thư mục anh em phải nằm cạnh nhau, vì `master-discrimination-2026-12-29/build_data.py` tìm nguồn theo `ROOT = thư mục cha` (`smilesgnn-v6`, `smilesgnn-v7`, `v3-cases-run`, `checkpoint-eval-2026-12-28`, `checkpoint-inventory-run`, `explainer-run`).

```
README.md, MANIFEST.sha256
session/                         bản đọc được của session Codex
master-discrimination-2026-12-29/  Master_Discrimination_Ranking.xlsx, master_discrimination.csv,
                                   leaderboard.csv, per_task_*.csv, paired_comparisons.csv, checkpoint_*.csv,
                                   build_data.py, build_workbook.py
smilesgnn-v6/                    toàn bộ (code, REPORT.md, PROPOSAL.md, tables, cv, out, bridge) — v7 import model.py
                                 của v6 và dùng lại các fold CV của v6
smilesgnn-v7/
  *.py, run.sh, README.md        code và hướng dẫn chạy v7
  data/                          json, vocab, zinc_clean.smi (11 MB)
  runs/joint.log, p1.log         log hai đợt chạy
  runs/full/scores.csv, cv_mean.csv
  runs/full/joint_s0/            last.pt (24 MB, checkpoint tiền huấn luyện chung) + history.json
  runs/rescue_cv_2026-12-29/     toàn bộ kết quả cứu vãn: CSV, dự đoán theo fold (.npz), code, protocol.json
    codex_tmp_scripts/           pilot.py, audit.py, context_*.py, repartition_*.py, *_readout_*.py ...
```

`smilesgnn-v7/run.sh` gọi Python của `../v3-cases-run/smilesgnn-v3-cases/.venv`, nên muốn chạy lại v7 ở máy chính cần có thư mục đó cạnh `smilesgnn-v7/`.

`codex_tmp_scripts/` là bản sao các script gốc của Codex, vốn chỉ nằm ở `/tmp/smilesgnn-rescue.yFzIXKeS` (mất khi máy khởi động lại). Chúng được chép nguyên văn và chưa chạy lại ở máy khác; có thể cần sửa đường dẫn `/tmp/...` và đường dẫn tới `.venv` của `smilesgnn-v3-cases`. Một phần (`repartition_cv.py`, `pilot.py`, `task_readout_pilot.py`, ...) cũng nằm trong `rescue_cv_2026-12-29/.../repartition_cv/code/`.

**Không có trong gói:**

| Thành phần | Kích thước | Vì sao bỏ / lấy lại thế nào |
|---|---:|---|
| `smilesgnn-v7/data/*.npz` (zinc, herg/tox21 train/val) | ~1,2 GB | `./run.sh check` trong `smilesgnn-v7/` chạy `corpus.py`, `features.py` rồi test. Cần nguồn ZINC và dữ liệu v3 ở máy chính |
| `smilesgnn-v7/runs/full/downstream/*.pt` (180 checkpoint tinh chỉnh) | 1,2 GB | Chạy lại `run.sh p1` hoặc `run.sh joint` (tiếp tục được từ checkpoint) |
| `smilesgnn-v7/runs/smoke/` | 411 MB | Chỉ là lần chạy thử |
| `v3-cases-run/`, `explainer-run/` | 5,6 GB, 1,8 GB | Không thuộc session này; master table đọc chúng làm nguồn |
| `checkpoint-eval-2026-12-28/` | 10 MB | Từ session trước, chưa gói ở đây (checkpoint-inventory đã có zip riêng từ trước) |
| File rollout `.jsonl` thô của Codex | 3,7 MB | Đã thay bằng bản đọc được; file gốc ở `~/.codex/sessions/2026/12/28/` |

Kiểm tra toàn vẹn sau khi giải nén: `sha256sum -c MANIFEST.sha256` (chạy trong thư mục `smilesgnn-codex-handoff-2026-12-29/`).
