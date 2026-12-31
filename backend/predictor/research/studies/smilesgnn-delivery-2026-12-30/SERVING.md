# Triển khai: dùng mô hình nào, ở endpoint nào

Mọi mô hình gọi qua `serve/smilesgnn_service.py` (`SmilesGNNService().predict(endpoint, smiles, model=None)`). Cài môi trường theo `requirements.lock.txt`, rồi chạy `python serve/selftest.py` để xác nhận (phải in `PASSED`).

| Endpoint | Mô hình mặc định | Vì sao | Điểm tham chiếu (test đóng băng) | Đầu vào |
|---|---|---|---|---|
| hERG | `C8 + GP2` | không cần RF hay bảng descriptor lúc suy luận; ngang nhóm đầu | AUROC 0.889 (hạng 2/20; RF + C8 0.890; RF 0.884; mạng đơn `C8` 0.873) | SMILES canonical |
| Tox21 | `RF + TRcnn` | tốt nhất bảng, ngang RF | macro AUROC 0.785 đến 0.788 (RF 0.780; `TRcnn` 0.774) | SMILES canonical |
| ClinTox | `P1d_joint_comp_aug` | cao nhất trên CV `cts5` | CV AUROC 0.780 (một lần chạy; RF 0.750); **chưa xác nhận ngoài** | SMILES; dịch vụ tự chuẩn hóa |

Mô hình khác dùng được qua tham số `model`: hERG `C8`, `KD8`, `RF`, `GP2`, `RF + C8`, `KD8 + GP2`; Tox21 `TRcnn`, `RF`, `GP2_ICM`; ClinTox `P1d_joint_std`, `RF`, `GP2`. Trên hERG và Tox21 các lựa chọn đầu bảng ngang nhau về thống kê (xem `results/LEADERBOARD.md`), nên chọn theo ràng buộc vận hành: `C8 + GP2` không cần RF; `RF + C8` đơn giản nhất nhưng cần tính 217 descriptor.

## Đầu ra
- hERG, ClinTox: `score` (điểm thô), `probability` (Platt, chạy từ `checkpoints/decision/*.json`), `label` (ngưỡng Youden), `threshold`.
- Tox21: `tasks` gồm 12 tác vụ, mỗi tác vụ có `score`, `probability`, `threshold`, `label`.
- SMILES lỗi: `valid: false` và `error`, không bao giờ ném ngoại lệ cả lô.

## Hiệu chuẩn và ngưỡng (khác với các checkpoint production hiện có ở một điểm)
- hERG: làm theo quy trình của production. CV 3 fold nhóm theo scaffold trên train+val (10.755 phân tử), dự đoán out-of-fold của `C8`, `RF`, `GP2`, `RF + C8`, `C8 + GP2`; Platt và ngưỡng Youden, kèm `cv_thresholds` và `cv_holdout_youden_j_mean/std`. Youden J trên fold giữ lại: `C8 + GP2` 0.53 ± 0.01, `RF + C8` 0.53 ± 0.01, `C8` 0.51 ± 0.01; AUROC theo fold 0.83 đến 0.84. **`KD8` và `KD8 + GP2` chưa có CV** (cần teacher lồng nhau theo từng fold): hai mô hình này giữ hiệu chuẩn fit trên tập validation (đã đánh dấu `fit_split` trong JSON). Bản fit trên validation cho cả bảy mô hình còn ở `herg_validation_split.json`.
- Tox21: làm đúng quy trình của production. CV 3 fold nhóm theo scaffold trên train+val (7.040 phân tử), dự đoán out-of-fold của từng mô hình, rồi Platt và ngưỡng Youden từng tác vụ trên lưới 0.01; kèm `cv_thresholds` và `cv_holdout_youden_j_mean/std` như `tox21_task_thresholds.json` của production. Mô hình mỗi fold huấn luyện trên 2/3 dữ liệu (mô hình triển khai dùng toàn bộ train), nên hiệu chuẩn hơi thận trọng. AUROC macro theo từng fold: RF 0.79, TRcnn 0.81; các fold này khác fold p2/p3 nên không so với CV trước đó, chỉ dùng để lấy ngưỡng. Bản fit trên validation cũ còn ở `checkpoints/decision/tox21_validation_split.json`.
- ClinTox: các mô hình dùng toàn bộ phân tử nên không có tập giữ lại; hiệu chuẩn lấy từ điểm out-of-fold gộp của CV `cts5` (59 dương). Youden J trên fold giữ lại chỉ 0.34 ± 0.13 cho `P1d_joint_comp_aug` (0.37 ± 0.07 cho RF): **ngưỡng không ổn định giữa các fold, độ tin cậy thấp**. Nên dùng xác suất/điểm để xếp hạng hơn là nhãn nhị phân; nếu có dữ liệu ClinTox mới hơn, hãy fit lại.
- GP2 cho điểm xếp hạng, không phải xác suất; xác suất báo ra là sau hiệu chuẩn Platt.

## Hiệu năng suy luận
CPU-only, bộ kiểm tra 12 phân tử × 15 tổ hợp chạy trong khoảng 11 giây gồm cả nạp mô hình. Lần gọi đầu tiên mỗi endpoint nạp 3 mạng (và RF, GP2): để ấm mô hình khi khởi động dịch vụ. Một phân tử mỗi lần gọi chậm hơn theo lô; hãy gom lô khi có thể.

## Việc còn lại phía bạn (chỉ phần tích hợp)
1. Gắn `SmilesGNNService` vào predictor của tox-agent (provider mới) và thêm các mục registry cho ba endpoint.
2. Cài môi trường (`requirements.lock.txt`), chạy `serve/selftest.py`, chạy lại một phép đo nhanh trên dữ liệu thật của bạn nếu cần.
3. Quyết định chính sách ngưỡng (giữ Youden hay dùng ngưỡng riêng) và hiển thị độ không chắc chắn cho ClinTox.

## Cảnh báo
- Test đóng băng đã dùng nhiều lần và cấu hình GP2 được chọn sau khi xem CV: mọi số trên là mô tả, chưa phải xác nhận ngoài. Chưa có tập hERG chưa từng dùng.
- Mạng SMILESGNN đơn chưa vượt RF trên hERG và Tox21; điểm cao nhất đến từ hệ lai.
- ClinTox: đừng đưa chuỗi gốc vào mô hình khác ngoài dịch vụ này, và đừng so điểm với checkpoint huấn luyện trên chuỗi gốc (xem `results/LEADERBOARD.md`, phần ClinTox).
