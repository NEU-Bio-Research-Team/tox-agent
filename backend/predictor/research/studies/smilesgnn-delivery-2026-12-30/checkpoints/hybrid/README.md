# Phần phi-neural của các hệ lai, đã fit sẵn (RF và bộ nhớ đồ thị GP2)

Fit trên **toàn bộ dữ liệu train** bằng đúng công thức đã chấm. Dùng cùng `checkpoints/smilesgnn_heads/` và `code/`.

| Tệp | Nội dung |
|---|---|
| `herg/rf.joblib` | RF 500 cây trên ECFP4-đếm (2048) + MACCS (167) + 217 descriptor RDKit; median để điền thiếu |
| `herg/gp2.joblib` | GP2: kernel G+P trên đồ thị v7, ridge 2I, hệ số alpha và các đồ thị tham chiếu (9.411 phân tử) |
| `tox21/rf.joblib` | 12 rừng (300 cây, `balanced_subsample`), một rừng mỗi tác vụ |
| `tox21/gp2.joblib` | GP2 có trọng số lớp: hệ số độc lập từng tác vụ (`coef_st`) và đa tác vụ ICM (`coef_icm`), 6.258 phân tử tham chiếu |
| `clintox/rf.joblib`, `clintox/gp2.joblib` | RF và GP2 trên 1.459 phân tử đã chuẩn hóa (toàn bộ danh sách ClinTox của Tox_pred) |
| `hybrid_models.py` | Lớp `Hybrid`: `herg(smiles)`, `tox21(smiles)`, `clintox(smiles)` trả về điểm từng thành phần và các tổ hợp |
| `VERSIONS.txt` | Phiên bản python, numpy, scipy, scikit-learn, joblib dùng khi lưu pickle: **hãy dùng cùng phiên bản** |

```python
import sys; sys.path.insert(0, 'checkpoints/hybrid')
from hybrid_models import Hybrid
h = Hybrid('checkpoints/hybrid')
h.herg(['CCO', 'c1ccccc1O'])      # RF, GP2, C8, KD8, 'RF + C8', 'C8 + GP2', 'KD8 + GP2'
h.tox21([...])                    # RF, GP2_ST, GP2_ICM (n,12), TRcnn, 'RF + TRcnn'
h.clintox([...])                  # tự chuẩn hóa chuỗi; RF, GP2, P1d_joint_comp_aug, P1d_joint_std
```

Điểm kết hợp trong `Hybrid` là trung bình xác suất theo từng phân tử (`RF + C8`, `C8 + GP2`, `RF + TRcnn`, `KD8 + GP2`), đúng các tổ hợp đã chấm bằng trung bình xác suất. Các tổ hợp trung bình hạng trong bảng xếp hạng (ví dụ `comp + GP2`, các tổ hợp ClinTox) cần cả một lô để xếp hạng, nên không có hàm một phân tử; muốn dùng cần tự cố định phân phối tham chiếu.

## Kiểm chứng (tái hiện điểm đã chấm trên test đóng băng)

| | Đã chấm | Từ artifact này |
|---|---|---|
| hERG RF | 0.884 | 0.8840 (chênh 1e-16) |
| hERG GP2 | 0.887 | 0.8875, trùng điểm từng phân tử (chênh 0) |
| hERG RF + C8 / C8 + GP2 / KD8 + GP2 | 0.890 / 0.889 / 0.886 | 0.891 / 0.889 / 0.888 (mạng xuất lại, nhiễu seed) |
| Tox21 GP2 ST / ICM | 0.768 / 0.771 | trùng điểm từng phân tử (chênh 1e-14) |
| Tox21 RF | 0.780 | 0.779 (xem dưới) |
| Tox21 RF + TRcnn | 0.788 | 0.785 |

RF Tox21: hai trong 6.258 phân tử train có một descriptor lệch khoảng 0.002 giữa hai lần tính RDKit, nên các rừng khác nhau tối đa 2 đến 4 phiếu trên 300 cây (macro AUROC lệch 0.001). RF và GP2 của ClinTox fit trên toàn bộ dữ liệu nên không có tập giữ lại để kiểm; hàm `featurize` đã được kiểm khớp đặc trưng của lần chấm. Script kiểm: `code/smilesgnn-v8/hybrid_verify.py` (cần dữ liệu test gốc).

Các tệp này chứa biểu diễn của phân tử train (đồ thị tham chiếu, cây quyết định). Giữ chúng trong hệ thống của bạn.

## Thang điểm
GP2 cho **điểm xếp hạng, không phải xác suất**: có thể âm hoặc vượt 1 (hERG, ClinTox: trung bình nhãn cộng ridge; Tox21 `GP2_ST`/`GP2_ICM`: ridge trên nhãn trừ 0.5, nên cộng 0.5 mới về thang xác suất, và vì có trọng số lớp nên vẫn không hiệu chuẩn). Trung bình `(mạng + GP2)/2` ở hERG được chấm đúng ở dạng này (đã kiểm). Với Tox21 và ClinTox, hãy dùng GP2 để xếp hạng hoặc tự hiệu chuẩn.
