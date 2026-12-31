# Sau v9: một đầu đọc kernel đã chạy được trên dữ liệu thật, và phép thử ngăn lặp lại sai lầm của v9

Tôi đề xuất dùng **một mô hình kernel ba kênh, ký hiệu GPD, làm đối chứng bắt buộc cho hERG**. Tôi đã giải và chấm trực tiếp mô hình này trên CPU với các phân hoạch train của dự án, không chỉ đo độ tương quan đặc trưng. AUROC p2/p3 là **0,84717/0,84714**, vượt v9 trên p2 và ngang ensemble ba seed `dist_C_ens` của v8. Đây là mô hình có đặc trưng cấu trúc tường minh, không phải SMILESGNN thuần. Đáng chú ý nhất: thêm quan hệ về thuộc tính toàn phân tử cho cùng một đầu đọc tăng gần đúng +0,006 ở cả p2 và p3. Nhưng khi tôi thay quan hệ ấy bằng phiên bản tái tạo từ chính GIN + CNN đóng băng, mức tăng biến mất. Vì vậy không nên hứa rằng thêm loss tái tạo descriptor vào mạng sẽ giải quyết vấn đề.

## Đối chiếu phiên gần nhất

Đã kiểm tra phiên Claude Code `fb9c35b3-a314-4b83-b47b-39eb75f64cb4`, báo cáo cuối 10:29:55 KST ngày 30/12/2026 và các tệp `smilesgnn-v9-study/pilot/{ae1f437dd65f8207,f5cc202abce64832}/{herg,tox21}_{arms,comparisons}.csv`. Kết quả thực thi mới hơn dòng “chưa chạy” trong README: 72 fit G1 và 96 fit G2, p2, ba seed; không cộng gộp hai bộ dự đoán M vì chúng không giống hệt nhau.

- **G1:** M−L = −0,00106 hERG, CI [−0,00444; +0,00253], và −0,00129 Tox21, CI [−0,00440; +0,00211]. Đây là đối chứng đúng về số tham số. Chưa có lý do theo đuổi đọc nhiều tầng theo công thức này.
- **G2:** M+C−M+F = +0,00017/−0,00178. Có một điểm cần đính chính: M+C−M+A trên Tox21 là +0,00508, nhưng CI [−0,00597; +0,01119] chứa 0, không đồng dấu cả ba seed và G1 đã không qua. Không nên tuyên bố tất cả hiệu số đều dưới +0,005, cũng không nên coi contrast này là thắng.

## Mô hình đã đo, không phải dự báo về v10

Gọi x là phân tử, T là outer-train, μ là trung bình nhãn có quan sát trong T. Giữ ba không gian quan hệ riêng, rồi khớp một bộ hệ số chung. Lý do dùng ba kênh là `smilesgnn-v6/model.py:DistancePool` hiện nén các cặp vào hạng 24 và bốn bin khoảng cách, còn `smilesgnn-v9-study/v9_model.py:ScaleCounts` nén mỗi tầng về 32 số đếm kỳ vọng. Tôi kiểm tra một đối cực: không buộc học trước phép nén các mẫu rời rạc bằng vài nghìn nhãn.

- **G, lân cận có gốc:** màu ban đầu là đủ 10 thuộc tính nút v7. Hai lần cập nhật bằng khóa `(màu tâm, sorted((loại và hướng cạnh, màu láng giềng)))`. Nối histogram bán kính 0, 1, 2, biến đổi `log(1+count)`. Khóa tuple không gộp các mẫu khác nhau vào chung một bit; đây là biến thể kiểu [Weisfeiler–Lehman, Shervashidze và cộng sự](https://jmlr.csail.mit.edu/papers/v12/shervashidze11a.html), không phải chứng minh phân biệt được mọi đồ thị.
- **P, cặp xa:** đếm một lần mỗi cặp cùng thành phần liên thông, khóa `(min(type_i,type_j), max(type_i,type_j), min(d_graph,20))`, type lấy các cột nút `[0,2,3,4,5,6,7]` gồm nguyên tố, điện tích, H, thơm, vòng, bậc, lai hóa. Lấy `log1p` số đếm. Đây là khoảng cách đường đi ngắn 2D, không phải tọa độ 3D; xem [Borgwardt và Kriegel](https://ethz.ch/content/dam/ethz/special-interest/bsse/borgwardt-lab/documents/papers/BorKri05.pdf).
- **Kernel cho G và P:** `T(a,b) = (a·b)/(||a||² + ||b||² − a·b)` với mẫu trống trả 0. Dùng Tanimoto dot-product trên số thực, không nhầm với min/max. Tính nửa xác định dương có cơ sở trong [Tripp và cộng sự, NeurIPS 2023, mục 4](https://papers.neurips.cc/paper_files/paper/2023/file/6a69d44b3386e50c06f7107ef4f29302-Paper-Conference.pdf).
- **D, toàn phân tử:** 217 descriptor RDKit đã có trên parent chuẩn hóa. Trong từng fold, biến mỗi cột thành mid-CDF `r_j(x) = (# nhỏ hơn + 0,5 × # bằng)/# hữu hạn` chỉ từ outer-train, thiếu thì 0,5. `K_D(x,z) = exp(−||r(x)−r(z)||² / (2 Σ_j Var_T(r_j)))`. Kênh G/P dùng graph v7 của SMILES gốc, còn D dùng parent. Vì thế lợi thế D có thể bao gồm cả tác động chuẩn hóa; chưa tách hai yếu tố.
- **Một đầu ra, không phải trung bình ba mô hình:** `K=(K_G+K_P+K_D)/3`; `α=solve(K_TT+I, y_T−μ)`; `s(x)=μ+K_xT α`. Đó là nghiệm kernel ridge với loss tổng bình phương + chuẩn RKHS bình phương, λ=1 theo quy ước không chia loss cho n. Mỗi ablation lấy trung bình các kernel còn lại. Phối hợp kernel phân tử đã có tiền lệ ở [MultiDK](https://pubmed.ncbi.nlm.nih.gov/28328209/); không nên gọi bản thân phép cộng kernel là phát minh mới.

Có một hệ quả đại số hữu ích để thiết kế mạng. Đặt `K0=G+P`, `A=K0_TT+3I`, `e=y−μ`, `D_TT=U Uᵀ`, `D_xT=u(x)ᵀ Uᵀ`, `k0=K0_Tx`. Đồng nhất thức Woodbury cho đúng:

`b = (I + Uᵀ A⁻¹ U)⁻¹ Uᵀ A⁻¹ e`

`s(x) = μ + k0ᵀ A⁻¹ e + [u(x)ᵀ − k0ᵀ A⁻¹ U] b`.

Phần cần truyền cho mạng nằm ở ngoặc vuông theo hướng b, tức phần thuộc tính toàn phân tử chưa được phép chiếu có điều chuẩn từ G/P giải thích và có ích với nhãn. Nó không phải toàn bộ descriptor, cũng không phải hiệu của hai CNN. Đây là đẳng thức của mô hình cho trước, không phải tuyên bố D mang thêm thông tin Shannon ngoài cấu trúc. Nền trong đẳng thức giữ hệ số 3I, khác ablation GP chuẩn là 2I.

## Kết quả hERG đo mới

| Mô hình | AUROC p2 / p3 | AP p2 / p3 |
|---|---:|---:|
| Chỉ G | 0,83496 / 0,83590 | 0,83708 / 0,83476 |
| Chỉ P | 0,83253 / 0,83199 | 0,83657 / 0,83391 |
| GP | 0,84118 / 0,84116 | 0,84490 / 0,84258 |
| GD | 0,84395 / 0,84458 | 0,84520 / 0,84420 |
| PD | 0,84098 / 0,84078 | 0,84531 / 0,84313 |
| **GPD duy nhất** | **0,84717 / 0,84714** | **0,85146 / 0,84912** |
| v8 C = `dist_C_hard` | 0,83844 / 0,83943 | 0,84432 / 0,84367 |
| v8 KD = `dist_C_ens` | 0,84537 / 0,84725 | 0,85089 / 0,85034 |
| ½ GPD + ½ KD | 0,85318 / 0,85424 | 0,85906 / 0,85753 |
| ⅓ (GPD + C + RF_cv) | 0,85506 / 0,85567 | 0,86109 / 0,85975 |
| ½ RF_cv + ¼ A8 + ¼ C | 0,85401 / 0,85392 | 0,86208 / 0,85890 |

Các CI dưới đây dùng 4.000 bootstrap scaffold ghép cặp theo `smilesgnn-v8/report.py:scaffold_weights,weighted_auc`, seed `2718+fold`, giữ cùng mẫu cho mọi mô hình, trung bình đều các fold. Chúng có điều kiện trên dự đoán đã khớp, không bao gồm sai số do huấn luyện lại hoặc chọn trong nhiều phép thử.

- **GPD−GP:** +0,00599 [0,00248; 0,00950], 4/5 fold p2 và +0,00599 [0,00266; 0,00945], 5/5 p3. GPD−PD cũng +0,00619/+0,00636, cả hai CI loại 0. Trái lại GPD−GD chỉ +0,00322/+0,00257 và cả hai CI chứa 0. Tín hiệu chắc nhất là G và D bổ sung nhau; chưa chứng minh bắt buộc chi tiết hóa mọi cặp.
- **So với v9 và v8:** GPD−M+C p2 +0,01182 [0,00434; 0,01932], thắng 5/5; GPD−L +0,00959 [0,00258; 0,01652]. Nhưng GPD−KD chỉ +0,00180 [−0,00463; 0,00824] và −0,00010 [−0,00733; 0,00712]. Không có bằng chứng GPD thắng mạng chưng cất mạnh.
- **Hệ lai:** (GPD+KD)/2 so KD tăng +0,00781 [0,00451; 0,01120] và +0,00699 [0,00334; 0,01072], dương ở 5/5 fold mỗi partition và ba seed riêng. So với (RF_cv+KD)/2 lại chỉ +0,00048/+0,00089, CI đều cắt 0. Bộ ba GPD, C, RF hơn RF+C +0,00349/+0,00357 nhưng hơn RF+AC chỉ +0,00105 [−0,00144; 0,00341] và +0,00175 [−0,00089; 0,00439]. Chưa đủ thắng hệ lai cũ; chưa refit v5 F1.
- **Độ tin cậy:** điểm KRR có 604/9.411 và 650/9.411 trường hợp ngoài [0,1], các phép trộn trên là trộn điểm xếp hạng, không gọi đó là xác suất. Brier sau clip riêng GPD 0,16123/0,16203, không dùng clip để tính AUC. Nếu triển khai xác suất cần hiệu chuẩn inner-OOF.

## Tôi đã thử chuyển thành mạng thay vì suy diễn từ probe

Dùng 128 mốc lấy không hoàn lại từ mỗi outer-train, `np.random.default_rng(20261230+fold)`, `L=chol(D_AA+1e-5 I)`, `T=D_XA L⁻ᵀ`, thay D bằng `T Tᵀ`, một xấp xỉ [Nyström](https://www.jmlr.org/papers/volume6/drineas05a/drineas05a.pdf). Tôi cũng đọc `joint_s0` v7 ở eval, canonical, tạo 576 chiều từ ba pooling `mean, sum/√n, max` của `[g,a,g*a]` hoặc `[g,c,g*c]`, a là embedding token tâm, c là đầu ra CNN. Chuẩn hóa cột bằng train, clip ±5, chia √576, khớp ridge λ=1 dự báo 128 tọa độ T đã trừ trung bình train rồi cộng lại. Dùng chính tọa độ dự báo ở cả train và holdout cho kernel cộng G/P, không cho phần đọc nhãn thấy D thật khi chấm student.

| Kênh thứ ba | AUROC p2 / p3 |
|---|---:|
| D thật, đủ | 0,84717 / 0,84714 |
| D thật nén 128 mốc | 0,84409 / 0,84268 |
| 128 mốc hoán vị riêng trong train và holdout | 0,83595 / 0,83788 |
| Từ GIN + embedding token tâm | 0,84147 / 0,84221 |
| Từ GIN + CNN ngữ cảnh | 0,84059 / 0,84080 |
| GP, không có kênh thứ ba | 0,84118 / 0,84115 |

Dù R² tái tạo tọa độ trung bình fold là 0,748/0,746 với token tâm và 0,687/0,686 với CNN, bản CNN−GP = −0,00058 [−0,00311; 0,00174] và −0,00035 [−0,00258; 0,00198]. Ngay cả D thật nén 128 chỉ hơn GP +0,00291/+0,00152 với CI chứa 0. Đây là lý do không mua thêm GPU chỉ để tối ưu reconstruction: phương sai dễ khôi phục chưa chắc là hướng giúp phân biệt nhãn. Kết quả âm này dành cho phép chiếu tuyến tính đóng băng và nhóm 128 mốc đã thử, không phủ định mọi fine-tune.

## Tox21 và điểm dừng

GPD trên nhãn có quan sát, trung bình đều task rồi fold, đạt AUROC 0,74957/0,75887 và AP 0,26838/0,28390, dưới C8 0,77043/0,76941 về AUROC. Bản KRR đặt trọng số dương `sqrt(nneg/npos)` chuẩn hóa trọng số trung bình 1, dùng prior có trọng số và đường chéo `1/w_i`, trộn C8 50:50 đạt 0,77727/0,78170, vẫn dưới RF_cv+C8 0,78226/0,78696. Chỉ 3.168/4.000 và 3.827/4.000 mẫu bootstrap hợp lệ vì có task mất một lớp trong một fold. Không thay mô hình Tox21 bằng GPD.

Nếu nhất thiết cần một SMILESGNN độc lập, tôi chỉ đề xuất **thử nhánh học phần hiệu chỉnh có giám sát**, chưa xác nhận. Trong từng outer-train, tạo bốn inner fold scaffold. Với mỗi inner holdout, tính `δ*=s_GPD−s_base3I` trên cùng inner-train theo công thức Woodbury; không dùng teacher tự dự báo trên dòng đã khớp. Giữ nguyên thân v8 P1d, gắn `rθ=Linear(64→1)(GELU(Linear(480→64)(readout)))` trước head cũ, dự báo `z=z_v8+γ rθ`, γ khởi tạo 0. Chuẩn hóa δ* bằng thống kê inner-OOF, thêm `0,1 × Huber(rθ,standardize(δ*))` vào loss cũ, không nạp descriptor hoặc RF khi suy luận. Đối chứng cùng tham số gồm head không phụ trợ, δ* hoán vị trong fold, và KD xác suất v8; thêm bản bỏ ngữ cảnh để kiểm tra cơ chế. Chỉ thử hERG trước, không biến Tox21 thành tiêu chí thắng. Dừng nếu không hơn `dist_C_ens` ít nhất +0,005 AUROC, 4/5 fold, ba seed đồng dấu, paired scaffold CI loại 0, AP không giảm quá 0,01. Nếu điều kiện không cho phép dùng descriptor ngay khi học, loại hướng này thay vì gọi đó là học thuần từ chuỗi. Ý tưởng chưng cất quan hệ có tiền lệ ở [Tung và Mori](https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html); hướng phần dư chiếu ở đây là giả thuyết nội bộ, không phải kết luận của bài báo.

## Truy nguyên

Đường dẫn tương đối từ `smilesgnn/`: `smilesgnn-v7/data/{herg,tox21}_train.npz` đọc qua `smilesgnn-v9-study/structure_probe.py:graph_arrays,encode,signature`; `v3-cases-run/smilesgnn-v3-cases/analysis/{mols.csv,features_cache.npz}` chỉ lấy descriptor `desc` theo `idx` của train đúng thứ tự; `v3-cases-run/smilesgnn-v3-cases/data/splits/{herg,tox21}_train.csv`; `smilesgnn-v8/inputs/analysis_meta.npz` các khóa `_y,_group,_p2,_p3`; `smilesgnn-v8/runs/{p2,p3}/pred/` đọc bởi `report.Cache.spec`; `smilesgnn-v7/runs/full/joint_s0/last.pt` nạp strict qua `smilesgnn-v9-study/frozen_probe.py:encoder`. Kiểm tra hàng, nhãn, hash train và bất giao scaffold/parent. Có 9.411 dòng hERG, 4.683 dương, 2.804 nhóm; Tox21 có 6.258 dòng, 4.499 nhãn dương, 441 nhóm, một parent thiếu D được gán mid-CDF 0,5.

Tôi tính trong bộ nhớ bằng Python môi trường v3 với `CUDA_VISIBLE_DEVICES=` và 1–2 luồng CPU; không sửa hoặc lưu file, không chạy huấn luyện GPU, không dùng nhãn validation/test/external. Đây là khảo sát hậu kiểm trên train, đã xét nhiều ablation và hỗn hợp, p2 và p3 là cùng các phân tử đổi fold. Không xem mức tăng nhỏ như một kỷ lục đã xác nhận.
