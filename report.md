# Báo cáo Day 17 · MLP, CNN và cải tiến chịu dịch ảnh

Mọi lượt dùng `n_train = 55000`, 2 epoch, CPU, torch 2.15.0+cpu. Accuracy ghi theo tỉ lệ 0–1 như `results.csv`; "pt" là điểm phần trăm.

## 1. MLP và CNN: tham số và `val_acc`

| Model | Config | Params | val_acc seed 0 | val_acc (3 seed, mean ± std) | test_acc seed 0 |
|---|---|---:|---:|---:|---:|
| raw_mlp | default | 50,890 | 0.9482 | 0.9523 ± 0.0041 | 0.9552 |
| cnn | w8-flatten | 9,098 | 0.9818 | 0.9809 ± 0.0012 | 0.9848 |

CNN có ít hơn khoảng 5.6 lần số tham số nhưng `val_acc` cao hơn khoảng 2.9 pt (trung bình 3 seed). Lý do là **dùng chung kernel**. Trong `conv2d`, `F.unfold` cắt ảnh thành L ô 3×3, mỗi ô thành một cột, rồi **cùng một** ma trận `w.reshape(C_out, -1)` nhân với mọi cột. Một bộ phát hiện nét (cạnh, góc, nét cong) chỉ cần học một lần và dùng được ở mọi vị trí. Số tham số của conv không phụ thuộc kích thước ảnh: conv1 chỉ có 8·9 + 8 = 80 tham số. MLP thì cần một trọng số riêng cho từng cặp (pixel, neuron), 784·64 tham số chỉ ở lớp đầu, và phải học lại cùng một nét ở từng vị trí. Do đó CNN có inductive bias về tính cục bộ và tính dùng chung, nên học hiệu quả hơn trên ảnh.

## 2. Xáo pixel (`--permute`, seed 0)

| Model | val_acc gốc | val_acc xáo | Δ val | test_acc gốc | test_acc xáo | Δ test |
|---|---:|---:|---:|---:|---:|---:|
| raw_mlp | 0.9482 | 0.9528 | +0.46 pt | 0.9552 | 0.9586 | +0.34 pt |
| cnn w8-flatten | 0.9818 | 0.9456 | −3.62 pt | 0.9848 | 0.9492 | −3.56 pt |

MLP **gần như không đổi**: chênh lệch +0.3–0.5 pt chỉ là nhiễu khởi tạo và thứ tự batch. Lớp đầu nối đầy đủ mọi pixel, nên một hoán vị cố định chỉ là đổi thứ tự hàng của W1 và MLP học được y như cũ. MLP không biết pixel nào nằm cạnh pixel nào. CNN **mất 3.6 pt** vì kernel 3×3 và max-pool giả định rằng các pixel kề nhau có liên quan. Sau khi xáo, một ô 3×3 chứa 9 pixel nằm rải rác trên ảnh gốc, nét chữ không còn cục bộ, và lợi thế của weight sharing biến mất. Lúc này CNN chỉ còn ngang MLP dù có ít tham số hơn 5.6 lần. Vậy độ chính xác của CNN đến từ **vị trí tương đối giữa các pixel**, không đến từ việc có nhiều tham số.

## 3. Các thay đổi ở seed 0 (Bước 3)

Ngưỡng: `val_acc` ≥ 0.9818 − 0.005 = **0.9768** (CNN gốc seed 0). Trong số các cấu hình đạt ngưỡng, chọn cấu hình có `val_shift4` cao nhất.

| Model · config | Params | val_acc | val_shift4 | p95_ms | train_s | Đạt ngưỡng |
|---|---:|---:|---:|---:|---:|:---:|
| cnn · w8-flatten (gốc) | 9,098 | 0.9818 | 0.6140 | 0.565 | 25.2 | – |
| cnn · w8-flatten-aug2 | 9,098 | 0.9796 | **0.9064** | 0.521 | 26.3 | ✔ |
| cnn_attn · default | 15,306 | 0.9782 | 0.8680 | 0.799 | 36.8 | ✔ |
| cnn · w8-flatten-bn | 9,146 | 0.9816 | 0.6416 | 0.477 | 28.1 | ✔ |
| lstm · default | 24,714 | 0.9698 | 0.4982 | 0.338 | 9.1 | ✘ |
| cnn · w8-gap | 1,418 | 0.6614 | 0.6486 | 0.400 | 24.7 | ✘ |

Ở CNN gốc, dịch ảnh 4 px làm `val_acc` giảm từ 0.9818 xuống 0.6140 (−36.8 pt). Conv có tính đẳng biến với phép dịch, nhưng head `flatten` gắn mỗi đặc trưng với một vị trí cố định trên lưới 7×7. Hai lần max-pool 2×2 chỉ bù được dịch khoảng 1–2 px.

- **Augmentation `--augment 2`**: không tốn thêm tham số hay độ trễ, train chậm hơn không đáng kể. `val_shift4` tăng 29 pt, đổi lại `val_acc` giảm 0.2 pt. Model thấy chữ số lệch ngay lúc train nên head học được rằng nhiều vị trí cùng là một chữ số.
- **Kiến trúc khác `cnn_attn`**: self-attention trên 49 vị trí giúp `val_shift4` đạt 0.868 mà không cần augmentation. Attention gộp đặc trưng theo nội dung, ít phụ thuộc vào vị trí tuyệt đối hơn head flatten. Đổi lại, model có số tham số gấp 1.7 lần, p95 gấp khoảng 1.4 lần (0.80 so với 0.57 ms) và train lâu hơn 46%, mà vẫn kém aug2 về khả năng chịu dịch.
- **LSTM**: train nhanh nhất (9.1 s) và có p95 thấp. Tuy vậy model đọc từng hàng và mỗi bước nhận đúng 28 pixel theo cột cố định, nên dịch ngang làm lệch mọi đầu vào. `val_shift4` chỉ đạt 0.498, còn `val_acc` dưới ngưỡng.
- **GAP head**: chịu dịch tốt nhờ lấy trung bình mất thông tin vị trí, nhưng chỉ còn 16 đặc trưng và 1,418 tham số nên thiếu sức biểu diễn trong 2 epoch (`val_acc` 0.66). Cấu hình này bị loại.
- **BatchNorm**: `val_acc` gần như giữ nguyên và chỉ nhích `val_shift4` 2.8 pt. Thay đổi này không giải quyết đúng vấn đề.

## 4. Cấu hình chọn và kết quả qua ba seed

**Chọn `cnn` · `w8-flatten-aug2`** (lệnh `python train.py --model cnn --augment 2`). Cấu hình này đạt ngưỡng `val_acc` (0.9796 ≥ 0.9768) và có `val_shift4` cao nhất trong các cấu hình đạt ngưỡng (0.9064, hơn cnn_attn 0.868). Việc chọn chỉ dựa trên tập val; số đo test dưới đây chỉ dùng để báo cáo.

Kết quả ba seed (0, 1, 2), trung bình ± độ lệch chuẩn, so cùng seed với CNN gốc:

| Chỉ số | cnn w8-flatten (gốc) | cnn w8-flatten-aug2 (chọn) | Δ |
|---|---:|---:|---:|
| val_acc | 0.9809 ± 0.0012 | 0.9798 ± 0.0007 | −0.11 pt |
| val_shift4 | 0.6033 ± 0.0140 | 0.8975 ± 0.0138 | +29.4 pt |
| **test_acc** | 0.9847 ± 0.0011 | **0.9851 ± 0.0004** | +0.04 pt |
| **shift2_acc** (test) | 0.9529 ± 0.0066 | **0.9777 ± 0.0013** | +2.5 pt |
| **shift4_acc** (test) | 0.6282 ± 0.0145 | **0.9117 ± 0.0139** | +28.4 pt |
| params | 9,098 | 9,098 | 0 |
| p95_ms (trung bình) | 0.496 | 0.416 | ≈ như nhau (nhiễu đo) |
| train_s (trung bình) | 25.6 | 25.9 | +1% |

Trên test, ảnh gốc không bị giảm: 0.9851 so với 0.9847, chênh lệch nằm trong độ lệch chuẩn. Ảnh dịch 4 px tăng từ 0.628 lên 0.912. Kết quả nhất quán ở cả 3 seed, vì `shift4_acc` thấp nhất của aug2 (0.8965) vẫn cao hơn cao nhất của gốc (0.6423). Thay đổi này gần như miễn phí: cùng kiến trúc, cùng số tham số, độ trễ dự đoán như cũ, thời gian train chỉ thêm phần dịch ảnh (+1%). Đánh đổi duy nhất là `val_acc` giảm khoảng 0.1 pt, nhỏ hơn độ lệch chuẩn giữa các seed.

**Rủi ro khi dùng thực tế:** augmentation chỉ dạy model chịu được **dịch ngang/dọc tối đa 2 px lúc train**. Model vẫn mất khoảng 9 pt ở độ dịch 4 px và chưa được kiểm tra với các biến đổi khác như xoay, co giãn, nét dày/mảnh, nền không đen, ảnh chụp camera có nhiễu hay độ tương phản khác. Head `flatten` vẫn gắn đặc trưng với vị trí, nên nếu chữ số lệch nhiều hơn hoặc nằm ở góc khung, độ chính xác có thể tụt mạnh mà không có cảnh báo. Model cũng tự tin sai trên ảnh không phải chữ số vì softmax luôn chọn một trong 10 lớp. Khi triển khai cần căn giữa chữ số trước (ví dụ crop theo bounding box và theo khối tâm như cách tạo MNIST), theo dõi phân phối đầu vào, và cân nhắc `--augment` lớn hơn hoặc ghép với `cnn_attn` nếu đầu vào thực tế lệch nhiều.

## Bonus · Diffusion (200 / 20 / 5 lần gọi mạng)

Đã làm TODO-A `attention`, TODO-D1 `q_sample`, TODO-D2 `diffusion_loss` (và TODO-M `selective_scan`). `tests/test_extra.py` qua cả 7 test. Lệnh chạy là `python diffuse.py --epochs 3`: TinyUNet 349,633 tham số, T = 200, train 952.5 s trên CPU, loss 0.132 → 0.042 → 0.036. Lấy mẫu bằng DDIM η = 1, mỗi lượt 64 ảnh, cùng seed 0 (`diffusion.csv`).

| Lần gọi mạng | Thời gian cho 64 ảnh (s) | ms / lần gọi | Ảnh |
|---:|---:|---:|---|
| 200 | 21.64 | 108.2 | `samples_200.png` |
| 20 | 2.47 | 123.6 | `samples_20.png` |
| 5 | 0.53 | 106.8 | `samples_5.png` |

Thời gian sinh ảnh **tỉ lệ thuận với số lần gọi mạng**: mỗi lần gọi tốn khoảng 107–124 ms, nên đi từ 200 xuống 20 bước nhanh hơn khoảng 8.8 lần, xuống 5 bước nhanh hơn khoảng 41 lần. Diffusion không có lớp mạng nào mới. Độ trễ bằng số bước nhân với thời gian một lượt forward của U-Net. Về chất lượng, ảnh ở 200 bước có nét mảnh, liền và nền sạch. Ảnh ở 20 bước vẫn ra hình chữ số, chỉ hơi nhòe. Ảnh ở 5 bước có nét đứt, lốm đốm và nhiều mẫu khó đọc, vì mỗi bước DDIM phải nhảy qua 40 bước khử nhiễu nên dự đoán x0 thô hơn. 20 bước là điểm cân bằng tốt giữa tốc độ và chất lượng cho model tí hon này. (Model 3 epoch còn yếu nên chữ số chưa đều ở mọi số bước.)
