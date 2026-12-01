# Báo cáo Day 17: MLP, CNN và cải tiến khả năng chịu dịch ảnh

**Họ tên:** Vũ Lê Hoàng · **MSSV:** 2A202603542 · K5 L3 · Track 4

Tất cả các lượt chạy trong bài đều dùng toàn bộ 55.000 ảnh train, 2 epoch, chạy trên CPU với torch 2.15.0. Accuracy ghi theo tỉ lệ 0–1 giống trong `results.csv`. Khi nói chênh lệch, em dùng đơn vị điểm phần trăm (pt).

## 1. So sánh MLP và CNN

| Model | Config | Số tham số | val_acc (seed 0) | val_acc (3 seed) | test_acc (seed 0) |
|---|---|---:|---:|---:|---:|
| raw_mlp | default | 50,890 | 0.9482 | 0.9523 ± 0.0041 | 0.9552 |
| cnn | w8-flatten | 9,098 | 0.9818 | 0.9809 ± 0.0012 | 0.9848 |

CNN chỉ có khoảng 1/5.6 số tham số của MLP nhưng `val_acc` trung bình lại cao hơn gần 2.9 pt. Theo em, nguyên nhân chính là việc dùng chung kernel. Khi cài `conv2d`, em dùng `F.unfold` để cắt ảnh thành các ô 3×3, mỗi ô trở thành một cột, rồi nhân cùng một ma trận trọng số `w.reshape(C_out, -1)` với tất cả các cột đó. Như vậy một bộ lọc phát hiện cạnh hay nét cong chỉ cần học một lần là dùng được ở mọi vị trí trong ảnh. Lớp conv đầu tiên chỉ có 8·9 + 8 = 80 tham số, và con số này không phụ thuộc vào kích thước ảnh.

Ngược lại, MLP có một trọng số riêng cho mỗi cặp (pixel, neuron). Chỉ riêng lớp đầu đã có 784·64 trọng số, và cùng một nét chữ xuất hiện ở hai chỗ khác nhau thì MLP phải học hai lần. Vì vậy CNN dùng tham số hiệu quả hơn hẳn trên dữ liệu ảnh.

## 2. Thí nghiệm xáo pixel (seed 0)

| Model | val_acc gốc | val_acc xáo | Δ val | test_acc gốc | test_acc xáo | Δ test |
|---|---:|---:|---:|---:|---:|---:|
| raw_mlp | 0.9482 | 0.9528 | +0.46 pt | 0.9552 | 0.9586 | +0.34 pt |
| cnn w8-flatten | 0.9818 | 0.9456 | −3.62 pt | 0.9848 | 0.9492 | −3.56 pt |

Với MLP, xáo pixel gần như không ảnh hưởng. Mức tăng khoảng 0.3–0.5 pt chỉ là dao động ngẫu nhiên. Điều này hợp lý vì lớp đầu của MLP nối với toàn bộ pixel, nên một hoán vị cố định chỉ tương đương với việc đổi thứ tự các hàng của W1. Bản thân MLP không hề biết pixel nào nằm cạnh pixel nào.

CNN thì giảm khoảng 3.6 pt, và sau khi xáo còn thấp hơn cả MLP (0.9456 so với 0.9528). Kernel 3×3 và max-pool đều dựa trên giả định rằng các pixel gần nhau có liên quan với nhau. Khi đã xáo, 9 pixel trong một ô 3×3 đến từ những vị trí rải rác khắp ảnh, nét chữ không còn tính cục bộ nữa nên lợi thế của weight sharing mất đi. Từ đây có thể thấy độ chính xác của CNN đến từ việc khai thác vị trí tương đối giữa các pixel, chứ không phải từ số lượng tham số.

## 3. Các thay đổi thử ở seed 0

Em lấy CNN gốc ở seed 0 làm mốc. Ngưỡng `val_acc` là 0.9818 − 0.005 = 0.9768. Trong các cấu hình đạt ngưỡng, em chọn cấu hình có `val_shift4` cao nhất.

| Model · config | Số tham số | val_acc | val_shift4 | p95_ms | train_s | Đạt ngưỡng |
|---|---:|---:|---:|---:|---:|:---:|
| cnn · w8-flatten (gốc) | 9,098 | 0.9818 | 0.6140 | 0.565 | 25.2 | – |
| cnn · w8-flatten-aug2 | 9,098 | 0.9796 | 0.9064 | 0.521 | 26.3 | có |
| cnn_attn · default | 15,306 | 0.9782 | 0.8680 | 0.799 | 36.8 | có |
| cnn · w8-flatten-bn | 9,146 | 0.9816 | 0.6416 | 0.477 | 28.1 | có |
| lstm · default | 24,714 | 0.9698 | 0.4982 | 0.338 | 9.1 | không |
| cnn · w8-gap | 1,418 | 0.6614 | 0.6486 | 0.400 | 24.7 | không |

Điểm yếu lớn nhất của CNN gốc là chỉ cần dịch ảnh sang phải 4 px thì `val_acc` rơi từ 0.9818 xuống 0.6140. Lớp conv thì dịch theo ảnh được, nhưng head `flatten` gắn mỗi đặc trưng với một ô cố định trên lưới 7×7, còn hai lần max-pool 2×2 chỉ bù được độ lệch khoảng 1–2 px.

- **Augmentation (`--augment 2`):** cho kết quả tốt nhất. `val_shift4` tăng thêm khoảng 29 pt, còn `val_acc` chỉ giảm 0.2 pt. Thay đổi này không thêm tham số, không làm chậm lúc dự đoán, và thời gian train gần như không đổi. Do được nhìn thấy chữ số lệch ngay từ lúc train, head học được rằng cùng một chữ số có thể nằm ở nhiều vị trí khác nhau.
- **Kiến trúc khác, CNN + attention (`cnn_attn`):** dù không dùng augmentation, model vẫn đạt `val_shift4` 0.868, vì self-attention trên 49 vị trí gộp đặc trưng theo nội dung chứ không bám chặt vào vị trí tuyệt đối. Cái giá phải trả là số tham số gấp khoảng 1.7 lần, p95 tăng từ 0.57 lên 0.80 ms, thời gian train tăng khoảng 46%, và khả năng chịu dịch vẫn thua bản aug2.
- **LSTM:** train nhanh nhất (9.1 s) và dự đoán cũng nhanh. Tuy nhiên LSTM đọc ảnh theo từng hàng, mỗi bước nhận 28 pixel theo đúng thứ tự cột, nên khi dịch ngang thì đầu vào ở mọi bước đều bị lệch. Kết quả là `val_shift4` chỉ đạt 0.498 và `val_acc` cũng không đạt ngưỡng.
- **GAP head:** lấy trung bình toàn ảnh nên gần như không bị ảnh hưởng khi dịch (0.661 xuống 0.649). Nhưng chỉ còn 16 đặc trưng và 1,418 tham số thì model quá yếu, sau 2 epoch `val_acc` chỉ được 0.66, nên em loại.
- **BatchNorm:** `val_acc` gần như giữ nguyên và `val_shift4` chỉ tăng khoảng 2.8 pt. BN giúp train ổn định hơn nhưng không giải quyết đúng vấn đề vị trí.

## 4. Cấu hình được chọn và kết quả qua ba seed

Em chọn **`cnn` với config `w8-flatten-aug2`**, chạy bằng lệnh `python train.py --model cnn --augment 2`. Cấu hình này đạt ngưỡng (0.9796 ≥ 0.9768) và có `val_shift4` cao nhất trong các cấu hình đạt ngưỡng (0.9064, so với 0.868 của cnn_attn). Em chỉ dùng tập val để chọn. Các số đo trên test bên dưới chỉ dùng để báo cáo kết quả cuối.

So sánh với CNN gốc trên cùng ba seed 0, 1, 2 (trung bình ± độ lệch chuẩn):

| Chỉ số | CNN gốc (w8-flatten) | CNN chọn (w8-flatten-aug2) | Chênh lệch |
|---|---:|---:|---:|
| val_acc | 0.9809 ± 0.0012 | 0.9798 ± 0.0007 | −0.11 pt |
| val_shift4 | 0.6033 ± 0.0140 | 0.8975 ± 0.0138 | +29.4 pt |
| test_acc | 0.9847 ± 0.0011 | 0.9851 ± 0.0004 | +0.04 pt |
| shift2_acc (test) | 0.9529 ± 0.0066 | 0.9777 ± 0.0013 | +2.5 pt |
| shift4_acc (test) | 0.6282 ± 0.0145 | 0.9117 ± 0.0139 | +28.4 pt |
| Số tham số | 9,098 | 9,098 | 0 |
| p95_ms (trung bình) | 0.496 | 0.416 | xấp xỉ nhau |
| train_s (trung bình) | 25.6 | 25.9 | +1% |

Trên tập test, độ chính xác với ảnh gốc gần như không đổi (0.9851 so với 0.9847, chênh lệch còn nhỏ hơn độ lệch chuẩn). Với ảnh dịch 4 px, độ chính xác tăng từ 0.628 lên 0.912. Kết quả này ổn định qua cả ba seed: `shift4_acc` thấp nhất của bản aug2 (0.8965) vẫn cao hơn nhiều so với giá trị cao nhất của bản gốc (0.6423). Chênh lệch p95 giữa hai bản chủ yếu là nhiễu đo thời gian, vì kiến trúc giống hệt nhau. Có thể nói cải tiến này gần như không tốn gì: cùng kiến trúc, cùng số tham số, cùng tốc độ dự đoán, chỉ đổi lấy khoảng 0.1 pt `val_acc`.

**Rủi ro khi đưa vào dùng thực tế:** model mới chỉ được dạy để chịu dịch tối đa 2 px theo mỗi chiều. Ở độ lệch 4 px vẫn mất khoảng 9 pt, và em chưa kiểm tra các biến đổi khác như xoay, phóng to thu nhỏ, nét quá dày hoặc quá mảnh, nền không đen, hay ảnh chụp từ camera có nhiễu. Head `flatten` vẫn phụ thuộc vào vị trí, nên nếu chữ số nằm lệch hẳn về một góc thì độ chính xác có thể giảm mạnh mà hệ thống không hề cảnh báo. Ngoài ra, softmax luôn trả về một trong 10 lớp, nên model vẫn đưa ra dự đoán tự tin kể cả khi đầu vào không phải chữ số. Nếu triển khai thật, em nghĩ cần căn chữ số vào giữa khung trước khi đưa vào model (cắt theo bounding box và căn theo khối tâm giống cách MNIST được tạo ra), theo dõi phân phối dữ liệu đầu vào, và cân nhắc tăng mức augmentation hoặc kết hợp với attention nếu dữ liệu thực tế bị lệch nhiều.

## Phần bonus: Diffusion với 200 / 20 / 5 lần gọi mạng

Em đã cài hàm `attention`, `q_sample` và `diffusion_loss` (thêm cả `selective_scan` cho Mamba), và cả 7 test trong `tests/test_extra.py` đều qua. Model TinyUNet có 349,633 tham số, T = 200, train 3 epoch trên CPU mất khoảng 952 s, loss giảm dần 0.132 → 0.042 → 0.036. Sau đó em sinh ảnh bằng DDIM (η = 1), mỗi lần 64 ảnh, cùng seed 0. Số liệu lấy từ `diffusion.csv`:

| Số lần gọi mạng | Thời gian sinh 64 ảnh (s) | ms mỗi lần gọi | File ảnh |
|---:|---:|---:|---|
| 200 | 21.64 | 108.2 | `samples_200.png` |
| 20 | 2.47 | 123.6 | `samples_20.png` |
| 5 | 0.53 | 106.8 | `samples_5.png` |

Thời gian sinh ảnh gần như tỉ lệ thuận với số lần gọi mạng. Mỗi lần gọi U-Net mất khoảng 107–124 ms, nên giảm từ 200 xuống 20 bước thì nhanh hơn khoảng 8.8 lần, xuống 5 bước thì nhanh hơn khoảng 41 lần. Điều này cho thấy diffusion không phải là một loại layer mới: độ trễ chỉ đơn giản bằng số bước nhân với thời gian một lần forward của mạng khử nhiễu.

Về chất lượng, ảnh ở 200 bước có nét liền, mảnh và nền khá sạch. Ở 20 bước vẫn nhận ra hình dạng chữ số, chỉ hơi nhòe hơn. Ở 5 bước thì nét bị đứt, lốm đốm và nhiều mẫu rất khó đọc, vì mỗi bước DDIM phải nhảy qua 40 bước khử nhiễu một lúc nên ước lượng x0 khá thô. Với model nhỏ như thế này, em thấy khoảng 20 bước là mức cân bằng hợp lý giữa tốc độ và chất lượng. Do chỉ train 3 epoch nên ở cả ba mức, chữ số sinh ra vẫn chưa thật sự đẹp và đều.
