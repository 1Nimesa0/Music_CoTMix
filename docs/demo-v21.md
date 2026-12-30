# Music_CoTMix v2.1 • Kết quả kiểm thử và cách chạy

**Bản web dùng EfficientAT.** Bản mở bằng `Demo.exe` ưu tiên PANNsCNN14 nếu máy có đủ hai tệp ONNX và metadata trong `models/local`. Cả hai dùng 10 thể loại, cùng 10 mẫu công khai và cùng cửa sổ phân tích 8,192 giây.

## Kết quả kiểm thử theo bài

So sánh ngoại tuyến trên 241 bài thuộc tập test của dự án, sau khi loại 10 mẫu công khai theo MD5. Các mô hình và cấu hình đã được chọn trên tập xác thực trước khi chạy phép đo này. Mỗi cột dùng cùng bản nhạc, cùng môi trường mô phỏng ở SNR 8 dB, seed 42. Mỗi ô ghi Top‑1 và số bài đúng.

| Cấu hình | Nhạc gốc | Quán cà phê | Đường phố |
|---|---:|---:|---:|
| AudioCNN cũ | 30,3% (73) | 16,6% (40) | 32,0% (77) |
| EfficientAT cho web | 36,1% (87) | 28,6% (69) | 29,0% (70) |
| PANNsCNN14 cho Local | 46,5% (112) | 34,4% (83) | 41,1% (99) |

| Macro-F1 | Nhạc gốc | Quán cà phê | Đường phố |
|---|---:|---:|---:|
| AudioCNN cũ | 28,58% | 10,87% | 28,39% |
| EfficientAT | 34,35% | 20,76% | 26,32% |
| PANNsCNN14 | 45,01% | 27,79% | 38,57% |

**Giới hạn quan trọng.** EfficientAT giảm 7 bài đúng ở điều kiện đường phố, tương đương 2,9 điểm phần trăm. Hai đoạn cuối im lặng được bỏ qua khi gộp nhiều đoạn. Các phép đo theo bài sử dụng checkpoint PyTorch trên GPU và mô phỏng bộ xử lý từng phiên bản. Đây không phải phép đo độ chính xác trực tiếp trên máy chủ Render. Tập kiểm thử đã từng được dùng để báo cáo nghiên cứu của dự án. Chưa có bộ nhạc bên ngoài và bản thu micro thật có nhãn.

## Cách chọn cấu hình

Trên 250 bài xác thực có tín hiệu, so sánh 16 checkpoint CoTMix thuộc 6 kiến trúc. Thử đoạn giữa, trung bình xác suất và trung bình điểm trước softmax (logit) trên ba đoạn. Khi so phương án, dùng cùng thứ tự nhãn, tần số 16 kHz và các tham số phổ riêng của từng mô hình.

| Cấu hình xác thực | Nhạc gốc | Quán cà phê | Đường phố |
|---|---:|---:|---:|
| AudioCNN một đoạn, bản gốc | 29,2% | 16,0% | 29,2% |
| AudioCNN ba đoạn, trung bình xác suất | 34,0% | 17,2% | 32,0% |
| EfficientAT s0, trung bình logit | 38,4% | 29,6% | 31,2% |
| PANNsCNN14 s0, trung bình logit | 46,4% | 34,0% | 44,0% |
| AST s0, trung bình logit | 49,6% | 36,8% | 44,4% |

AST có kết quả cao hơn nhưng phép đo CPU trước đó của dự án ghi nhận p95 trên một giây cho mỗi đoạn. Chọn PANNs cho máy cá nhân để giảm thời gian chờ. EfficientAT chiếm 16,07 MiB trên đĩa và đạt đỉnh 287,31 MiB RAM cho tiến trình phục vụ trên Windows. Giới hạn RAM thực trên Render cần được theo dõi riêng. Chưa cần huấn luyện thêm cho mục tiêu tăng 5 điểm phần trăm ở nhạc gốc và quán cà phê.

## Diễn giải kết quả

- Tệp đủ dài được đọc ở đầu, giữa và cuối. Bản thu 15 giây có hai đoạn. Tệp ngắn dùng một đoạn, lặp tín hiệu để đủ chiều dài nếu cần. Các đoạn im lặng bị loại. Khi bộ giải mã không hỗ trợ tua, demo dùng cách đọc tương thích một đoạn.
- Trung bình logit rồi chia cho hệ số nhiệt độ trước khi tính softmax. Hệ số 8 cho EfficientAT và 2 cho PANNs được chọn bằng cách so sánh sai số logarit trên tập xác thực. Thao tác này giảm điểm quá tự tin và giữ nguyên nhãn đứng đầu. Điểm hiển thị chưa được xác minh là xác suất đúng trên nhạc ngoài bộ dữ liệu.
- Có thể bấm mốc thời gian để nghe từ đoạn đã chọn. Khi so sánh nhiễu, hai bản dùng cùng mốc phân tích. Trình phát và phổ hiển thị đoạn đại diện. Tỷ lệ đúng tính cả các dự đoán có cảnh báo.
- Khi xuất ONNX, sai số tuyệt đối tối đa giữa logits PyTorch và ONNX trên phổ kiểm tra là 4,65 × 10⁻⁶ với EfficientAT và 1,73 × 10⁻⁶ với PANNs. Đây là kiểm tra chuyển đổi mô hình, không đo khả năng nhận diện thể loại.

## Chạy và kiểm tra

Sau khi cài `requirements.txt`, chạy `python -m scripts.run_demo --check` để kiểm tra trang chủ, trạng thái và dự đoán mẫu. Bỏ `--check` để mở giao diện. Trên máy chưa có PANNs, có thể tạo mô hình từ checkpoint cục bộ với các thư viện trong `requirements-train.txt`.

```powershell
python export.py --backbone PANNsCNN14 --checkpoint experiments_logs/cross_environment_music/B1_PANNsCNN14_cotmix_s0/clean_to_noisy_run_0/checkpoint.pt --output_dir models/local --output_name panns --temperature 2 --aggregation logits --model_version cotmix-pannscnn14-s0-onnx-v2.1.0
```

Để lặp lại phép so sánh, chạy trong môi trường huấn luyện có dữ liệu gốc, checkpoint và đủ dung lượng trong `build/`. Phép đo trên máy dùng PyTorch 2.8, timm 1.0.22 và transformers 4.56.2.

```powershell
python -m scripts.compare_checkpoints --prepare AudioCNN EfficientAT PANNsCNN14 ShortChunkResNet CRNN ASTBackbone
python -m scripts.compare_checkpoints --final
```

Lệnh thứ hai chỉ dùng ba cấu hình đã khóa. Bảng nhầm lẫn được ghi vào `build/holdout/holdout.json`. Không sử dụng tập này để chọn lại trọng số. Xem [cách đo qua HTTP](demo-evaluation.md) và [bản đối chứng](demo-baseline.md).

**Khôi phục.** Để chọn lại trọng số AudioCNN, đặt `MODEL_PATH=models/checkpoints/music_cotmix_prod.onnx` và `DEMO_WINDOWS=1` rồi khởi động lại. Để khôi phục nguyên trạng cả giao diện, tiền xử lý và dịch vụ, chọn bản triển khai gắn với commit `9516e12`.
