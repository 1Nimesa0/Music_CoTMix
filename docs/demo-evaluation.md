# Đo độ chính xác của demo Music_CoTMix

Chạy từ thư mục gốc dự án với môi trường Python có thư viện chạy demo và `requests` trong `requirements-dev.txt`. Mỗi lần đo cần một thư mục đầu ra mới để giữ nguyên kết quả cũ. Công cụ chạy tuần tự, không cần mở Demo.exe.

## Đo qua API trên máy cá nhân

```powershell
.venv/Scripts/python.exe -m scripts.evaluate_demo --out reports/demo_eval/local-next
.venv/Scripts/python.exe -m scripts.demo_metrics reports/demo_eval/local-next
```

Công cụ bật một tiến trình Uvicorn riêng trên địa chỉ loopback, kiểm tra mô hình ONNX thực sự được nạp và khởi động trước bằng tín hiệu thử. Sau đó, công cụ gọi API có bật phổ âm thanh như giao diện hiện tại.

| Nhóm | Dữ liệu và cách đo |
|---|---|
| val | Tệp WAV gốc của từng bài xác thực trong `data/MusicGenre/manifest.csv` qua `/predict`. Kiểm tra MD5 và thứ tự nhãn trước khi chạy. |
| cafe, street | Cùng tệp đó qua `/api/simulate-domain`, SNR 8 dB và seed 42. Tính điểm bản nhiễu. Thời gian gồm hai lượt dự đoán, tạo phổ, mô phỏng và trả âm thanh. |
| preset | Mười mẫu mặc định qua `/sample-predict/{genre}`. Nguồn có thể thay đổi tùy máy. |
| packaged | Mười tệp `data/demo_samples` qua `/predict`. Đây là mẫu công khai thuộc tập test, chỉ để kiểm tra đường chạy. |
| files, mic | Nhạc bên ngoài và bản thu thực tế qua `/predict`, khi đã có dữ liệu. |

Giữ riêng các bài test còn lại để nghiệm thu sau khi khóa cấu hình. Không gộp các nhóm khi tính độ chính xác. Một bài có thể xuất hiện dưới nhiều điều kiện.

## Bổ sung nhạc và bản thu micro

Đặt tệp trực tiếp trong thư mục thể loại. Dùng cùng tên gốc cho một cặp và chỉ dùng một tệp cho mỗi mã bài trong mỗi nhóm. Ví dụ, `data/real_test/files/rock/bai01.mp3` và `data/real_test/mic/rock/bai01.wav` tạo thành một cặp. Bản thu phải là bản ghi thực tế, không phải bản sao. Tên thư mục hợp lệ gồm `blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`.

Chọn nhãn trước khi xem dự đoán. Giữ cả hai bản của một bài trong cùng nhóm đánh giá, tránh bài đã dùng để huấn luyện. Công cụ phát hiện trùng nội dung theo byte, có thể bỏ sót bài đã chuyển định dạng. Ghi riêng thông tin thiết bị, khoảng cách và tiếng ồn để diễn giải kết quả.

```powershell
.venv/Scripts/python.exe -m scripts.evaluate_demo --mode real --out reports/demo_eval/real-next
.venv/Scripts/python.exe -m scripts.demo_metrics reports/demo_eval/real-next
```

Hai chế độ trên chỉ gửi tệp đến máy chủ cục bộ. Thư mục dữ liệu thực và báo cáo được loại khỏi Git và Docker.

## Kiểm tra mẫu có sẵn trên Render

```powershell
.venv/Scripts/python.exe -m scripts.evaluate_demo --mode render-presets --out reports/demo_eval/render-next
.venv/Scripts/python.exe -m scripts.demo_metrics reports/demo_eval/render-next
```

Chế độ này gọi `/health`, `/api/system-info` và mười yêu cầu dự đoán theo tên thể loại trên máy chủ công khai. Không gửi nhạc từ máy cá nhân. Thời gian bao gồm mạng. Chỉ số RAM do máy chủ báo là ảnh chụp tại thời điểm truy vấn. Trường Git, hệ điều hành và thư viện ở đầu `run.json` mô tả máy đo. Trường `system` mô tả máy chủ.

## Cách đọc kết quả

- `run.json` lưu cấu hình, thời điểm, lỗi dữ liệu và thông tin máy. Trên Windows, `peak_mb` là bộ nhớ vật lý cao nhất của tiến trình phục vụ, tính bằng MiB. Trên nền tảng không có `peak_wset`, đây là RSS lớn nhất lấy mẫu sau các lượt gọi.
- `predictions.jsonl` lưu từng yêu cầu, cả lỗi và dự đoán thiếu tin cậy. Chỉ tổng hợp khi `completed` là true.
- `metrics.json` ghi tỷ lệ đúng, macro-F1 trung bình trên các thể loại có nhãn thật trong nhóm, tỷ lệ nhận diện đúng theo thể loại và độ trễ. Top‑1 tính trên mọi dự đoán hợp lệ, kể cả trạng thái UNCERTAIN và FALLBACK. Tệp không có dự đoán được đếm riêng. P95 là thời gian mà 95% yêu cầu hợp lệ hoàn tất trong khoảng đó.
- `confusion.csv` dùng hàng cho nhãn thật và cột cho nhãn dự đoán. Trong `pairs`, lost đếm bài từ đúng sang sai và gained đếm chiều ngược lại.

Để kiểm tra công cụ, chạy `.venv/Scripts/python.exe -m unittest discover -s tests -p test_demo_evaluation.py`.
