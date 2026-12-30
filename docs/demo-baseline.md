# Giai đoạn 1 • Độ chính xác khi chạy demo Music_CoTMix

Đo ngày 30/12/2026 với AudioCNN ONNX `cotmix-audiocnn-onnx-v2.0.0`, mã nguồn `9516e1244f4092ed4ffb6d5cfae0ed988b7ef898`. Đây là mốc để so sánh trước khi tối ưu. Chưa thay đổi mô hình, giao diện hay cấu hình phục vụ.

## Điều kiện đo

- Local chạy một tiến trình Uvicorn trên Windows, CPU, hai luồng ONNX. Mỗi yêu cầu bật phổ âm thanh như giao diện. Đo thời gian từ khi gửi HTTP tới khi nhận hết phản hồi, không tính thời gian vẽ giao diện. Máy chủ sẵn sàng sau 2,46 giây. Lượt chạy làm nóng riêng mất 276 ms.
- Tập xác thực có 251 bài. Cả 251 tệp khớp MD5 trong manifest. `hiphop_0045.wav` có biên độ đỉnh bằng 0. API dự đoán báo lỗi tín hiệu, còn API mô phỏng trả HTTP 500 ở cả hai môi trường nhiễu. Điểm mỗi nhóm tính trên 250 bài có kết quả, gồm cả cảnh báo độ tin cậy thấp.
- Demo hiện dùng 8,192 giây ở giữa bài, mono 16 kHz. Hai mô phỏng cùng SNR 8 dB và seed 42. Quán cà phê là mặc định giao diện. Đường phố là phép đối chiếu bổ sung. Đây là hai điều kiện cố định, chưa đại diện cho mọi môi trường thu.
- Mỗi lượt mô phỏng gồm xử lý môi trường, dự đoán cả hai phiên bản và trả âm thanh. Không so trực tiếp thời gian đó với một lượt dự đoán đơn.

## Kết quả trên máy cá nhân

| Điều kiện | Đúng | Top‑1 | Top‑3 | Macro-F1 | Trung vị | P95 |
|---|---:|---:|---:|---:|---:|---:|
| Tệp gốc | 73/250 | 29,2% | 57,2% | 27,08% | 62,11 ms | 68,64 ms |
| Quán cà phê | 40/250 | 16,0% | 42,4% | 9,01% | 136,12 ms | 151,60 ms |
| Đường phố | 73/250 | 29,2% | 52,4% | 25,27% | 136,07 ms | 149,19 ms |

Đỉnh bộ nhớ của tiến trình phục vụ là 276,03 MiB. Hai lượt đo tệp gốc và quán cà phê cho cùng nhãn trên tất cả bài hợp lệ. Nhãn bản gốc trong cả hai mô phỏng đều khớp với nhãn từ API tải tệp.

**Quán cà phê là điểm yếu lớn nhất trong các điều kiện đã đo.** Mô hình dự đoán Metal 203 lần, trong đó 176 lần sai. Có 59 bài chuyển từ đúng sang sai và 26 bài chuyển từ sai sang đúng. Với đường phố, hai con số đều là 33, dù 160 bài đổi nhãn. Cần kiểm tra riêng tác động của bộ lọc micro, tiếng vang và loại nhiễu trước khi kết luận nguyên nhân.

**Điểm tin cậy cao vẫn có thể sai.** Trong mô phỏng quán cà phê, 158 dự đoán đạt ngưỡng 80% nhưng chỉ 26 đúng (16,5%). Trên tệp gốc, 25/62 dự đoán vượt hoặc bằng ngưỡng này là đúng. Đổi ngưỡng cảnh báo không tự cải thiện tỷ lệ đúng Top‑1.

### Số bài nhận diện đúng theo thể loại

| Thể loại | Số bài | Gốc | Quán cà phê | Đường phố |
|---|---:|---:|---:|---:|
| Blues | 29 | 12 | 7 | 6 |
| Classical | 27 | 7 | 4 | 11 |
| Country | 24 | 7 | 0 | 5 |
| Disco | 27 | 19 | 0 | 13 |
| Hip-hop | 26 | 5 | 0 | 9 |
| Jazz | 24 | 2 | 1 | 4 |
| Metal | 27 | 8 | 27 | 22 |
| Pop | 23 | 7 | 0 | 0 |
| Reggae | 25 | 6 | 0 | 2 |
| Rock | 18 | 0 | 1 | 1 |

## Mẫu trình diễn và Render Free

| Luồng | Đúng | Trung vị HTTP | P95 |
|---|---:|---:|---:|
| Mẫu mặc định Local | 6/10 | 59,81 ms | 64,02 ms |
| Mẫu đóng gói chạy trên Local | 2/10 | 61,34 ms | 62,01 ms |
| Mẫu có sẵn trên Render | 2/10 | 2,14 giây | 2,60 giây |

Trong 10 mẫu mặc định Local có 9 bài huấn luyện và 1 bài xác thực. Mười mẫu đóng gói thuộc tập test. Không dùng các mẫu này để chọn mô hình. Trên Render, cả 10 kết quả Top‑3 và điểm số trả về đều khớp với mẫu đóng gói chạy trên Local. Chưa đối chiếu byte tệp trên máy chủ.

Render đang hoạt động khi đo, báo 343 MiB tại thời điểm truy vấn. Đây chưa phải phép đo đỉnh RAM hay thời gian khởi động nguội. Chỉ gọi các mẫu có sẵn trên Render, không tải nhạc lên. Không suy rộng điểm 2/10 thành độ chính xác chung trên Render.

## Đề xuất cho lần so sánh tiếp theo

- Trước khi thử mô hình lớn, kiểm tra tính nhất quán giữa tiền xử lý lúc huấn luyện và lúc chạy demo. Đặc biệt xem lại chuẩn hóa, thứ tự nhãn, đặc trưng phổ và cách mô phỏng quán cà phê. So một đoạn với nhiều đoạn trên cùng mô hình để tách ảnh hưởng.
- Mục tiêu đề xuất trên cùng tập xác thực là tăng ít nhất 5 điểm phần trăm ở bản gốc và quán cà phê, tương ứng ít nhất 86 và 53 bài đúng trên 250. Đường phố giữ ít nhất 73 bài đúng. Macro-F1 mỗi nhóm không giảm. Đề xuất giới hạn P95 Local cho một tệp là 500 ms, tách riêng thời gian mô phỏng. Các ngưỡng này cần được người dùng chốt.
- Chưa có nhạc ngoài và bản thu micro thực. Chưa đặt mục tiêu cho hai nguồn này hay kết luận về toàn bộ tập trên Render. Giữ riêng phần kiểm thử còn lại đến khi nghiệm thu.

[Hướng dẫn chạy lại](demo-evaluation.md) · [Chỉ số Local](../reports/demo_eval/local-baseline/metrics.json) · [Ma trận nhầm lẫn](../reports/demo_eval/local-baseline/confusion.csv) · [Dự đoán từng lượt](../reports/demo_eval/local-baseline/predictions.jsonl) · [Chỉ số Render](../reports/demo_eval/render-v1/metrics.json)

Các tệp kết quả chi tiết chỉ lưu trên máy trong thư mục báo cáo được Git bỏ qua.
