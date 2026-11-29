# Music_CoTMix — Cross-Environment Music Genre Recognition

[![Python 3.11 / 3.13](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/Serving-ONNX%20Runtime%20CPU-005CED.svg)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20Uvicorn-009688.svg)](https://fastapi.tiangolo.com/)
[![Pytest](https://img.shields.io/badge/Tests-95%2F95%20Passing-2ea44f.svg)](tests/)
[![Render Free](https://img.shields.io/badge/Deploy-Render%20Free%20(512MB)-46E3B7.svg)](render.yaml)

> **Version:** `v2.0.0` (`cotmix-audiocnn-onnx-v2.0.0`) · **Last Updated:** `2026-11-29` · **Maintainer:** AI & Data Science Engineering Team (TLU)

### Project Links

| Resource | Description | Link |
| :--- | :--- | :--- |
| **GitHub Repository** | Source code, ONNX Runtime serving, CI/CD & 95 automated tests | [github.com/1Nimesa0/Music_CoTMix](https://github.com/1Nimesa0/Music_CoTMix) |
| **Live Product Demo** | Deployed Web UI & REST API (Render Free) | *[To be updated]* |
| **Dataset & EDA (Kaggle)** | Full 10-genre audio dataset (2,000 WAV tracks) & EDA notebook | [Kaggle Dataset](https://www.kaggle.com/datasets/nimesa12/music-genre-recognition-10-genres) · [EDA Notebook](https://www.kaggle.com/code/nimesa12/music-genre-eda-and-visualization) |
| **UI/UX & System Design** | Interface design & architecture specifications | *[To be updated]* |

---

## 1. Project Overview

**Music_CoTMix** là hệ thống nhận dạng tự động **10 thể loại âm nhạc** (`blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`) từ bản ghi âm có nhiễu môi trường thực tế (quán cà phê, đường phố, khoang xe, hội trường vang dội), phục vụ người dùng cuối qua trình duyệt web và các ứng dụng tích hợp qua REST API. Hệ thống giải quyết bài toán **dịch chuyển miền âm học (acoustic domain shift)** bằng phương pháp thích ứng miền không giám sát **CoTMix 2D Temporal Mixup** trên phổ Log-Mel, đồng thời xuất mô hình tối ưu sang **ONNX Runtime** để chạy ổn định trong giới hạn 512 MB RAM của hạ tầng Render Free.

**Phạm vi phiên bản `v2.0.0`:**
- Chuẩn hóa và kiểm toán dữ liệu chống rò rỉ (loại 328 tệp trùng MD5, chia tách theo bài hát 35/35/15/15, bổ sung tập kiểm thử nhiễu thật ESC-50).
- Khảo sát và so sánh định lượng 6 kiến trúc âm thanh chuyên dụng (`AudioCNN`, `CRNN`, `ShortChunkResNet`, `EfficientAT`, `PANNsCNN14`, `ASTBackbone`) cùng mốc đối chứng `DinoV3`, chọn mô hình tối ưu biên Pareto (`AudioCNN`, 4,06 MB ONNX) cho triển khai sản xuất.
- Dịch vụ suy luận trực tuyến tách biệt huấn luyện (**FastAPI + ONNX Runtime CPU**, không phụ thuộc PyTorch lúc phục vụ) kèm giao diện Web HTML5 hỗ trợ tải tệp, ghi âm micro, giải thích đặc trưng âm học (XAI: MFCC, Delta MFCC, Chroma, Spectral Centroid) và cổng quyết định có con người rà soát (`OK` / `UNCERTAIN` / `FALLBACK`).
- Kiểm thử tự động 95 ca (10 bộ hệ thống AI + 10 kịch bản tấn công bảo mật Red-Team), kiểm thử chịu tải `k6` và đóng gói Docker / CI-CD / Render Blueprint.

---

## 2. System Overview

Hệ thống được tách biệt hoàn toàn giữa **tuyến huấn luyện ngoại tuyến (Offline Training trên GPU)** và **tuyến phục vụ trực tuyến (Online Serving bằng ONNX Runtime CPU)** nhằm loại bỏ nghẽn tài nguyên khi triển khai:

```text
[1. OFFLINE TRAINING — Local GPU Workstation]
  data/audio/ (2.000 WAV -> lọc 328 trùng MD5 -> 1.672 bài duy nhất)
        │
        ▼ (Chia theo bài hát: 35% Clean Src | 35% Noisy Trg | 15% Val | 15% Test + ESC-50)
  CoTMix 2D Temporal Mixup + Confidence-Gated Entropy (PyTorch + CUDA)
        │
        ▼ (export.py: xuất ONNX opset 14, kiểm chứng sai số tối đa 4.52e-6 < 1e-4)
  models/checkpoints/music_cotmix_prod.onnx (4.06 MB) + .meta.json

                         │ (Nạp một lần lúc khởi động — Decoupled Serving)
                         ▼

[2. ONLINE SERVING — Local Server / Docker / Render Free 512 MB RAM]
  User (Web UI / REST API)
        │  POST /predict (WAV, MP3, OGG, FLAC, M4A, WEBM)
        ▼
  FastAPI + Uvicorn (app/main.py — threadpool non-blocking)
        │
        ▼
  Audio Preprocessor + XAI (app/service.py — NumPy/SciPy/Librosa STFT -> Log-Mel [1,1,128,256])
        │
        ▼
  ONNX Runtime CPU Session (p95 = 22.06 ms, standalone RAM = 91.8 MB)
        │
        ▼
  Decision Gate (OK >= 0.80 | UNCERTAIN 0.60–0.80 | FALLBACK < 0.60) ──► JSON + Web UI
```

### Phân rã thành phần & Vị trí thực thi

| Thành phần | Công nghệ chính | Vị trí chạy | Vai trò |
| :--- | :--- | :--- | :--- |
| **Web UI** | HTML5, TailwindCSS, JS | Trình duyệt Client | Tải tệp, ghi âm PCM WAV, hiển thị Top-3, XAI và trạng thái tin cậy. |
| **Backend API** | FastAPI, Uvicorn | Server (`:8000`) | Định tuyến `/health`, `/predict`, `/samples/{genre}`, kiểm tra đầu vào. |
| **Inference Engine** | ONNX Runtime CPU, Librosa, SciPy | Server (trong RAM) | Tiền xử lý Log-Mel, suy luận ONNX và trích đặc trưng XAI trong `< 25 ms`. |
| **Model Artifact** | ONNX (`.onnx` + `.meta.json`) | `models/checkpoints/` | Trọng số đóng băng (`4.06 MB`) kèm siêu dữ liệu frontend và danh sách 10 lớp. |
| **Training Pipeline** | PyTorch 2.6, CUDA 12.4, `timm`, `transformers` | Máy trạm GPU (Offline) | Huấn luyện 6 backbone âm thanh, CoTMix, ablation và xuất ONNX. |

### Cấu trúc thư mục chính

```text
Music_CoTMix/
├── app/
│   ├── main.py                      # FastAPI endpoints & Web UI
│   └── service.py                   # ONNX Runtime inference engine & XAI (không phụ thuộc PyTorch)
├── configs/                         # Cấu hình siêu tham số & mô hình (hparams.py, data_model_configs.py)
├── models/
│   ├── frontends.py                 # Frontend Log-Mel / Fbank thống nhất theo từng backbone
│   ├── models.py                    # 6 backbone âm thanh (AudioCNN..AST) + DinoV3 đối chứng
│   ├── loss.py                      # SupConLoss, NTXentLoss, ConfidenceGatedEntropyLoss
│   └── checkpoints/
│       ├── music_cotmix_prod.onnx   # Mô hình ONNX sản xuất (4.06 MB)
│       └── music_cotmix_prod.meta.json
├── data/
│   ├── README.md                    # Hướng dẫn tải đầy đủ 2.000 tệp WAV từ Kaggle
│   ├── prepare_music_dataset.py     # Lọc trùng MD5, chia tập theo bài hát & tạo ESC-50/SNR
│   ├── augment_environment.py       # Mô phỏng nhiễu màu, RIR Schroeder, SNR & lọc micro
│   ├── MusicGenre/manifest.csv      # Bảng phân chia 0% rò rỉ (không lưu file .pt trên Git)
│   └── demo_samples/                # 10 tệp WAV mẫu (~9 MB, 1 bài/thể loại) cho Docker/UI/CI
├── notebooks/
│   └── Music_Genre_EDA_and_Visualization.ipynb  # Notebook EDA & trực quan hóa âm thanh trên Kaggle
├── experiments/                     # Script EDA, benchmark 59 lượt GPU & đo hiệu năng suy luận
├── scripts/                         # Script vận hành: load_test_k6.js, prepare_kaggle_bundle.py, .bat
├── tests/                           # 10 bộ kiểm thử AI/API + 10 kịch bản tấn công (tests/attacks/)
├── docs/assets/                     # Ảnh minh họa hiển thị trên README
├── algorithms.py, dataloader.py, trainer.py, main.py, export.py, utils.py
├── requirements.txt                 # Phụ thuộc phục vụ sản xuất tinh gọn (ONNX Runtime, không có Torch)
├── requirements-train.txt           # Phụ thuộc huấn luyện GPU đầy đủ (tùy chọn)
└── Dockerfile, docker-compose.yml, render.yaml, .env.example
```

---

## 3. Environment Requirements

| Hạng mục | Phiên bản / Yêu cầu cụ thể | Ghi chú |
| :--- | :--- | :--- |
| **Hệ điều hành** | Windows 10/11 (64-bit) hoặc Ubuntu 22.04 LTS | Đã kiểm thử thực tế trên Windows PowerShell và Linux CI (Ubuntu). |
| **Python** | `3.11.x` (khuyến nghị cho Docker/Render) hoặc `3.13.x` | Đã kiểm chứng trên Python `3.11.9` (Render/CI) và `3.13.3` (Windows). |
| **Serving Runtime** | `onnxruntime >= 1.18.0`, `fastapi >= 0.100.0`, `librosa >= 0.10.0` | Không cần cài PyTorch hoặc GPU để chạy dịch vụ web/API. |
| **Thư viện hệ thống** | `libsndfile1`, `ffmpeg` (Linux/Docker) | Giải mã đa định dạng âm thanh (`wav`, `mp3`, `ogg`, `flac`, `m4a`, `webm`). |
| **Model Artifact** | `models/checkpoints/music_cotmix_prod.onnx` (`4.06 MB`) | Đi kèm `models/checkpoints/music_cotmix_prod.meta.json` (đã có sẵn trong repo). |
| **Phần cứng (Phục vụ)** | CPU 2–4 nhân, RAM >= 512 MB | Tương thích Render Free (RAM thực tế ~223–231 MB khi chạy full FastAPI). |
| **Phần cứng (Huấn luyện)** | NVIDIA GPU >= 8 GB VRAM, RAM 16 GB *(tùy chọn)* | Chỉ cần khi chạy lại chuỗi huấn luyện/ablation (`requirements-train.txt`). |

---

## 4. Setup

Mọi lệnh dưới đây được thực thi tại thư mục gốc của repository (`Music_CoTMix/`).

### Bước 1: Clone repository
```bash
git clone https://github.com/1Nimesa0/Music_CoTMix.git
cd Music_CoTMix
```

### Bước 2: Tạo và kích hoạt môi trường ảo
- **Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
- **Linux / macOS (Bash):**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```
*Kiểm tra kỳ vọng:* Dấu nhắc dòng lệnh hiển thị tiền tố `(.venv)`.

### Bước 3: Cài đặt thư viện phục vụ sản xuất (ONNX Runtime tinh gọn)
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
*(Tùy chọn — chỉ cài nếu cần chạy lại huấn luyện GPU hoặc xuất ONNX)*:
```bash
pip install -r requirements-train.txt
```

### Bước 4: Tạo tệp cấu hình môi trường và kiểm tra tệp mô hình
- **Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
Test-Path models\checkpoints\music_cotmix_prod.onnx
```
- **Linux / macOS (Bash):**
```bash
cp .env.example .env
ls -lh models/checkpoints/music_cotmix_prod.onnx
```
*Kết quả kỳ vọng:* Tệp `models/checkpoints/music_cotmix_prod.onnx` tồn tại với dung lượng `4.06 MB`.

---

## 5. Run & Verify

### 5.1. Khởi chạy dịch vụ cục bộ (Local Server)
Chạy tại thư mục gốc `Music_CoTMix/`:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
*Expected output:*
```text
[Inference Engine] Loaded ONNX model 'models/checkpoints/music_cotmix_prod.onnx' (cotmix-audiocnn-onnx-v2.0.0) on CPU.
[API Startup] Loaded cotmix-audiocnn-onnx-v2.0.0 with backbone 'audiocnn' on cpu.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

### 5.2. Kiểm tra sức khỏe hệ thống (Health Check)
Mở terminal thứ hai và chạy:
```bash
curl http://127.0.0.1:8000/health
```
*Expected JSON response (`200 OK`):*
```json
{
  "status": "ok",
  "model_version": "cotmix-audiocnn-onnx-v2.0.0",
  "backbone": "audiocnn",
  "device": "cpu",
  "ram_usage_mb": 223.2,
  "render_optimized": true,
  "classes": [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock"
  ]
}
```
Mở trình duyệt tại **`http://127.0.0.1:8000`** để trải nghiệm giao diện Web UI:

![Giao diện Web UI chạy trên ONNX Runtime](docs/assets/visual_05_web_ui_dashboard.png)

### 5.3. Chạy bộ kiểm thử tự động (95 ca AI + Bảo mật Red-Team)
```bash
pip install pytest httpx
python -m pytest tests/ -v
```
*Expected output:*
```text
====================== 95 passed in ~24s =======================
```

### 5.4. Chạy bằng Docker hoặc Deploy lên Render Free
- **Docker cục bộ** (chỉ đóng gói 10 tệp mẫu ~9 MB trong `data/demo_samples/`, không copy 1,9 GB kho âm thanh gốc):
```bash
docker build -t music-cotmix:v2-onnx .
docker run -d -p 8000:8000 --name music-cotmix music-cotmix:v2-onnx
curl http://localhost:8000/health
```
- **Render.com (Free Tier — 512 MB RAM):** Kết nối repository lên Render và chọn **New + Blueprint**; Render tự đọc `render.yaml` (`requirements.txt` tinh gọn, `MODEL_PATH=models/checkpoints/music_cotmix_prod.onnx`, `/health`).

---

## 6. Configuration (`.env`)

Tạo tệp `.env` từ mẫu `.env.example` (lưu ý: **luôn commit `.env.example`**, **tuyệt đối không commit `.env`** hay bất kỳ khóa bí mật thật nào lên Git).

```env
HOST=0.0.0.0
PORT=8000
DEBUG=False

DEVICE=cpu
BACKBONE=audiocnn
MODEL_PATH=models/checkpoints/music_cotmix_prod.onnx
ORT_THREADS=2

CONFIDENCE_THRESHOLD=0.80
UNCERTAIN_THRESHOLD=0.60

SAMPLE_RATE=16000
N_MELS=128
N_FFT=2048
HOP_LENGTH=512
TIME_FRAMES=256
```

| Biến môi trường | Kiểu | Mặc định | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `HOST` / `PORT` | String / Int | `0.0.0.0` / `8000` | Địa chỉ lắng nghe và cổng HTTP của Uvicorn. |
| `DEVICE` | String | `cpu` | Thiết bị suy luận (`cpu` cho ONNX Runtime trên Render Free). |
| `BACKBONE` | String | `audiocnn` | Định danh kiến trúc mô hình đang phục vụ. |
| `MODEL_PATH` | Path | `models/checkpoints/music_cotmix_prod.onnx` | Đường dẫn tới tệp mô hình ONNX (tự nạp `.meta.json` đi kèm). |
| `ORT_THREADS` | Int | `2` | Số luồng CPU nội bộ của ONNX Runtime (`intra_op_num_threads`). |
| `CONFIDENCE_THRESHOLD` | Float | `0.80` | Ngưỡng xác suất tối thiểu để trả trạng thái `OK`. |
| `UNCERTAIN_THRESHOLD` | Float | `0.60` | Ngưỡng tối thiểu cho `UNCERTAIN`; dưới ngưỡng này trả `FALLBACK`. |
| `SAMPLE_RATE`, `N_MELS`, `N_FFT`, `HOP_LENGTH`, `TIME_FRAMES` | Int | `16000`, `128`, `2048`, `512`, `256` | Tham số trích phổ Log-Mel đồng bộ tuyệt đối giữa huấn luyện và suy luận. |

---

## 7. AI Model, Benchmarks & Limitations

### 7.1. Hồ sơ mô hình sản xuất

| Thuộc tính | Giá trị thực tế |
| :--- | :--- |
| **Model Artifact** | `models/checkpoints/music_cotmix_prod.onnx` (`4.06 MB`) |
| **Model Version** | `cotmix-audiocnn-onnx-v2.0.0` |
| **Bài toán (Task)** | Phân lớp 10 thể loại âm nhạc xuyên môi trường (UDA: Clean Studio → Noisy Real-World) |
| **Tập dữ liệu huấn luyện** | 1.672 bài hát duy nhất (sau khi loại 328 tệp trùng MD5), chia tách theo bài hát: 585 nguồn sạch / 585 đích nhiễu / 251 kiểm định / 251 kiểm thử (0% rò rỉ) + 2.000 bản ghi nhiễu thật ESC-50 |
| **Đầu vào (Input)** | Tệp âm thanh (`wav`, `mp3`, `ogg`, `flac`, `m4a`, `webm`) → chuẩn hóa mono `16 kHz`, cắt đoạn trung tâm `8,192 s` (`131.072` mẫu) → Log-Mel `[1, 1, 128, 256]` |
| **Đầu ra (Output)** | JSON gồm `status`, `predicted_genre`, `confidence`, `top_predictions` (Top-3), `all_predictions` (10 lớp), `explainability` (MFCC, Delta MFCC, Chroma, Spectral Centroid), `model_version`, `latency_ms` |
| **Cổng quyết định (Thresholds)** | `confidence >= 0.80` → `OK`; `0.60 <= confidence < 0.80` → `UNCERTAIN` (cần người rà soát); `confidence < 0.60` → `FALLBACK` |
| **Sai số xuất ONNX (Parity)** | `max_abs_diff = 4.52e-6` so với PyTorch (`< 1e-4`, PASS) |
| **Hiệu năng CPU (ONNX vs PyTorch)** | ONNX: `p50 = 16.47 ms`, `p95 = 22.06 ms`, RAM độc lập `91.8 MB` (so với PyTorch CPU: `p95 = 35.10 ms`, RAM `515.4 MB` — tiết kiệm **5,6× RAM**) |

### 7.2. Bảng so sánh thực nghiệm 6 mô hình âm thanh & mốc đối chứng DINOv3 (Zero-Leakage)

Toàn bộ kết quả dưới đây được chạy thực tế trên GPU NVIDIA GeForce RTX 4060 Laptop (59 lượt huấn luyện nhóm B1–B4, chọn checkpoint trên tập Validation, không rò rỉ tập Test):

| Mô hình | Tham số | Ckpt (MB) | CPU p95 (ms) | Source-Only Noisy F1 | CoTMix Noisy F1 | CoTMix ESC-50 F1 | Đạt Render Free? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **PANNsCNN14** *(AudioSet-16k)* | 79,7M | 304,2 | 202,3 | 32,92% | **33,98% ± 0,19%** | 34,52% | Không (>100 MB) |
| **ASTBackbone** *(AudioSet)* | 86,2M | 329,0 | 1.151,0 | 30,43% | **31,75% ± 0,33%** | **34,73%** | Không (>100 MB, >1s) |
| *DinoV3 (Đối chứng ảnh)* | 21,4M | 82,2 | 52,1 | — | 28,22% | 29,30% | Loại (Mô hình thị giác) |
| **AudioCNN (Được chọn)** | **1,06M** | **4,59** *(4,06 ONNX)* | **29,96** *(22,06 ONNX)* | 19,18% | **22,96% ± 0,62%** | 25,45% | **Đạt (Pareto tối ưu)** |
| **ShortChunkResNet** | 8,58M | 33,34 | 129,21 | 19,78% | 22,67% ± 1,24% | 25,99% | Đạt |
| **EfficientAT** *(MobileNetV3)* | 4,21M | 16,47 | 31,64 | 19,23% | 22,03% ± 1,19% | 26,27% | Đạt |
| **CRNN** *(BiGRU)* | 0,22M | 1,37 | 15,76 | 15,41% | 17,21% ± 0,97% | 21,16% | Đạt (F1 thấp hơn >2 pp) |

### 7.3. Giới hạn đã biết (Known Limitations)

1. **Vùng nhiễu cực đoan (SNR ≤ −5 dB):** Khi công suất nhiễu nền lớn gấp hơn 3 lần tín hiệu nhạc, cấu trúc hài âm bị che lấp khiến mô hình suy giảm mạnh và chuyển về trạng thái `FALLBACK`.
2. **Bản nhạc giao thoa đa thể loại:** Mô hình hiện phân lớp đơn nhãn (single-label Softmax), nên các bài hát kết hợp nhiều thể loại (ví dụ Jazz-Rock, Pop-Rap) thường phân tán xác suất và kích hoạt trạng thái `UNCERTAIN`.
3. **Khoảng cách giữa mô hình nhẹ và mô hình tiền huấn luyện lớn:** `AudioCNN` tối ưu cho Render Free có khoảng cách ~11 điểm phần trăm so với `PANNsCNN14` tiền huấn luyện trên AudioSet; hướng nâng cấp tiếp theo là chưng cất tri thức (Knowledge Distillation) từ `PANNsCNN14` sang `AudioCNN` kết hợp lượng tử hóa INT8.

---

## 8. Usage, API Reference & Load Testing

### 8.1. Sử dụng qua giao diện Web UI
1. Mở trình duyệt tại `http://127.0.0.1:8000`.
2. Chọn một trong ba nguồn đầu vào: tải tệp âm thanh từ máy, nhấn **Ghi âm trực tiếp** bằng micro (xuất PCM WAV), hoặc bấm chọn một trong 10 nút thể loại mẫu có sẵn.
3. Nhấn **Nhận dạng thể loại** để xem thể loại dự đoán hàng đầu, biểu đồ xác suất Top-3, thẻ giải thích âm học XAI (MFCC, Delta MFCC, Chroma) và nhãn trạng thái `OK` / `UNCERTAIN` / `FALLBACK`.

### 8.2. Sử dụng qua REST API

| Method | Endpoint | Mô tả | Mã lỗi thường gặp |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Kiểm tra trạng thái sống, `model_version`, `ram_usage_mb` và 10 lớp | `500` |
| `POST` | `/predict` | Nhận dạng tệp âm thanh gửi qua `multipart/form-data` (trường `file`) | `400` (sai định dạng), `422` (thiếu `file`), `500` (tệp hỏng/im lặng) |
| `GET` | `/samples/{genre}` | Tải/nghe tệp âm thanh mẫu theo thể loại | `404` (không có thể loại) |
| `POST` | `/sample-predict/{genre}` | Chạy dự đoán trực tiếp trên tệp mẫu đi kèm | `404` (không có thể loại) |

**Ví dụ gọi `POST /predict` bằng `curl`:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "accept: application/json" \
     -F "file=@data/demo_samples/jazz_demo.wav"
```
*Expected response (`200 OK`):*
```json
{
  "status": "OK",
  "predicted_genre": "Jazz",
  "confidence": 0.8412,
  "top_predictions": [
    { "genre": "Jazz", "confidence": 0.8412 },
    { "genre": "Blues", "confidence": 0.0894 },
    { "genre": "Classical", "confidence": 0.0315 }
  ],
  "model_version": "cotmix-audiocnn-onnx-v2.0.0",
  "backbone": "AUDIOCNN (ONNX Runtime CPU — Render Free)",
  "latency_ms": 24.8,
  "device": "cpu"
}
```

### 8.3. Kiểm thử chịu tải với `k6` (Real Benchmark)
Chạy tại thư mục gốc trong khi server `uvicorn` đang hoạt động tại `:8000`:
```bash
k6 run scripts/load_test_k6.js
```
**Kết quả đo thực tế (`10 VUs`, `2 phút`, tệp `data/demo_samples/rock_demo.wav`):**

| Chỉ số | Mục tiêu SLO | Kết quả thực tế (ONNX CPU) | Đánh giá |
| :--- | :--- | :--- | :--- |
| **Tổng số yêu cầu / Kiểm tra** | — | `1.746 requests` (`5.238 / 5.238 checks`) | **PASS** |
| **Độ trễ trung vị (`p50`)** | `< 500 ms` | **`147.72 ms`** | **PASS** |
| **Độ trễ `p95`** | `< 1.500 ms` | **`427.81 ms`** | **PASS** |
| **Tỉ lệ lỗi (`http_req_failed`)** | `< 1.0%` | **`0.00%`** (`0 / 1.746`) | **PASS** |
| **Thông lượng (Throughput)** | `> 60 req/phút` | **`866 req/phút`** (`14.43 req/s`) | **PASS** |

---

## 9. Troubleshooting

| Lỗi thường gặp | Nguyên nhân có thể | Cách xử lý |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'onnxruntime'` | Chưa kích hoạt `.venv` hoặc chưa cài thư viện | Kích hoạt `.venv` và chạy `pip install -r requirements.txt`. |
| `Warning: Model '...' not found` | Đường dẫn `MODEL_PATH` trong `.env` sai hoặc chạy lệnh ngoài thư mục gốc | Chạy lệnh từ thư mục gốc `Music_CoTMix/` và kiểm tra `models/checkpoints/music_cotmix_prod.onnx`. |
| `Address already in use: 8000` | Cổng `8000` đang bị tiến trình khác chiếm | Đổi sang cổng khác (`uvicorn app.main:app --port 8001`) hoặc tắt tiến trình cũ. |
| `HTTP 400: Định dạng file không hỗ trợ` | Tải tệp không phải âm thanh (`.txt`, `.pdf`, `.exe`) | Chuyển tệp sang định dạng âm thanh chuẩn `.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a` hoặc `.webm`. |
| `Tín hiệu âm thanh quá nhỏ hoặc im lặng` | Biên độ đỉnh `< 0.003` (tệp rỗng hoặc micro tắt tiếng) | Bật âm lượng nguồn nhạc lớn hơn hoặc kiểm tra quyền truy cập micro trình duyệt. |
| `CUDA out of memory` *(khi huấn luyện)* | Batch size quá lớn cho VRAM khi chạy `ASTBackbone`/`PANNsCNN14` | Giảm `--batch_size` (ví dụ `4` hoặc `8`) và giữ bật AMP mặc định trong `main.py`. |

---

## 10. Reproducing Offline Training & Dataset Preparation (Optional)

Bộ dữ liệu âm thanh gốc (2.000 tệp WAV, ~1,83 GB) được lưu trữ tách biệt trên Kaggle (xem hướng dẫn tải tại [data/README.md](data/README.md)). Sau khi giải nén vào `data/audio/`:

```bash
# 1. Làm sạch 328 tệp trùng MD5, chia tập theo bài hát 35/35/15/15 và kiểm chứng 0% rò rỉ
python -m data.prepare_music_dataset
python -m data.prepare_music_dataset --verify_split

# 2. Huấn luyện một mô hình cụ thể (AudioCNN, CRNN, ShortChunkResNet, EfficientAT, PANNsCNN14, ASTBackbone)
python main.py --dataset MusicGenre --backbone AudioCNN --seed 0 --device cuda:0

# 3. Xuất mô hình sang ONNX kèm kiểm chứng sai số < 1e-4
python export.py --backbone AudioCNN --checkpoint models/checkpoints/music_cotmix_cnn.pt

# 4. Đóng gói lại bộ dữ liệu & notebook để xuất bản lên Kaggle
python scripts/prepare_kaggle_bundle.py --username <your-kaggle-username>
```

---

## 11. Citation

Nếu bạn tham khảo mã nguồn hoặc phương pháp trong nghiên cứu/học tập, vui lòng trích dẫn công trình nền tảng CoTMix:

```bibtex
@article{eldele2024cotmix,
  author  = {Eldele, Emadeldeen and Ragab, Mohamed and Chen, Zhenghua and Wu, Min and Kwoh, Chee-Keong and Li, Xiaoli},
  journal = {IEEE Transactions on Artificial Intelligence},
  title   = {Contrastive Domain Adaptation for Time-Series Via Temporal Mixup},
  year    = {2024},
  volume  = {5},
  number  = {4},
  pages   = {1185--1194},
  doi     = {10.1109/TAI.2023.3293473}
}
```
