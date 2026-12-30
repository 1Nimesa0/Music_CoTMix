# Music_CoTMix — Cross-Environment Music Genre Recognition

[![Python 3.11 / 3.13](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/Serving-ONNX%20Runtime%20CPU-005CED.svg)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20Uvicorn-009688.svg)](https://fastapi.tiangolo.com/)
[![Pytest](https://img.shields.io/badge/Tests-pytest-2ea44f.svg)](tests/)
[![Render Free](https://img.shields.io/badge/Deploy-Render%20Free%20(512MB)-46E3B7.svg)](render.yaml)

> **Demo v2.1.0** · 2026-12-30 · AI & Data Science Engineering Team (TLU)

### Current demo

The web service uses EfficientAT. On Windows, launch `Demo.exe` or run `python -m scripts.run_demo` from the project root. The launcher selects PANNsCNN14 when its local export is installed, otherwise it uses EfficientAT. Each prediction combines up to three windows. Click a timestamp to hear the corresponding audio.

See [deployment and evaluation results](docs/demo-v21.md) for model selection, reproducible measurements and limitations. The historical experiments below document the original AudioCNN deployment.

### Project Links

| Resource | Description | Link |
| :--- | :--- | :--- |
| **GitHub Repository** | Source code, ONNX Runtime serving, CI/CD & 95 automated tests | [github.com/1Nimesa0/Music_CoTMix](https://github.com/1Nimesa0/Music_CoTMix) |
| **Live Product Demo** | Deployed Web UI & REST API (Render Free) | [music-cotmix-ai.onrender.com](https://music-cotmix-ai.onrender.com/) |
| **Dataset & EDA (Kaggle)** | Full 10-genre audio dataset (2,000 WAV tracks), ESC-50 noise corpus (2,000 WAV) & EDA notebook | [Kaggle Dataset](https://www.kaggle.com/datasets/nimesa12/music-genre-recognition-10-genres) · [EDA Notebook](https://www.kaggle.com/code/nimesa12/music-genre-eda-and-visualization) |
| **UI/UX & System Design** | Interface design & architecture specifications (Figma) | [Figma Design](https://www.figma.com/design/GhEUUn2NShOxYb9hrfa5md/Music?node-id=0-1&t=3FIru8jRy7W2Kr6s-0) |

---

## 1. Project Overview

**Music_CoTMix** is an end-to-end **Cross-Environment Music Genre Recognition** system that classifies **10 music genres** (`blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`) from audio recorded under real-world acoustic noise (cafés, streets, car cabins, reverberant halls). It addresses **acoustic domain shift** (Clean Studio → Noisy Real-World) by adapting **CoTMix** (*Contrastive Domain Adaptation via Temporal Mixup*, Eldele et al., IEEE TAI 2024) from 1D sensor time series to **2D Log-Mel spectrograms**, and exports the Pareto-optimal model to **ONNX Runtime CPU** to run reliably within the **512 MB RAM** budget of Render Free.

**Highlights of `v2.0.0`:**
- **Zero-Leakage Audio Dataset Pipeline:** Audited 2,000 WAV tracks, removed 328 exact MD5 duplicates (1,672 unique tracks), enforced strict track-level splits (`35% Clean Src / 35% Noisy Trg / 15% Val / 15% Test`), and evaluated against real environmental noise from **ESC-50**.
- **6 Audio Backbones + Vision Baseline:** Benchmarked `AudioCNN`, `CRNN`, `ShortChunkResNet`, `EfficientAT`, `PANNsCNN14`, `ASTBackbone`, and `DinoV3` across 59 GPU runs, selecting `AudioCNN` (`4.06 MB` ONNX) as the Pareto-optimal production model for Render Free.
- **Decoupled Production Serving:** Lightweight **FastAPI + ONNX Runtime CPU** backend (no PyTorch dependency at serving time), HTML5 Web UI (file upload, live microphone PCM WAV recording, 10 built-in demo samples), acoustic **XAI** explainability (MFCC, Delta MFCC, Chroma, Spectral Centroid), and a 3-tier Human-in-the-Loop Decision Gate (`OK` / `UNCERTAIN` / `FALLBACK`).
- **Verification & MLOps:** 95 automated tests (10 AI/API test suites + 10 Red-Team security attack suites), Grafana `k6` load testing, Docker containerization, GitHub Actions CI, and Render Blueprint deployment.

---

## 2. Modifications vs. Original CoTMix & Parameter Configuration

This project adapts the original **CoTMix** framework ([Eldele et al., IEEE TAI 2024](https://doi.org/10.1109/TAI.2023.3293473)) — originally designed for **1D multivariate wearable/biomedical time series** (`HAR`, `EEG`, `WISDM`, `HHAR`) — to **2D audio spectrograms** and production serving.

### 2.1. Architectural & Algorithmic Changes vs. Original CoTMix

| Dimension | Original CoTMix (`Eldele et al., 2024`) | Music_CoTMix (`v2.0.0`, Ours) | Rationale |
| :--- | :--- | :--- | :--- |
| **Input Modality** | 1D time-series signals `(B, C, T)` (`HAR`, `EEG`, `WISDM`, `HHAR`) | 2D audio spectrograms `(B, 1, F, T)` via unified per-backbone frontends (`models/frontends.py`: Log-Mel `128×256`, `64×820`, `128×820`, or Fbank `128×1024`) | Preserves harmonic & timbral structure required for music genre recognition |
| **Temporal Mixup Geometry** | 1D circular shift (`torch.roll`) across raw time steps | **Spectrogram-Aware 2D Temporal Mixup** strictly along the time axis (`dim=-1`, window `[-h, +h)` where `h = temporal_shift // 2`); optional `mix_axis="freq"` switch for ablation | Shifting along time mixes temporal dynamics without distorting harmonic pitch bins on the frequency axis |
| **Target Entropy Loss** | Unconditional `ConditionalEntropyLoss` applied to all target samples | **`ConfidenceGatedEntropyLoss(threshold=0.60)`** (`models/loss.py`), configurable via `--disable_gating` | Prevents error amplification when target audio is heavily corrupted by low-SNR noise |
| **Feature Backbones** | Single lightweight 1D CNN encoder | **6 dedicated 2D audio backbones** (`AudioCNN`, `CRNN`, `ShortChunkResNet`, `EfficientAT`, `PANNsCNN14`, `ASTBackbone`) + `DinoV3` vision control (`models/models.py`) | Enables systematic Pareto comparison across accuracy, model size, and CPU latency |
| **Optimizer & Precision** | `Adam` (`lr=1e-3`, `wd=1e-4`), FP32 | **`AdamW`** with **per-backbone LR/weight-decay/batch/epoch presets** (`BACKBONE_HPARAMS`) + **CUDA AMP (FP16)** (`torch.amp.autocast` & `GradScaler`) | Stabilizes fine-tuning of large pretrained audio transformers (`AST`, `CNN14`) within 8 GB VRAM |
| **Training Modes & Ablations** | Standard CoTMix adaptation only | Built-in switches in `algorithms.py`: `no_adapt` (Source-Only), `target_supervised` (Upper Bound), `disable_gating`, `drop_loss ∈ {supcon, ntxent, entropy}`, `mix_axis ∈ {time, freq}` | Supports reproducible ablation studies (Groups B1–B4) from a single unified trainer |
| **Evaluation & Leakage Control** | Pre-split sensor datasets | MD5 deduplication (328 duplicates removed), track-level split (`35/35/15/15`), synthetic acoustic simulator (colored noise, Schroeder RIR, mic filter) + real **ESC-50** noise test set | Guarantees 0% track leakage and validates real-world acoustic generalization |
| **Deployment & Safety** | Research training scripts only | Decoupled **ONNX Runtime CPU** serving (`export.py`, parity `< 4.52e-6`), FastAPI + Web UI, XAI features, 3-tier Confidence Gate, 95 Pytest & Red-Team tests | Production-ready within 512 MB RAM (Render Free), saving **5.6× RAM** vs. PyTorch CPU |

### 2.2. CoTMix Hyperparameter Comparison (`configs/hparams.py`)

| Parameter | Original `HAR` | Original `EEG` | Original `WISDM` / `HHAR` | **Music_CoTMix (`MusicGenre`)** | Purpose / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `mix_ratio` | `0.90` | `0.79` | `0.72` / `0.52` | **`0.80`** | Preserves 80% dominant spectrogram + 20% temporally shifted cross-domain view |
| `temporal_shift` | `14` | `300` | `14` | **`16`** | 16 Mel frames (`h = 8` → `±8` frames ≈ `±0.25s`, total window `~0.51s` at `16 kHz`, `hop=512`) |
| `src_cls_weight` | `0.78` | `0.96` | `0.98` / `0.80` | **`1.00`** | Anchors supervised 10-genre classification on clean studio source audio |
| `src_supCon_weight` | `0.10` | `0.10` | `0.10` | **`0.15`** | Strengthened supervised contrastive alignment (`SupConLoss`, `τ = 0.2`) across source-dominant mixups |
| `trg_cont_weight` | `0.10` | `0.10` | `0.10` | **`0.15`** | Strengthened target-dominant contrastive alignment (`NTXentLoss`, `τ = 0.2`, cosine similarity) |
| `trg_entropy_weight` | `0.05` | `0.05` | `0.05` | **`0.05`** | Weight on target entropy minimization |
| `entropy_threshold` | *N/A* | *N/A* | *N/A* | **`0.60`** | **New:** Confidence gate threshold — only target samples with `max(p) >= 0.60` contribute to entropy loss |
| `optimizer` | `Adam` | `Adam` | `Adam` | **`AdamW`** | Decoupled weight decay for CNN & Transformer audio backbones |

### 2.3. Per-Backbone Training Configuration (`BACKBONE_HPARAMS` in `configs/hparams.py`)

| Backbone | Frontend Input | Pretrained Weights | Learning Rate | Weight Decay | Batch Size | Epochs |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`AudioCNN`** *(Production)* | Log-Mel `128×256` | No (from scratch) | `1e-3` | `1e-4` | `32` | `30` |
| **`CRNN`** *(BiGRU)* | Log-Mel `128×256` | No (from scratch) | `1e-3` | `1e-4` | `32` | `30` |
| **`ShortChunkResNet`** | Log-Mel `128×256` | No (from scratch) | `5e-4` | `1e-4` | `16` | `30` |
| **`EfficientAT`** *(MobileNetV3)* | Log-Mel `128×820` | Yes (MobileNetV3) | `3e-4` | `1e-2` | `16` | `25` |
| **`PANNsCNN14`** | Log-Mel `64×820` | Yes (AudioSet-16k) | `1e-4` | `1e-4` | `16` | `15` |
| **`ASTBackbone`** | Fbank `128×1024` | Yes (AudioSet AST) | `3e-5` | `1e-2` | `8` | `12` |
| *`DinoV3` (Vision Control)* | Log-Mel `128×256` | No (ViT-Small) | `5e-5` | `1e-2` | `16` | `20` |

### 2.4. Loss Functions: Mathematical Formulation, Differences & Motivation

In `algorithms.py` and `models/loss.py`, the total adaptation objective combines **four complementary loss terms** (computed in FP32 for numerical stability under CUDA AMP, with gradient clipping `max_norm = 5.0`):

```math
\mathcal{L}_{\text{total}} = \lambda_{\text{cls}} \mathcal{L}_{\text{CE}}^{(s)} + \lambda_{\text{sup}} \mathcal{L}_{\text{SupCon}}^{(s)} + \lambda_{\text{ntx}} \mathcal{L}_{\text{NT-Xent}}^{(t)} + \lambda_{\text{ent}} \mathcal{L}_{\text{GatedEnt}}^{(t)}
```

with default weights for `MusicGenre`: $\lambda_{\text{cls}} = 1.00$, $\lambda_{\text{sup}} = 0.15$, $\lambda_{\text{ntx}} = 0.15$, $\lambda_{\text{ent}} = 0.05$.

#### 1. Source Supervised Cross-Entropy ($\mathcal{L}_{\text{CE}}^{(s)}$)

```math
\mathcal{L}_{\text{CE}}^{(s)} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp\left(z_{i, y_i}^{(s)}\right)}{\sum_{c=1}^{C} \exp\left(z_{i, c}^{(s)}\right)}
```
- **Difference vs. Original CoTMix:** Same formulation; weight raised to `1.00` (vs. `0.78–0.98` in original benchmarks).
- **Why it is needed:** Since target noisy recordings are unlabeled (Unsupervised Domain Adaptation), $\mathcal{L}_{\text{CE}}^{(s)}$ anchors the 10-genre semantic decision boundaries using labeled studio-clean source tracks.

#### 2. Source-Dominant Supervised Contrastive Loss ($\mathcal{L}_{\text{SupCon}}^{(s)}$ — `SupConLoss`)
For each source track, we form two views — the clean spectrogram logits $z_i^{(s)}$ and the source-dominant 2D temporal mixup logits $\tilde{z}_i^{(s)}$ — L2-normalize them ($\hat{z} = z / \|z\|_2$), and pull same-genre pairs $P(i)$ together across all $2N$ views (`contrast_mode='all'`, temperature $\tau = 0.2$):

```math
\mathcal{L}_{\text{SupCon}}^{(s)} = \frac{1}{2N} \sum_{i \in I} \frac{-\tau}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp\left(\hat{z}_i \cdot \hat{z}_p / \tau\right)}{\sum_{a \in A(i)} \exp\left(\hat{z}_i \cdot \hat{z}_a / \tau\right)}
```
- **Difference vs. Original CoTMix:** Added explicit L2 feature normalization for FP16 AMP stability and increased weight from `0.10` → `0.15`.
- **Why it is needed:** Teaches the encoder to cluster tracks of the *same genre* regardless of injected background noise (20% temporally shifted target spectrogram), directly building noise invariance in the latent space.

#### 3. Target-Dominant Contrastive Loss ($\mathcal{L}_{\text{NT-Xent}}^{(t)}$ — `NTXentLoss`)
For each unlabeled noisy target track, its original logits $z_i^{(t)}$ and its target-dominant 2D temporal mixup logits $\tilde{z}_i^{(t)}$ form a positive pair $(k, k^+)$ using cosine similarity $\text{sim}(u, v) = \frac{u^\top v}{\|u\|_2 \|v\|_2}$ and temperature $\tau = 0.2$:

```math
\mathcal{L}_{\text{NT-Xent}}^{(t)} = \frac{1}{2N} \sum_{k=1}^{2N} -\log \frac{\exp\left(\text{sim}(z_k, z_{k^+}) / \tau\right)}{\sum_{j=1, j \neq k}^{2N} \exp\left(\text{sim}(z_k, z_j) / \tau\right)}
```
- **Difference vs. Original CoTMix:** Refactored to compute correlation masks dynamically from the runtime batch size (preventing crashes on the final partial batch) and increased weight from `0.10` → `0.15`.
- **Why it is needed:** Aligns unlabeled real-world noisy target recordings with their cleaner target-dominant cross-domain views without requiring target labels, shrinking the Clean-to-Noisy domain shift.

#### 4. Confidence-Gated Conditional Entropy Loss ($\mathcal{L}_{\text{GatedEnt}}^{(t)}$ — `ConfidenceGatedEntropyLoss`)
Let $p_i = \text{softmax}(z_i^{(t)})$ be the predicted genre distribution for target sample $i$, with Shannon entropy $H(p_i) = -\sum_{c=1}^{C} p_{i,c} \log p_{i,c}$ and confidence gate mask $m_i = \mathbb{I}(\max_c p_{i,c} \ge \theta)$ ($\theta = 0.60$):

```math
\mathcal{L}_{\text{GatedEnt}}^{(t)} =
\begin{cases}
\dfrac{\sum_{i=1}^{N} m_i H(p_i)}{\sum_{i=1}^{N} m_i + \epsilon}, & \text{if } \sum_{i=1}^{N} m_i > 0 \\[10pt]
0.1 \cdot \dfrac{1}{N} \sum_{i=1}^{N} H(p_i), & \text{otherwise (soft fallback)}
\end{cases}
```
- **Difference vs. Original CoTMix (Key Algorithmic Change):** Original CoTMix applies **unconditional** `ConditionalEntropyLoss` ($\frac{1}{N}\sum_{i=1}^{N} H(p_i)$) to *every* target sample. We replace it with **`ConfidenceGatedEntropyLoss(threshold=0.60)`** plus a `0.1×` soft fallback (keeping gradients alive early in training; toggleable via `--disable_gating`).
- **Why it is needed:** Real-world noisy audio (e.g., low-SNR street/café noise) contains severely corrupted clips whose initial predictions are wrong. Unconditional entropy minimization forces the network to become **overconfident on wrong classes (entropy collapse)**; confidence gating sharpens target decision boundaries *only* on reliable predictions ($\max_c p_{i,c} \ge 0.60$).

#### Summary Comparison of Loss Components

| Loss Term | Code (`models/loss.py`) | Weight | Changed vs. Original CoTMix? | Role in Music_CoTMix |
| :--- | :--- | :---: | :--- | :--- |
| **Source CE** | `nn.CrossEntropyLoss` | `1.00` | Weight tuned (`1.00` vs. `0.78–0.98`) | Anchors supervised 10-genre classification on clean studio audio |
| **Source SupCon** | `SupConLoss` (`τ=0.2`) | `0.15` | L2-normalized + weight `0.10 → 0.15` | Enforces noise-invariant genre clusters via source-dominant mixup |
| **Target NT-Xent** | `NTXentLoss` (`τ=0.2`) | `0.15` | Dynamic batch mask + weight `0.10 → 0.15` | Bridges Clean→Noisy domain gap on unlabeled target audio |
| **Target Entropy** | `ConfidenceGatedEntropyLoss` (`θ=0.60`) | `0.05` | **New:** replaces unconditional entropy | Sharpens confident target predictions while preventing entropy collapse |

---

## 3. System Architecture & Repository Structure

The architecture strictly decouples **Offline GPU Training** from **Online ONNX Runtime CPU Serving**:

```text
[1. OFFLINE TRAINING — Local GPU Workstation]
  Kaggle Dataset (2,000 WAV -> 328 MD5 duplicates removed -> 1,672 unique tracks)
        │
        ▼ (Zero-leakage track split: 35% Clean Src | 35% Noisy Trg | 15% Val | 15% Test + ESC-50)
  CoTMix 2D Temporal Mixup + Confidence-Gated Entropy (PyTorch + CUDA AMP)
        │
        ▼ (export.py: ONNX opset 14, verified max_abs_diff = 4.52e-6 < 1e-4)
  models/checkpoints/music_cotmix_prod.onnx (4.06 MB) + .meta.json

                         │ (Loaded once at startup — Decoupled Serving)
                         ▼

[2. ONLINE SERVING — Local Server / Docker / Render Free (512 MB RAM)]
  User (Web UI / REST API)
        │  POST /predict (WAV, MP3, OGG, FLAC, M4A, WEBM)
        ▼
  FastAPI + Uvicorn (app/main.py — non-blocking threadpool)
        │
        ▼
  Audio Preprocessor + XAI (app/service.py — Librosa/SciPy STFT -> Log-Mel [1,1,128,256])
        │
        ▼
  ONNX Runtime CPU Session (p95 = 22.06 ms, standalone RAM = 91.8 MB)
        │
        ▼
  Decision Gate (OK >= 0.80 | UNCERTAIN 0.60–0.80 | FALLBACK < 0.60) ──► JSON + Web UI
```

### Directory Structure

```text
Music_CoTMix/
├── .github/workflows/ci.yml         # GitHub Actions CI: Flake8 lint + 95 Pytest cases
├── app/
│   ├── main.py                      # FastAPI endpoints & HTML5 Web UI
│   └── service.py                   # ONNX Runtime CPU inference engine & XAI (zero PyTorch dep)
├── configs/
│   ├── data_model_configs.py        # Dataset & spectrogram dimensions
│   ├── hparams.py                   # CoTMix & per-backbone hyperparameters (BACKBONE_HPARAMS)
│   └── sweep_params.py              # Hyperparameter sweep definitions
├── models/
│   ├── frontends.py                 # Unified Log-Mel / Fbank frontends per backbone
│   ├── models.py                    # 6 audio backbones (AudioCNN..AST) + DinoV3 control
│   ├── loss.py                      # SupConLoss, NTXentLoss, ConfidenceGatedEntropyLoss
│   └── checkpoints/
│       ├── music_cotmix_prod.onnx   # Production ONNX artifact (4.06 MB)
│       └── music_cotmix_prod.meta.json
├── data/
│   ├── README.md                    # Instructions to download the full 2,000-track dataset from Kaggle
│   ├── prepare_music_dataset.py     # MD5 deduplication, track-level splits & ESC-50/SNR evaluation sets
│   ├── augment_environment.py       # Colored noise, Schroeder RIR reverb, SNR & microphone filter
│   ├── MusicGenre/manifest.csv      # Zero-leakage split manifest (raw .wav & .pt excluded from Git)
│   └── demo_samples/                # 10 bundled WAV samples (~9 MB, 1/genre) for Web UI, Docker & CI
├── notebooks/
│   └── Music_Genre_EDA_and_Visualization.ipynb  # Kaggle EDA & audio signal visualization notebook
├── experiments/                     # EDA scripts, 59-run GPU benchmark & CPU latency benchmark
├── scripts/                         # Ops utilities: load_test_k6.js, prepare_kaggle_bundle.py, .bat
├── tests/                           # 10 AI/API test suites + 10 Red-Team security tests (tests/attacks/)
├── docs/assets/                     # README visual assets
├── algorithms.py, dataloader.py, trainer.py, main.py, export.py, utils.py
├── requirements.txt                 # Lean production serving dependencies (ONNX Runtime, no PyTorch)
├── requirements-train.txt           # Full GPU training & export dependencies (optional)
└── Dockerfile, docker-compose.yml, render.yaml, .env.example
```

---

## 4. Environment Requirements & Quick Setup

| Component | Requirement | Notes |
| :--- | :--- | :--- |
| **OS** | Windows 10/11 (64-bit) or Ubuntu 22.04 LTS | Verified on Windows PowerShell and Ubuntu CI |
| **Python** | `3.11.x` (recommended for Docker/Render) or `3.13.x` | Verified on Python `3.11.9` and `3.13.3` |
| **Serving Runtime** | `onnxruntime >= 1.18.0`, `fastapi >= 0.100.0`, `librosa >= 0.10.0` | No PyTorch or GPU required for serving |
| **System Libraries** | `libsndfile1`, `ffmpeg` (Linux/Docker) | Multi-format decoding (`wav`, `mp3`, `ogg`, `flac`, `m4a`, `webm`) |
| **Serving Hardware** | 2–4 CPU cores, >= 512 MB RAM | Render Free compatible (~223–231 MB RSS with full FastAPI) |
| **Training Hardware** | NVIDIA GPU >= 8 GB VRAM, 16 GB RAM *(optional)* | Only needed for re-running offline GPU training (`requirements-train.txt`) |

### Step 1: Clone & Create Virtual Environment
```bash
git clone https://github.com/1Nimesa0/Music_CoTMix.git
cd Music_CoTMix
python -m venv .venv
```
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Linux / macOS:** `source .venv/bin/activate`

### Step 2: Install Production Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
# Optional — only if you want to run GPU training or ONNX export:
# pip install -r requirements-train.txt
```

### Step 3: Configure Environment
```bash
cp .env.example .env   # On Windows PowerShell: Copy-Item .env.example .env
```
*(Never commit `.env` or API secrets to Git.)*

---

## 5. Run, Test & Deploy

### 5.1. Start Local Inference Server
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
Open **`http://127.0.0.1:8000`** for the interactive Web UI, or verify via `GET /health`:
```bash
curl http://127.0.0.1:8000/health
```

![Web UI running on ONNX Runtime CPU](docs/assets/visual_05_web_ui_dashboard.png)

### 5.2. Run Automated Test Suite (95 AI + Red-Team Security Tests)
```bash
pip install pytest httpx
python -m pytest tests/ -v
```
*Expected output:* `95 passed` (automatically uses `data/demo_samples/` when the full Kaggle audio folder `data/audio/` is not present).

### 5.3. Docker & Render Free Deployment
```bash
docker build -t music-cotmix:v2-onnx .
docker run -d -p 8000:8000 --name music-cotmix music-cotmix:v2-onnx
curl http://localhost:8000/health
```
- **Render.com (Free Tier — 512 MB RAM):** Connect the repository and select **New + Blueprint**; Render automatically reads [`render.yaml`](render.yaml).

---

## 6. Runtime Configuration (`.env`)

| Variable | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `HOST` / `PORT` | String / Int | `0.0.0.0` / `8000` | Uvicorn bind host and port |
| `DEVICE` | String | `cpu` | Inference device (`cpu` for ONNX Runtime on Render Free) |
| `BACKBONE` | String | `efficientat` | Model metadata takes precedence |
| `MODEL_PATH` | Path | `models/checkpoints/efficientat.onnx` | Path to ONNX model (auto-loads sibling `.meta.json`) |
| `DEMO_WINDOWS` | Integer | `3` | Maximum analysis windows per track (1, 3 or 5) |
| `ORT_THREADS` | Int | `2` | ONNX Runtime `intra_op_num_threads` |
| `CONFIDENCE_THRESHOLD` | Float | `0.80` | Minimum probability for `OK` status |
| `UNCERTAIN_THRESHOLD` | Float | `0.60` | Minimum probability for `UNCERTAIN`; below this returns `FALLBACK` |
| `SAMPLE_RATE`, `N_MELS`, `N_FFT`, `HOP_LENGTH`, `TIME_FRAMES` | Int | `16000`, `128`, `2048`, `512`, `256` | Log-Mel spectrogram parameters synchronized between training and serving |

---

## 7. Benchmarks & Known Limitations

### 7.1. Zero-Leakage Backbone Comparison (59 GPU Runs on RTX 4060 Laptop)

All checkpoints were selected strictly on the noisy validation split with zero track leakage to Test:

| Backbone | Params | Ckpt (MB) | CPU p95 (ms) | Source-Only Noisy F1 | CoTMix Noisy F1 | CoTMix ESC-50 F1 | Render Free? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **PANNsCNN14** *(AudioSet-16k)* | 79.7M | 304.2 | 202.3 | 32.92% | **33.98% ± 0.19%** | 34.52% | No (>100 MB) |
| **ASTBackbone** *(AudioSet)* | 86.2M | 329.0 | 1,151.0 | 30.43% | **31.75% ± 0.33%** | **34.73%** | No (>100 MB, >1s) |
| *DinoV3 (Vision Control)* | 21.4M | 82.2 | 52.1 | — | 28.22% | 29.30% | Excluded (vision model) |
| **AudioCNN (Selected)** | **1.06M** | **4.59** *(4.06 ONNX)* | **29.96** *(22.06 ONNX)* | 19.18% | **22.96% ± 0.62%** | 25.45% | **Yes (Pareto Optimal)** |
| **ShortChunkResNet** | 8.58M | 33.34 | 129.21 | 19.78% | 22.67% ± 1.24% | 25.99% | Yes |
| **EfficientAT** *(MobileNetV3)* | 4.21M | 16.47 | 31.64 | 19.23% | 22.03% ± 1.19% | 26.27% | Yes |
| **CRNN** *(BiGRU)* | 0.22M | 1.37 | 15.76 | 15.41% | 17.21% ± 0.97% | 21.16% | Yes (lower F1) |

- **ONNX vs. PyTorch CPU:** `max_abs_diff = 4.52e-6` (`< 1e-4`, PASS); ONNX Runtime achieves `p50 = 16.47 ms`, `p95 = 22.06 ms`, standalone RAM `91.8 MB` vs. PyTorch CPU `p95 = 35.10 ms`, RAM `515.4 MB` (**5.6× RAM reduction**).

### 7.2. Load Testing (`k6` — 10 VUs, 2 Minutes)
```bash
k6 run scripts/load_test_k6.js
```
| Metric | SLO Target | Observed (ONNX CPU) | Status |
| :--- | :--- | :--- | :--- |
| **Requests / Checks** | — | `1,746 requests` (`5,238 / 5,238 checks`) | **PASS** |
| **Median Latency (`p50`)** | `< 500 ms` | **`147.72 ms`** | **PASS** |
| **Tail Latency (`p95`)** | `< 1,500 ms` | **`427.81 ms`** | **PASS** |
| **Error Rate (`http_req_failed`)** | `< 1.0%` | **`0.00%`** (`0 / 1,746`) | **PASS** |
| **Throughput** | `> 60 req/min` | **`866 req/min`** (`14.43 req/s`) | **PASS** |

### 7.3. Known Limitations
1. **Extreme Noise Regimes (`SNR <= -5 dB`):** When background noise power exceeds music power by >3×, harmonic structures are masked and predictions degrade toward `FALLBACK`.
2. **Cross-Genre Tracks:** Single-label Softmax classification distributes probability across genres for hybrid songs (e.g., Jazz-Rock, Pop-Rap), triggering `UNCERTAIN`.
3. **Capacity Gap vs. Large Pretrained Models:** Lightweight `AudioCNN` trails AudioSet-pretrained `PANNsCNN14` by ~11 F1 points; future work targets Knowledge Distillation (`PANNsCNN14` → `AudioCNN`) with INT8 quantization.

---

## 8. REST API Reference

| Method | Endpoint | Description | Common Errors |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Health status, `model_version`, `ram_usage_mb`, and 10 classes | `500` |
| `POST` | `/predict` | Classify uploaded audio via `multipart/form-data` (`file` field) | `400` (invalid format), `422` (missing file), `500` (corrupt/silent) |
| `GET` | `/samples/{genre}` | Stream bundled demo audio for a genre | `404` |
| `POST` | `/sample-predict/{genre}` | Run inference directly on a bundled demo sample | `404` |

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "accept: application/json" \
     -F "file=@data/demo_samples/jazz_demo.wav"
```

---

## 9. Reproducing Offline Training & Dataset Preparation (Optional)

The full 2,000-track audio dataset (~1.83 GB) is hosted separately on Kaggle (see [data/README.md](data/README.md) for download instructions). After extracting into `data/audio/`:

```bash
# 1. Deduplicate 328 MD5 duplicates, build zero-leakage 35/35/15/15 splits, and verify 0% leakage
python -m data.prepare_music_dataset
python -m data.prepare_music_dataset --verify_split

# 2. Train a specific backbone (AudioCNN, CRNN, ShortChunkResNet, EfficientAT, PANNsCNN14, ASTBackbone)
python main.py --dataset MusicGenre --backbone AudioCNN --seed 0 --device cuda:0

# 3. Export trained checkpoint to ONNX with parity verification (< 1e-4)
python export.py --backbone AudioCNN --checkpoint models/checkpoints/music_cotmix_cnn.pt

# 4. Package dataset & EDA notebook for Kaggle publishing
python scripts/prepare_kaggle_bundle.py --username nimesa12 --slug music-genre-recognition-10-genres
```

---

## 10. Citation

If you build upon this codebase or methodology, please cite the original CoTMix paper:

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
