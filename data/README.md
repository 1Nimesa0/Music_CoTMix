# Music_CoTMix Dataset Guide

To keep the GitHub repository lightweight and fast to clone, the full raw audio dataset (**2,000 WAV tracks across 10 genres, ~1.83 GB**), real-world environmental noise corpus (**ESC-50, ~841 MB**), and preprocessed PyTorch tensors (`data/MusicGenre/*.pt`, **~2.95 GB**) are **excluded from Git**.

## What IS Included in This Repository
- `data/demo_samples/` — 10 representative WAV samples (1 per genre, ~9.16 MB total) used by the Web UI demo buttons, Docker image, Render Free deployment, and automated CI tests.
- `data/MusicGenre/manifest.csv` — Zero-leakage track-level split manifest (`train_src` / `train_trg` / `val` / `test`) with MD5 deduplication metadata.
- `data/prepare_music_dataset.py` & `data/augment_environment.py` — Deterministic data preparation and acoustic noise/reverb simulation scripts.

## Downloading the Full Audio Dataset (Kaggle)

The full 10-genre audio dataset (`audio/` + `metadata.csv`) and the accompanying EDA notebook (`notebooks/Music_Genre_EDA_and_Visualization.ipynb`) are hosted on Kaggle:

- **Kaggle Dataset:** [https://www.kaggle.com/datasets/nimesa12/music-genre-recognition-10-genres](https://www.kaggle.com/datasets/nimesa12/music-genre-recognition-10-genres)
- **Kaggle EDA Notebook:** [https://www.kaggle.com/code/nimesa12/music-genre-eda-and-visualization](https://www.kaggle.com/code/nimesa12/music-genre-eda-and-visualization)

### Option 1: Using Kaggle CLI
```bash
pip install kaggle
kaggle datasets download -d nimesa12/music-genre-recognition-10-genres -p data/ --unzip
```
Ensure the extracted genre folders (`blues/`, `classical/`, ..., `rock/`) are placed under `data/audio/`.

### Option 2: Manual Download
1. Download the archive from the Kaggle Dataset link above.
2. Extract the `audio/` folder into `data/audio/` so that paths follow `data/audio/<genre>/<genre>_0001.wav`.

## Reproducing Zero-Leakage Splits
```bash
python -m data.prepare_music_dataset
python -m data.prepare_music_dataset --verify_split
```
