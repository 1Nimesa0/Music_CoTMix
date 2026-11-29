"""
Prepare a Kaggle-ready Dataset bundle (and optional Kernel bundle) for Music_CoTMix.

Generates:
  1. kaggle_bundle/metadata.csv            — Compatible with notebooks/Music_Genre_EDA_and_Visualization.ipynb
  2. kaggle_bundle/audio/                  — Junction/link (or copy) of data/audio/ (10 genres, 2,000 WAV tracks)
  3. kaggle_bundle/dataset-metadata.json   — Kaggle Datasets API descriptor
  4. kaggle_bundle/kernel/                 — Optional Kaggle Notebook push bundle (kernel-metadata.json + .ipynb)

Usage:
  python scripts/prepare_kaggle_bundle.py --username <your-kaggle-username>
  kaggle datasets create -p kaggle_bundle --dir-mode zip
  kaggle kernels push -p kaggle_bundle/kernel
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "data" / "MusicGenre" / "manifest.csv"
AUDIO_SRC = ROOT / "data" / "audio"
ESC50_AUDIO_SRC = ROOT / "data" / "esc50" / "ESC-50-master" / "audio"
ESC50_META_SRC = ROOT / "data" / "esc50" / "ESC-50-master" / "meta" / "esc50.csv"
NOTEBOOK_SRC = ROOT / "notebooks" / "Music_Genre_EDA_and_Visualization.ipynb"
BUNDLE_DIR = ROOT / "kaggle_bundle"
KERNEL_BUNDLE_DIR = ROOT / "kaggle_bundle_kernel"


def build_metadata_csv(dest_csv: Path) -> int:
    """Create metadata.csv with `file_path` and `genre` columns expected by the EDA notebook."""
    rows = []
    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rel_path = r["rel_path"].replace("\\", "/")
                rows.append({
                    "track_id": r.get("track_id", Path(rel_path).stem),
                    "genre": r["genre"],
                    "label": r.get("label", ""),
                    "file_path": f"audio/{rel_path}",
                    "duration_s": r.get("duration_s", "30.0"),
                    "sample_rate": r.get("sample_rate", "16000"),
                    "is_exact_dup": r.get("is_exact_dup", "0"),
                    "split": r.get("split", ""),
                })
    else:
        genres = sorted(p.name for p in AUDIO_SRC.iterdir() if p.is_dir())
        for label_idx, g in enumerate(genres):
            for wav in sorted((AUDIO_SRC / g).glob("*.wav")):
                rows.append({
                    "track_id": f"{g}__{wav.stem}",
                    "genre": g,
                    "label": str(label_idx),
                    "file_path": f"audio/{g}/{wav.name}",
                    "duration_s": "30.0",
                    "sample_rate": "16000",
                    "is_exact_dup": "0",
                    "split": "",
                })

    fieldnames = ["track_id", "genre", "label", "file_path", "duration_s", "sample_rate", "is_exact_dup", "split"]
    with dest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def link_or_copy_dir(src_dir: Path, dest_dir: Path, copy_files: bool = False) -> None:
    if dest_dir.exists() or dest_dir.is_symlink():
        if dest_dir.is_symlink() or (os.name == "nt" and dest_dir.is_dir()):
            try:
                os.rmdir(dest_dir)  # removes NTFS junction without deleting target files
            except OSError:
                shutil.rmtree(dest_dir)
        else:
            dest_dir.unlink()

    if not copy_files and os.name == "nt":
        # NTFS directory junction: zero extra disk space, transparent to zip/Kaggle CLI
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(dest_dir), str(src_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    elif not copy_files:
        os.symlink(src_dir, dest_dir, target_is_directory=True)
    else:
        shutil.copytree(src_dir, dest_dir)


def write_dataset_metadata(username: str, slug: str, title: str) -> None:
    meta = {
        "title": title,
        "id": f"{username}/{slug}",
        "licenses": [{"name": "CC0-1.0"}],
        "subtitle": "10-Genre Music Audio + ESC-50 Noise Corpus for Music_CoTMix",
        "description": (
            "Complete audio dataset for Cross-Environment Music Genre Recognition (Music_CoTMix): "
            "(1) 2,000 30-second WAV tracks across 10 music genres (blues, classical, country, disco, "
            "hiphop, jazz, metal, pop, reggae, rock) with zero-leakage split metadata (`metadata.csv`), and "
            "(2) ESC-50 real-world environmental noise corpus (`esc50_audio/` + `esc50.csv`, 2,000 5-second WAV clips "
            "across 50 environmental sound classes) for acoustic domain-shift evaluation."
        ),
        "keywords": ["audio", "music"],
    }
    (BUNDLE_DIR / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def prepare_kernel_bundle(username: str, dataset_slug: str, kernel_slug: str) -> Path:
    kernel_dir = KERNEL_BUNDLE_DIR
    kernel_dir.mkdir(parents=True, exist_ok=True)
    nb_dest = kernel_dir / NOTEBOOK_SRC.name
    shutil.copy2(NOTEBOOK_SRC, nb_dest)

    kmeta = {
        "id": f"{username}/{kernel_slug}",
        "title": "Music Genre EDA and Audio Signal Visualization",
        "code_file": NOTEBOOK_SRC.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "false",
        "enable_gpu": "false",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": [f"{username}/{dataset_slug}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(kmeta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return kernel_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Kaggle Dataset & Kernel bundle for Music_CoTMix.")
    parser.add_argument("--username", default="YOUR_KAGGLE_USERNAME", help="Kaggle username (from kaggle.json)")
    parser.add_argument("--slug", default="music-cotmix-genre-audio", help="Kaggle dataset slug")
    parser.add_argument("--title", default="Music CoTMix 10-Genre Audio Dataset", help="Kaggle dataset title")
    parser.add_argument("--kernel-slug", default="music-genre-eda-and-visualization", help="Kaggle notebook slug")
    parser.add_argument("--copy", action="store_true", help="Copy audio files instead of creating a junction/symlink")
    args = parser.parse_args()

    if not AUDIO_SRC.is_dir():
        print(f"[ERROR] Audio directory not found: {AUDIO_SRC}", file=sys.stderr)
        return 1

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    n_rows = build_metadata_csv(BUNDLE_DIR / "metadata.csv")
    link_or_copy_dir(AUDIO_SRC, BUNDLE_DIR / "audio", copy_files=args.copy)

    if ESC50_AUDIO_SRC.is_dir():
        link_or_copy_dir(ESC50_AUDIO_SRC, BUNDLE_DIR / "esc50_audio", copy_files=args.copy)
    if ESC50_META_SRC.is_file():
        shutil.copy2(ESC50_META_SRC, BUNDLE_DIR / "esc50.csv")

    write_dataset_metadata(args.username, args.slug, args.title)
    kernel_dir = prepare_kernel_bundle(args.username, args.slug, args.kernel_slug)

    print(f"[OK] Prepared Kaggle dataset bundle at: {BUNDLE_DIR}")
    print(f"     - metadata.csv: {n_rows} music tracks")
    print(f"     - audio/: linked from {AUDIO_SRC}")
    if ESC50_AUDIO_SRC.is_dir():
        print(f"     - esc50_audio/: linked from {ESC50_AUDIO_SRC}")
    if ESC50_META_SRC.is_file():
        print(f"     - esc50.csv: copied from {ESC50_META_SRC}")
    print(f"     - dataset-metadata.json: {args.username}/{args.slug}")
    print(f"     - kernel bundle: {kernel_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
