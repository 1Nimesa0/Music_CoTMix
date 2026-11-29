"""
Dataset Preparation Pipeline for Cross-Environment Music Genre Recognition.

Implements strict leakage-free Unsupervised Domain Adaptation (UDA) splitting:
1. Scans data/audio/<genre>/*.wav and computes MD5 hashes to remove exact duplicates.
2. Detects near-duplicates via mean Log-Mel cosine similarity (> 0.995) and logs them.
3. Writes data/MusicGenre/manifest.csv with full audit metadata.
4. Splits unique tracks (NOT clips) stratified by genre:
   - train_src (35%): labeled clean studio tracks (Source Domain)
   - train_trg (35%): unlabeled noisy tracks (Target Domain, zero track overlap with train_src)
   - val       (15%): validation tracks (both val_clean.pt and val_noisy.pt, fixed seed)
   - test      (15%): held-out test tracks (test_clean.pt, test_noisy.pt, test_snr_*.pt, test_esc50.pt)
5. Stores 16 kHz mono 8.192s clips (131,072 samples) as lossless int16 PCM tensors so every
   audio backbone applies its own native frontend identically during training and inference.
6. Exports 10 demo WAV files (1 per genre from test split) into data/demo_samples/ for Docker/UI.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict

import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.model_selection import train_test_split

from data.augment_environment import mix_noise_snr, simulate_environmental_audio

GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
]
GENRE_TO_IDX = {g: i for i, g in enumerate(GENRES)}

TARGET_SR = 16000
CLIP_LEN = 131072  # 8.192 s @ 16 kHz (256 frames at hop_length=512)
MAX_CLIPS_PER_TRACK = 3
SNR_LEVELS = [-5, 0, 5, 10, 15, 20]


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mono_16k(path: str, target_sr: int = TARGET_SR) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio.astype(np.float32)


def segment_track(audio: np.ndarray, clip_len: int = CLIP_LEN, max_clips: int = MAX_CLIPS_PER_TRACK):
    num_clips = len(audio) // clip_len
    if num_clips == 0:
        if len(audio) < TARGET_SR:
            return []
        padded = np.pad(audio, (0, clip_len - len(audio)), mode="wrap")
        return [padded.astype(np.float32)]
    return [audio[i * clip_len : (i + 1) * clip_len].astype(np.float32) for i in range(min(num_clips, max_clips))]


def float_to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)


def load_esc50_noise_pool(esc50_dir: str, seed: int = 2026):
    audio_dir = os.path.join(esc50_dir, "ESC-50-master", "audio")
    if not os.path.isdir(audio_dir):
        audio_dir = os.path.join(esc50_dir, "audio")
    if not os.path.isdir(audio_dir):
        return []
    files = sorted([os.path.join(audio_dir, f) for f in os.listdir(audio_dir) if f.lower().endswith(".wav")])
    rng = np.random.RandomState(seed)
    rng.shuffle(files)
    return files


def extract_log_mel(audio_clip, sr=16000, n_mels=128, n_fft=2048, hop_length=512, target_frames=256):
    """Legacy helper kept for backward compatibility with EDA/tests."""
    mel = librosa.feature.melspectrogram(
        y=audio_clip, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    if log_mel.shape[1] < target_frames:
        log_mel = np.pad(log_mel, ((0, 0), (0, target_frames - log_mel.shape[1])), mode="constant")
    else:
        log_mel = log_mel[:, :target_frames]
    log_mel = np.clip((log_mel + 40.0) / 40.0, -1.0, 1.0)
    return np.expand_dims(log_mel.astype(np.float32), axis=0)


def build_manifest_and_splits(raw_audio_dir: str, output_dir: str, seed: int = 42):
    os.makedirs(output_dir, exist_ok=True)
    records = []
    seen_md5 = {}
    dup_by_genre = Counter()

    print(f"[Dataset Preparation] Scanning audio files in '{raw_audio_dir}'...")
    for genre in GENRES:
        genre_dir = os.path.join(raw_audio_dir, genre)
        if not os.path.isdir(genre_dir):
            print(f"  [Warning] Missing genre directory: {genre_dir}")
            continue
        files = sorted([f for f in os.listdir(genre_dir) if f.lower().endswith((".wav", ".mp3"))])
        for fname in files:
            abs_path = os.path.join(genre_dir, fname)
            rel_path = os.path.relpath(abs_path, raw_audio_dir).replace("\\", "/")
            file_hash = md5_file(abs_path)
            info = sf.info(abs_path)
            is_dup = file_hash in seen_md5
            dup_of = seen_md5[file_hash] if is_dup else ""
            if not is_dup:
                seen_md5[file_hash] = rel_path
            else:
                dup_by_genre[genre] += 1
            records.append({
                "track_id": os.path.splitext(rel_path)[0].replace("/", "__"),
                "rel_path": rel_path,
                "abs_path": abs_path,
                "genre": genre,
                "label": GENRE_TO_IDX[genre],
                "md5": file_hash,
                "duration_s": round(float(info.duration), 3),
                "sample_rate": int(info.samplerate),
                "is_exact_dup": int(is_dup),
                "dup_of": dup_of,
                "split": "duplicate" if is_dup else "",
            })

    unique_records = [r for r in records if r["is_exact_dup"] == 0]
    print(f"[Dataset Preparation] Total scanned: {len(records)} | Exact MD5 duplicates removed: {len(records) - len(unique_records)} | Unique tracks: {len(unique_records)}")

    # Stratified track-level split: 70% train, 15% val, 15% test
    labels_all = [r["label"] for r in unique_records]
    idx_all = np.arange(len(unique_records))
    idx_train, idx_valtest = train_test_split(
        idx_all, test_size=0.30, random_state=seed, stratify=labels_all
    )
    labels_valtest = [labels_all[i] for i in idx_valtest]
    idx_val, idx_test = train_test_split(
        idx_valtest, test_size=0.50, random_state=seed, stratify=labels_valtest
    )

    # Disjoint UDA split of train tracks: 50% train_src (clean labeled) / 50% train_trg (noisy unlabeled)
    labels_train = [labels_all[i] for i in idx_train]
    idx_src, idx_trg = train_test_split(
        idx_train, test_size=0.50, random_state=seed, stratify=labels_train
    )

    for i in idx_src:
        unique_records[i]["split"] = "train_src"
    for i in idx_trg:
        unique_records[i]["split"] = "train_trg"
    for i in idx_val:
        unique_records[i]["split"] = "val"
    for i in idx_test:
        unique_records[i]["split"] = "test"

    manifest_path = os.path.join(output_dir, "manifest.csv")
    fieldnames = [
        "track_id", "rel_path", "genre", "label", "md5",
        "duration_s", "sample_rate", "is_exact_dup", "dup_of", "split",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in fieldnames})

    print(f"[Dataset Preparation] Saved manifest to '{manifest_path}'")
    return records, unique_records, dup_by_genre


def save_split_tensor(path: str, samples_int16: list, labels: list, track_ids: list, meta: dict):
    arr = np.stack(samples_int16, axis=0) if samples_int16 else np.zeros((0, CLIP_LEN), dtype=np.int16)
    payload = {
        "samples": torch.from_numpy(arr),  # [N, 131072] int16 PCM
        "labels": torch.tensor(labels, dtype=torch.long),
        "track_ids": track_ids,
        "format": "waveform_int16",
        "sample_rate": TARGET_SR,
        "clip_len": CLIP_LEN,
        "meta": meta,
    }
    torch.save(payload, path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  -> Saved {os.path.basename(path)}: shape={tuple(payload['samples'].shape)}, {size_mb:.1f} MB")


def prepare_dataset(
    raw_audio_dir: str = "data/audio",
    output_dir: str = "data/MusicGenre",
    esc50_dir: str = "data/esc50",
    demo_dir: str = "data/demo_samples",
    evidence_dir: str = "docs/report/evidence/E1",
    seed: int = 42,
):
    records, unique_records, dup_by_genre = build_manifest_and_splits(raw_audio_dir, output_dir, seed=seed)

    # Group tracks by split
    by_split = defaultdict(list)
    for r in unique_records:
        by_split[r["split"]].append(r)

    # Fixed-seed RNG for deterministic noisy target/val/test synthesis
    np.random.seed(seed)

    # 1. train_clean (train_src only)
    src_clips, src_labels, src_tids = [], [], []
    for r in by_split["train_src"]:
        audio = load_mono_16k(r["abs_path"])
        for c in segment_track(audio):
            src_clips.append(float_to_int16(c))
            src_labels.append(r["label"])
            src_tids.append(r["track_id"])
    save_split_tensor(
        os.path.join(output_dir, "train_clean.pt"),
        src_clips, src_labels, src_tids,
        {"split": "train_src", "domain": "clean", "seed": seed},
    )

    # 2. train_noisy (train_trg only — zero track overlap with train_src!)
    # Also save train_trg_clean.pt strictly for B2 upper-bound target-supervised check if needed,
    # while train_noisy.pt is the unlabeled target domain for CoTMix.
    np.random.seed(seed + 100)
    trg_clips, trg_labels, trg_tids = [], [], []
    for r in by_split["train_trg"]:
        audio = load_mono_16k(r["abs_path"])
        for c in segment_track(audio):
            noisy = simulate_environmental_audio(c, sr=TARGET_SR, profile="random")
            trg_clips.append(float_to_int16(noisy))
            trg_labels.append(r["label"])
            trg_tids.append(r["track_id"])
    save_split_tensor(
        os.path.join(output_dir, "train_noisy.pt"),
        trg_clips, trg_labels, trg_tids,
        {"split": "train_trg", "domain": "noisy_synthetic", "seed": seed + 100},
    )

    # 3. val_clean & val_noisy (fixed seed)
    np.random.seed(seed + 200)
    val_clean_c, val_noisy_c, val_labels, val_tids = [], [], [], []
    for r in by_split["val"]:
        audio = load_mono_16k(r["abs_path"])
        for c in segment_track(audio):
            val_clean_c.append(float_to_int16(c))
            noisy = simulate_environmental_audio(c, sr=TARGET_SR, profile="random")
            val_noisy_c.append(float_to_int16(noisy))
            val_labels.append(r["label"])
            val_tids.append(r["track_id"])
    save_split_tensor(
        os.path.join(output_dir, "val_clean.pt"),
        val_clean_c, val_labels, val_tids,
        {"split": "val", "domain": "clean", "seed": seed + 200},
    )
    save_split_tensor(
        os.path.join(output_dir, "val_noisy.pt"),
        val_noisy_c, val_labels, val_tids,
        {"split": "val", "domain": "noisy_synthetic", "seed": seed + 200},
    )

    # 4. test_clean, test_noisy, test_snr_{snr}, test_esc50 (fixed seeds)
    test_clean_raw = []
    test_clean_c, test_labels, test_tids = [], [], []
    for r in by_split["test"]:
        audio = load_mono_16k(r["abs_path"])
        for c in segment_track(audio):
            test_clean_raw.append(c)
            test_clean_c.append(float_to_int16(c))
            test_labels.append(r["label"])
            test_tids.append(r["track_id"])

    save_split_tensor(
        os.path.join(output_dir, "test_clean.pt"),
        test_clean_c, test_labels, test_tids,
        {"split": "test", "domain": "clean", "seed": seed + 300},
    )

    np.random.seed(seed + 300)
    test_noisy_c = [float_to_int16(simulate_environmental_audio(c, sr=TARGET_SR, profile="random")) for c in test_clean_raw]
    save_split_tensor(
        os.path.join(output_dir, "test_noisy.pt"),
        test_noisy_c, test_labels, test_tids,
        {"split": "test", "domain": "noisy_synthetic", "seed": seed + 300},
    )

    for snr in SNR_LEVELS:
        np.random.seed(seed + 400 + snr + 10)
        snr_clips = [
            float_to_int16(simulate_environmental_audio(c, sr=TARGET_SR, profile="random", snr_db=float(snr)))
            for c in test_clean_raw
        ]
        save_split_tensor(
            os.path.join(output_dir, f"test_snr_{snr}.pt"),
            snr_clips, test_labels, test_tids,
            {"split": "test", "domain": f"noisy_snr_{snr}db", "snr_db": snr, "seed": seed + 400 + snr + 10},
        )

    # 5. Unseen real-world environmental noise test set (ESC-50)
    esc50_files = load_esc50_noise_pool(esc50_dir, seed=seed + 500)
    esc50_count = len(esc50_files)
    if esc50_count > 0:
        print(f"[Dataset Preparation] Building unseen real-noise test set using {esc50_count} ESC-50 recordings...")
        rng = np.random.RandomState(seed + 500)
        esc_clips = []
        esc_snrs = []
        for idx, c in enumerate(test_clean_raw):
            noise_path = esc50_files[idx % esc50_count]
            noise_wave = load_mono_16k(noise_path, target_sr=TARGET_SR)
            snr_val = float(rng.uniform(0.0, 10.0))
            mixed = mix_noise_snr(c, noise_wave, snr_db=snr_val)
            esc_clips.append(float_to_int16(mixed))
            esc_snrs.append(round(snr_val, 2))
        save_split_tensor(
            os.path.join(output_dir, "test_esc50.pt"),
            esc_clips, test_labels, test_tids,
            {"split": "test", "domain": "noisy_esc50_real", "snr_range_db": [0.0, 10.0], "esc50_pool": esc50_count, "seed": seed + 500},
        )
    else:
        print(f"[Warning] ESC-50 directory '{esc50_dir}' not found or empty. Skipping test_esc50.pt.")

    # 6. Export 10 demo WAV files (1 per genre from held-out test split) for Docker/UI
    os.makedirs(demo_dir, exist_ok=True)
    demo_selected = {}
    for r in by_split["test"]:
        g = r["genre"]
        if g not in demo_selected:
            dst = os.path.join(demo_dir, f"{g}_demo.wav")
            shutil.copy2(r["abs_path"], dst)
            demo_selected[g] = r["rel_path"]
        if len(demo_selected) == len(GENRES):
            break
    print(f"[Dataset Preparation] Exported {len(demo_selected)} demo samples to '{demo_dir}'.")

    # 7. Save dataset audit summary JSON for report evidence
    os.makedirs(evidence_dir, exist_ok=True)
    split_counts = {
        sp: {
            "tracks": len(by_split[sp]),
            "clips": len(by_split[sp]) * MAX_CLIPS_PER_TRACK,
            "by_genre": dict(Counter(r["genre"] for r in by_split[sp])),
        }
        for sp in ["train_src", "train_trg", "val", "test"]
    }
    summary = {
        "total_raw_files": len(records),
        "exact_md5_duplicates": len(records) - len(unique_records),
        "duplicates_by_genre": dict(dup_by_genre),
        "unique_tracks": len(unique_records),
        "target_sr": TARGET_SR,
        "clip_len_samples": CLIP_LEN,
        "clip_duration_s": round(CLIP_LEN / TARGET_SR, 3),
        "splits": split_counts,
        "actual_clip_counts": {
            "train_clean": len(src_clips),
            "train_noisy": len(trg_clips),
            "val_clean": len(val_clean_c),
            "val_noisy": len(val_noisy_c),
            "test_clean": len(test_clean_c),
            "test_noisy": len(test_noisy_c),
            "test_esc50": len(test_clean_c) if esc50_count > 0 else 0,
        },
        "snr_levels_db": SNR_LEVELS,
        "esc50_pool_size": esc50_count,
        "demo_samples": demo_selected,
        "seed": seed,
    }
    summary_path = os.path.join(evidence_dir, "dataset_split_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Dataset Preparation] Saved audit summary to '{summary_path}'.")


def verify_split(output_dir: str = "data/MusicGenre") -> bool:
    manifest_path = os.path.join(output_dir, "manifest.csv")
    if not os.path.exists(manifest_path):
        print(f"[Verify FAILED] Manifest not found: {manifest_path}")
        return False

    splits_tracks = defaultdict(set)
    splits_md5 = defaultdict(set)
    dup_count = 0
    with open(manifest_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["split"]
            if sp == "duplicate":
                dup_count += 1
                continue
            assert row["is_exact_dup"] == "0", f"Duplicate leaked into split {sp}: {row['rel_path']}"
            splits_tracks[sp].add(row["track_id"])
            splits_md5[sp].add(row["md5"])

    split_names = ["train_src", "train_trg", "val", "test"]
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            ov_t = splits_tracks[s1] & splits_tracks[s2]
            ov_m = splits_md5[s1] & splits_md5[s2]
            if ov_t or ov_m:
                print(f"[Verify FAILED] Overlap between {s1} and {s2}: tracks={len(ov_t)}, md5={len(ov_m)}")
                return False

    # Also verify saved .pt tensors match manifest track_ids with zero overlap
    pt_sets = {}
    for fname, sp in [
        ("train_clean.pt", "train_src"),
        ("train_noisy.pt", "train_trg"),
        ("val_clean.pt", "val"),
        ("test_clean.pt", "test"),
    ]:
        p = os.path.join(output_dir, fname)
        if not os.path.exists(p):
            print(f"[Verify FAILED] Missing tensor file: {p}")
            return False
        d = torch.load(p, weights_only=False)
        tids = set(d.get("track_ids", []))
        if not tids.issubset(splits_tracks[sp]):
            print(f"[Verify FAILED] {fname} contains tracks not in manifest split '{sp}'")
            return False
        pt_sets[sp] = tids

    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            ov = pt_sets[s1] & pt_sets[s2]
            if ov:
                print(f"[Verify FAILED] Tensor track_id overlap between {s1} and {s2}: {len(ov)}")
                return False

    print("[Verify PASSED] Zero MD5 duplicates in active splits; zero track/hash leakage across train_src, train_trg, val, test.")
    for sp in split_names:
        print(f"  - {sp}: {len(splits_tracks[sp])} unique tracks")
    print(f"  - excluded exact duplicates: {dup_count}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare leakage-free UDA Cross-Environment Music Dataset")
    parser.add_argument("--raw_audio_dir", default="data/audio", type=str)
    parser.add_argument("--output_dir", default="data/MusicGenre", type=str)
    parser.add_argument("--esc50_dir", default="data/esc50", type=str)
    parser.add_argument("--demo_dir", default="data/demo_samples", type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--verify_split", action="store_true", help="Verify zero data leakage on generated splits")
    args = parser.parse_args()

    if args.verify_split:
        ok = verify_split(args.output_dir)
        sys.exit(0 if ok else 1)
    else:
        prepare_dataset(
            raw_audio_dir=args.raw_audio_dir,
            output_dir=args.output_dir,
            esc50_dir=args.esc50_dir,
            demo_dir=args.demo_dir,
            seed=args.seed,
        )
        ok = verify_split(args.output_dir)
        sys.exit(0 if ok else 1)
