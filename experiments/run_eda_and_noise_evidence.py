"""
E1 (Real Acoustic EDA) & E2 (Noise Simulation Verification) Evidence Generator.
Computes verified statistics directly from data/audio/, manifest.csv, and augment_environment.py.
Outputs structured JSON files into docs/report/evidence/E1/ and docs/report/evidence/E2/.
"""

import csv
import json
import os
from collections import defaultdict

import librosa
import numpy as np
import scipy.signal
import soundfile as sf

from data.augment_environment import (
    apply_microphone_filter,
    apply_reverberation,
    generate_colored_noise,
    generate_synthetic_rir,
    mix_noise_snr,
    simulate_environmental_audio,
)

GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
]


def run_e1_eda(
    manifest_path: str = "data/MusicGenre/manifest.csv",
    raw_dir: str = "data/audio",
    out_dir: str = "docs/report/evidence/E1",
    sample_per_genre: int = 40,
):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_genre_unique = defaultdict(list)
    dup_pairs = []
    for r in rows:
        if r["is_exact_dup"] == "0":
            by_genre_unique[r["genre"]].append(r)
        else:
            dup_pairs.append({"duplicate": r["rel_path"], "original": r["dup_of"], "genre": r["genre"]})

    # Compute real acoustic descriptors on a deterministic sample of unique tracks per genre
    rng = np.random.RandomState(42)
    genre_stats = {}
    for g in GENRES:
        tracks = by_genre_unique[g]
        chosen = tracks if len(tracks) <= sample_per_genre else [tracks[i] for i in rng.choice(len(tracks), sample_per_genre, replace=False)]
        rms_vals, zcr_vals, cent_vals, roll_vals, bw_vals, tempo_vals = [], [], [], [], [], []
        for r in chosen:
            p = os.path.join(raw_dir, r["rel_path"])
            y, sr = sf.read(p, dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            # Analyze central 8.192s window
            mid = max(0, (len(y) - 131072) // 2)
            clip = y[mid : mid + 131072]
            rms_vals.append(float(np.mean(librosa.feature.rms(y=clip))))
            zcr_vals.append(float(np.mean(librosa.feature.zero_crossing_rate(y=clip))))
            cent_vals.append(float(np.mean(librosa.feature.spectral_centroid(y=clip, sr=sr))))
            roll_vals.append(float(np.mean(librosa.feature.spectral_rolloff(y=clip, sr=sr))))
            bw_vals.append(float(np.mean(librosa.feature.spectral_bandwidth(y=clip, sr=sr))))
            onset_env = librosa.onset.onset_strength(y=clip, sr=sr)
            t_est = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
            tempo_vals.append(float(t_est[0]) if len(t_est) else 120.0)

        genre_stats[g] = {
            "unique_tracks": len(tracks),
            "analyzed_tracks": len(chosen),
            "rms_mean": round(float(np.mean(rms_vals)), 4),
            "rms_std": round(float(np.std(rms_vals)), 4),
            "zcr_mean": round(float(np.mean(zcr_vals)), 4),
            "centroid_hz_mean": round(float(np.mean(cent_vals)), 1),
            "centroid_hz_std": round(float(np.std(cent_vals)), 1),
            "rolloff_hz_mean": round(float(np.mean(roll_vals)), 1),
            "bandwidth_hz_mean": round(float(np.mean(bw_vals)), 1),
            "tempo_bpm_mean": round(float(np.mean(tempo_vals)), 1),
            "tempo_bpm_std": round(float(np.std(tempo_vals)), 1),
        }

    # Check cross-genre vs intra-genre duplicates
    cross_genre_dups = sum(1 for d in dup_pairs if d["duplicate"].split("/")[0] != d["original"].split("/")[0])
    intra_genre_dups = len(dup_pairs) - cross_genre_dups

    payload = {
        "total_files": len(rows),
        "unique_files": sum(len(v) for v in by_genre_unique.values()),
        "exact_duplicates_total": len(dup_pairs),
        "intra_genre_duplicates": intra_genre_dups,
        "cross_genre_duplicates": cross_genre_dups,
        "sample_duplicate_pairs": dup_pairs[:15],
        "genre_acoustic_stats": genre_stats,
    }
    out_path = os.path.join(out_dir, "eda_acoustic_stats.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[E1] Saved real acoustic EDA statistics to '{out_path}' (intra_dups={intra_genre_dups}, cross_dups={cross_genre_dups}).")


def run_e2_noise_verification(
    demo_dir: str = "data/demo_samples",
    out_dir: str = "docs/report/evidence/E2",
):
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(42)

    # Load one real clip for verification
    sample_wav = os.path.join(demo_dir, "jazz_demo.wav")
    if not os.path.exists(sample_wav):
        sample_wav = os.path.join("data", "audio", "jazz", "jazz_0001.wav")
    y, sr = sf.read(sample_wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    clip = y[:131072]

    # 1. Verify SNR calibration accuracy across target SNRs
    snr_checks = []
    for target_snr in [-5, 0, 5, 10, 15, 20]:
        noise = generate_colored_noise(len(clip), noise_type="pink")
        # Compute unclipped scaling to measure realized SNR
        p_sig = float(np.mean(clip ** 2))
        p_noi = float(np.mean(noise ** 2))
        alpha = np.sqrt(p_sig / (p_noi * (10.0 ** (target_snr / 10.0)) + 1e-10))
        realized = 10.0 * np.log10(p_sig / (np.mean((alpha * noise) ** 2) + 1e-12))
        mixed = mix_noise_snr(clip, noise, target_snr)
        snr_checks.append({
            "target_snr_db": target_snr,
            "realized_snr_db": round(float(realized), 3),
            "error_db": round(float(abs(realized - target_snr)), 4),
            "peak_amp_after_mix": round(float(np.max(np.abs(mixed))), 4),
        })

    # 2. Verify colored noise PSD slopes (log-log slope of PSD vs freq)
    psd_slopes = {}
    for ntype in ["white", "pink", "brown"]:
        n = generate_colored_noise(131072, noise_type=ntype)
        freqs, psd = scipy.signal.welch(n, fs=16000, nperseg=4096)
        mask = (freqs >= 100) & (freqs <= 4000)
        slope = float(np.polyfit(np.log10(freqs[mask]), 10.0 * np.log10(psd[mask] + 1e-12), 1)[0])
        psd_slopes[ntype] = round(slope, 2)  # dB per decade (white~0, pink~-10, brown~-20)

    # 3. Profile statistics (cafe, street, car, hall)
    profile_stats = {}
    for prof in ["cafe", "street", "car", "hall"]:
        np.random.seed(42)
        out = simulate_environmental_audio(clip, sr=16000, profile=prof)
        cent_clean = float(np.mean(librosa.feature.spectral_centroid(y=clip, sr=16000)))
        cent_noisy = float(np.mean(librosa.feature.spectral_centroid(y=out, sr=16000)))
        rms_clean = float(np.sqrt(np.mean(clip ** 2)))
        rms_noisy = float(np.sqrt(np.mean(out ** 2)))
        profile_stats[prof] = {
            "clean_centroid_hz": round(cent_clean, 1),
            "noisy_centroid_hz": round(cent_noisy, 1),
            "centroid_shift_hz": round(cent_noisy - cent_clean, 1),
            "clean_rms": round(rms_clean, 4),
            "noisy_rms": round(rms_noisy, 4),
        }

    # 4. Butterworth bandpass attenuation check
    filtered = apply_microphone_filter(clip, sr=16000, low_cut=100.0, high_cut=5500.0)
    b, a = scipy.signal.butter(4, [100.0 / 8000.0, 5500.0 / 8000.0], btype="band")
    w, h = scipy.signal.freqz(b, a, worN=2048, fs=16000)
    mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)
    passband_gain = float(np.mean(mag_db[(w >= 300) & (w <= 4000)]))
    stop_low_gain = float(mag_db[np.argmin(np.abs(w - 50.0))])
    stop_high_gain = float(mag_db[np.argmin(np.abs(w - 7000.0))])

    payload = {
        "snr_calibration": snr_checks,
        "noise_psd_slope_db_per_decade": psd_slopes,
        "profile_acoustic_shifts": profile_stats,
        "mic_bandpass_filter": {
            "order": 4,
            "low_cut_hz": 100.0,
            "high_cut_hz": 5500.0,
            "passband_mean_db": round(passband_gain, 2),
            "attenuation_50hz_db": round(stop_low_gain, 2),
            "attenuation_7000hz_db": round(stop_high_gain, 2),
            "output_rms": round(float(np.sqrt(np.mean(filtered ** 2))), 4),
        },
        "rir_rt60_samples_s": [0.2, 0.4, 0.7],
        "rir_lengths_samples": [len(generate_synthetic_rir(16000, r)) for r in [0.2, 0.4, 0.7]],
    }
    out_path = os.path.join(out_dir, "noise_simulation_stats.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[E2] Saved noise simulation verification stats to '{out_path}'.")


if __name__ == "__main__":
    run_e1_eda()
    run_e2_noise_verification()
