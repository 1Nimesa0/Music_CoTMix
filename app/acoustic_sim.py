"""
Self-Contained Acoustic Domain-Shift Simulator for Cross-Environment Demo.

Lives inside `app/` so Docker (`COPY app/ ./app/`) and Render Free deployments
automatically bundle it with zero extra dependencies (NumPy + SciPy + SoundFile only).

Supports realistic real-world acoustic perturbations matching `data/augment_environment.py`:
  - `clean`:  Studio reference (no perturbation)
  - `phone`:  Smartphone/edge microphone narrowband filter (300 Hz - 3.5 kHz) + light noise
  - `cafe`:   Pink noise chatter (1/f) + short room reverb (RT60 = 0.35s) + phone mic filter
  - `street`: Brown traffic rumble (1/f^2) + open-air reflection (RT60 = 0.18s) + phone mic filter
  - `reverb`: Large hall Schroeder reverberation (RT60 = 0.70s) + ambient pink noise
"""

import io
import numpy as np
import scipy.signal
import soundfile as sf

SUPPORTED_PROFILES = ("clean", "phone", "cafe", "street", "reverb")

PROFILE_SPECS = {
    "clean": {
        "noise_type": None,
        "rt60": 0.0,
        "mic_filter": False,
        "low_cut": 0.0,
        "high_cut": 8000.0,
        "default_snr_db": 30.0,
    },
    "phone": {
        "noise_type": "pink",
        "rt60": 0.08,
        "mic_filter": True,
        "low_cut": 300.0,
        "high_cut": 3500.0,
        "default_snr_db": 14.0,
    },
    "cafe": {
        "noise_type": "pink",
        "rt60": 0.35,
        "mic_filter": True,
        "low_cut": 120.0,
        "high_cut": 5200.0,
        "default_snr_db": 8.0,
    },
    "street": {
        "noise_type": "brown",
        "rt60": 0.18,
        "mic_filter": True,
        "low_cut": 100.0,
        "high_cut": 5000.0,
        "default_snr_db": 6.0,
    },
    "reverb": {
        "noise_type": "pink",
        "rt60": 0.70,
        "mic_filter": False,
        "low_cut": 80.0,
        "high_cut": 7000.0,
        "default_snr_db": 12.0,
    },
}


def generate_colored_noise(num_samples: int, noise_type: str, rng: np.random.Generator) -> np.ndarray:
    """Generates 1/f^alpha colored noise normalized to zero mean, unit variance."""
    white = rng.standard_normal(num_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(num_samples)
    freqs[0] = 1e-6

    if noise_type == "pink":
        scale = 1.0 / np.sqrt(freqs)
    elif noise_type == "brown":
        scale = 1.0 / freqs
    else:
        scale = np.ones_like(freqs)

    noise = np.fft.irfft(spectrum * scale, n=num_samples)
    noise = (noise - np.mean(noise)) / (np.std(noise) + 1e-8)
    return noise.astype(np.float32)


def apply_schroeder_reverb(audio: np.ndarray, sr: int, rt60: float, rng: np.random.Generator) -> np.ndarray:
    """Convolves audio with a synthetic exponentially decaying Room Impulse Response (RIR)."""
    if rt60 <= 0.01:
        return audio.astype(np.float32)
    rir_len = max(int(rt60 * sr), 1)
    t = np.arange(rir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.91 * t / max(rt60, 0.05))
    rir = rng.standard_normal(rir_len).astype(np.float32) * decay
    rir[0] = 1.0
    rir = rir / (float(np.max(np.abs(rir))) + 1e-8)
    reverbed = scipy.signal.fftconvolve(audio, rir, mode="full")[: len(audio)]
    return reverbed.astype(np.float32)


def apply_bandpass_mic(audio: np.ndarray, sr: int, low_cut: float, high_cut: float) -> np.ndarray:
    """Applies a 4th-order Butterworth bandpass filter simulating consumer microphones."""
    nyquist = 0.5 * sr
    low = max(low_cut / nyquist, 0.01)
    high = min(high_cut / nyquist, 0.98)
    if low >= high:
        return audio.astype(np.float32)
    b, a = scipy.signal.butter(4, [low, high], btype="band")
    return scipy.signal.filtfilt(b, a, audio).astype(np.float32)


def mix_at_snr(clean_audio: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mixes clean signal and noise at exact target SNR (dB) with peak protection."""
    clean = clean_audio.astype(np.float32)
    n = noise[: len(clean)].astype(np.float32)
    p_clean = float(np.mean(clean ** 2))
    p_noise = float(np.mean(n ** 2))
    if p_clean < 1e-10:
        return clean
    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    alpha = np.sqrt(p_clean / (p_noise * snr_linear + 1e-10))
    mixed = clean + alpha * n
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.95:
        mixed = (mixed / peak) * 0.95
    return mixed.astype(np.float32)


def simulate_domain_shift(
    clean_audio: np.ndarray,
    sr: int = 16000,
    profile: str = "cafe",
    snr_db: float = None,
    seed: int = 42,
) -> tuple:
    """
    Applies a deterministic acoustic domain shift to a mono 16kHz audio array.

    Returns:
        (noisy_audio: np.ndarray float32, metadata: dict)
    """
    key = (profile or "clean").lower().strip()
    if key not in PROFILE_SPECS:
        raise ValueError(f"Unsupported profile '{profile}'. Expected one of {SUPPORTED_PROFILES}.")

    spec = PROFILE_SPECS[key]
    target_snr = float(spec["default_snr_db"] if snr_db is None else snr_db)
    target_snr = float(np.clip(target_snr, -5.0, 30.0))

    meta = {
        "profile": key,
        "snr_db": round(target_snr, 1),
        "rt60_s": spec["rt60"],
        "mic_filter": spec["mic_filter"],
        "bandpass_hz": [spec["low_cut"], spec["high_cut"]] if spec["mic_filter"] else None,
        "noise_type": spec["noise_type"] or "none",
        "seed": int(seed),
    }

    if key == "clean":
        out = clean_audio.astype(np.float32).copy()
        peak = float(np.max(np.abs(out))) if len(out) else 0.0
        if peak > 0.0:
            out = (out / peak) * 0.92
        return out, meta

    rng = np.random.default_rng(int(seed))
    y = apply_schroeder_reverb(clean_audio, sr=sr, rt60=spec["rt60"], rng=rng)
    if spec["noise_type"]:
        noise = generate_colored_noise(len(y), noise_type=spec["noise_type"], rng=rng)
        y = mix_at_snr(y, noise, snr_db=target_snr)
    if spec["mic_filter"]:
        y = apply_bandpass_mic(y, sr=sr, low_cut=spec["low_cut"], high_cut=spec["high_cut"])

    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.0:
        y = (y / peak) * 0.92
    return y.astype(np.float32), meta


def encode_wav_pcm16(audio: np.ndarray, sr: int = 16000) -> bytes:
    """Encodes a mono float32 array into compact 16-bit PCM WAV bytes."""
    clipped = np.clip(audio.astype(np.float32), -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, clipped, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
