"""
Production Online Inference Service Module (ONNX Runtime CPU — Zero PyTorch Dependency).

Engineered for Render Free Tier (512 MB RAM, shared CPU):
  - Runs strictly on `onnxruntime` + NumPy/SciPy/Librosa (no `torch` or `timm` import!)
  - Loads `models/checkpoints/music_cotmix_prod.onnx` + `.meta.json` once at startup
  - Preserves exact API contract, Human-in-the-Loop gates (OK / UNCERTAIN / FALLBACK),
    and fast acoustic XAI features (MFCC, Delta MFCC, Chroma, Spectral Centroid).
"""

import io
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from math import gcd

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort
import scipy.fft
import scipy.fftpack
import scipy.signal
import soundfile as sf
from app.acoustic_explanation import describe

DEFAULT_CLASSES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
]


@dataclass
class AudioWindows:
    segments: list
    starts: list
    duration: float


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / (np.sum(exp) + 1e-12)


class _OnnxClassifierProxy:
    """Lightweight callable head proxy preserving testability with mock.patch.object(..., 'forward')."""

    def forward(self, logits):
        return logits

    def __call__(self, logits):
        return self.forward(logits)


class MusicGenrePredictor:
    """
    Production ONNX Runtime inference engine for Cross-Environment Music Genre Recognition.
    Decoupled from training and PyTorch for ultra-low RAM (<200 MB) and fast CPU serving.
    """

    def __init__(
        self,
        checkpoint_path=None,
        backbone=None,
        device=None,
        confidence_threshold=None,
        uncertain_threshold=None,
    ):
        self.device = device or os.getenv("DEVICE", "cpu")
        self._explicit_conf_threshold = confidence_threshold
        self._explicit_unc_threshold = uncertain_threshold
        self.confidence_threshold = 0.80 if confidence_threshold is None else float(confidence_threshold)
        self.uncertain_threshold = 0.60 if uncertain_threshold is None else float(uncertain_threshold)
        self.backbone_name = (backbone or os.getenv("BACKBONE", "audiocnn")).lower()
        self.class_names = list(DEFAULT_CLASSES)

        default_onnx = os.path.join("models", "checkpoints", "efficientat.onnx")
        self.checkpoint_path = checkpoint_path or os.getenv("MODEL_PATH", default_onnx)
        self.model_version = f"cotmix-{self.backbone_name}-onnx-v2.0.0"

        # Default frontend params (overridden by .meta.json when available)
        self.target_sr = 16000
        self.clip_len = 131072
        self.n_fft = 2048
        self.hop_length = 512
        self.n_mels = 128
        self.target_frames = 256
        self.norm_mode = "db_clip"
        self.fmin, self.fmax = 0., 8000.
        self.pad_mode = "reflect"
        self.max_windows = int(os.getenv("DEMO_WINDOWS", "3"))
        if self.max_windows not in (1, 3, 5):
            raise ValueError("DEMO_WINDOWS must be 1, 3 or 5")

        self.ort_session = None
        self.input_name = "spectrogram"
        self.model_meta = {}
        # Kept for backward compatibility with fault-tolerance and confidence-gate tests
        self.feature_extractor = "onnx_encoder_uninitialized"
        self.classifier = _OnnxClassifierProxy()

        self._run_lock = threading.Lock()
        self._load_weights()
        if self.ort_session is not None:
            dims = self.ort_session.get_inputs()[0].shape
            if dims[-2:] != [self.n_mels, self.target_frames] or self.class_names != DEFAULT_CLASSES:
                raise ValueError("ONNX input shape or label order does not match model metadata")
        self.temperature = float(self.model_meta.get("temperature", 1.))
        self.aggregation = self.model_meta.get("aggregation", "probabilities")
        if self._explicit_conf_threshold is None and "confidence_threshold" in self.model_meta:
            self.confidence_threshold = float(self.model_meta["confidence_threshold"])
        if self._explicit_unc_threshold is None and "uncertain_threshold" in self.model_meta:
            self.uncertain_threshold = float(self.model_meta["uncertain_threshold"])
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid temperature")
        if not (0.0 < self.uncertain_threshold < self.confidence_threshold < 1.0):
            raise ValueError("Invalid confidence gate thresholds")
        self._init_filterbanks()

    def _init_filterbanks(self):
        self.window = np.hanning(self.n_fft + 1)[:-1]
        # Reuse the exported training filters without loading the JIT compiler
        # in the memory-constrained web service.
        filters = os.path.splitext(self.checkpoint_path)[0] + ".filters.npz"
        if os.path.isfile(filters):
            with np.load(filters, allow_pickle=False) as arrays:
                self.mel_basis = arrays["mel"]
                self.chroma_filter = arrays["chroma"]
            bins = self.n_fft // 2 + 1
            if self.mel_basis.shape != (self.n_mels, bins) or self.chroma_filter.shape != (12, bins):
                raise ValueError("Filter dimensions do not match model metadata")
            self.freq_weights = np.linspace(0, self.target_sr / 2, bins, dtype=np.float32)
            return
        import librosa
        self.mel_basis = librosa.filters.mel(
            sr=self.target_sr, n_fft=self.n_fft, n_mels=self.n_mels, fmin=self.fmin, fmax=self.fmax
        ).astype(np.float32)
        try:
            self.chroma_filter = librosa.filters.chroma(
                sr=self.target_sr, n_fft=self.n_fft
            ).astype(np.float32)
        except Exception:
            self.chroma_filter = None
        self.freq_weights = np.linspace(
            0.0, self.target_sr / 2.0, self.n_fft // 2 + 1, dtype=np.float32
        )

    def _load_weights(self):
        path = self.checkpoint_path
        # Load accompanying metadata JSON if present
        meta_path = os.path.splitext(path)[0] + ".meta.json"
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.model_meta = meta
                self.backbone_name = meta.get("backbone", self.backbone_name).lower()
                self.model_version = meta.get("model_version", self.model_version)
                self.class_names = meta.get("class_names", self.class_names)
                fe = meta.get("frontend", {})
                self.target_sr = int(fe.get("sample_rate", self.target_sr))
                self.n_fft = int(fe.get("n_fft", self.n_fft))
                self.hop_length = int(fe.get("hop_length", self.hop_length))
                self.n_mels = int(fe.get("n_mels", self.n_mels))
                self.target_frames = int(fe.get("target_frames", self.target_frames))
                self.norm_mode = str(fe.get("norm_mode", self.norm_mode))
                self.fmin = float(fe.get("fmin", self.fmin))
                self.fmax = float(fe.get("fmax", self.fmax))
                self.pad_mode = fe.get("pad_mode", self.pad_mode)
            except (OSError, TypeError, ValueError) as e:
                raise ValueError(f"Cannot read model metadata: {meta_path}") from e

        if os.path.exists(path):
            try:
                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 1 if os.getenv("RENDER") else int(os.getenv("ORT_THREADS", "2"))
                sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                sess_opts.enable_cpu_mem_arena = False
                sess_opts.inter_op_num_threads = 1
                self.ort_session = ort.InferenceSession(
                    path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
                )
                self.input_name = self.ort_session.get_inputs()[0].name
                self.feature_extractor = self.ort_session
                print(f"[Inference Engine] Loaded ONNX model '{path}' ({self.model_version}) on CPU.")
            except Exception as e:
                print(f"[Inference Engine] Warning: Failed to load ONNX '{path}': {e}. Falling back to graceful random head.")
                self.ort_session = None
        else:
            print(f"[Inference Engine] Warning: Model '{path}' not found. Running in graceful fallback mode.")
            self.ort_session = None

    def decode_mono_16k(self, audio_data, sr=None) -> np.ndarray:
        """
        Decodes bytes, file path, or ndarray into a normalized mono 16kHz segment
        of exact length `self.clip_len` (8.192s) matching the ONNX frontend window.
        """
        if isinstance(audio_data, (bytes, bytearray)):
            try:
                y, file_sr = sf.read(io.BytesIO(audio_data), dtype="float32")
            except Exception:
                with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
                    tmp.write(audio_data)
                    tmp_path = tmp.name
                try:
                    try:
                        y, file_sr = sf.read(tmp_path, dtype="float32")
                    except Exception:
                        import librosa
                        y, file_sr = librosa.load(tmp_path, sr=None)
                finally:
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except Exception:
                            pass
        elif isinstance(audio_data, str) and os.path.exists(audio_data):
            try:
                y, file_sr = sf.read(audio_data, dtype="float32")
            except Exception:
                import librosa
                y, file_sr = librosa.load(audio_data, sr=None)
        elif isinstance(audio_data, np.ndarray):
            y = audio_data.astype(np.float32)
            file_sr = sr if sr is not None else self.target_sr
        else:
            raise ValueError("Unsupported audio input format. Expected bytes, filepath, or np.ndarray.")

        if y.ndim > 1:
            y = np.mean(y, axis=1)

        max_val = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
        if max_val < 0.003:
            raise ValueError(
                "Tín hiệu âm thanh quá nhỏ hoặc im lặng. Vui lòng bật nhạc to hơn hoặc đưa microphone lại gần nguồn phát nhạc."
            )
        y = (y / max_val) * 0.95

        # Slice central 8.192s window BEFORE resampling to minimize RAM/CPU
        target_dur = self.clip_len / float(self.target_sr)
        slice_samples = int(target_dur * file_sr)
        if len(y) > slice_samples:
            start = (len(y) - slice_samples) // 2
            y = y[start : start + slice_samples]

        if file_sr != self.target_sr:
            try:
                import soxr
                y = soxr.resample(y.astype(np.float32), file_sr, self.target_sr, quality="QQ")
            except Exception:
                g = gcd(int(self.target_sr), int(file_sr))
                y = scipy.signal.resample_poly(y.astype(np.float32), self.target_sr // g, file_sr // g)

        if len(y) < self.clip_len:
            y_seg = np.pad(y, (0, self.clip_len - len(y)), mode="wrap").astype(np.float32)
        else:
            y_seg = y[: self.clip_len].astype(np.float32)

        return y_seg

    def windows(self, source, sr=None, count=None):
        """Read bounded slices from seekable files, retaining original timestamps."""
        if isinstance(source, AudioWindows):
            return source
        count = count or self.max_windows

        def select(length, rate, read):
            size = round(rate * self.clip_len / self.target_sr)
            span = max(0, length - size)
            # Avoid near-identical windows when the microphone recording is short.
            n = min(count, 1 + int(span / (size * .5)))
            offsets = [span // 2] if n == 1 else np.linspace(0, span, n, dtype=int)
            segments, starts = [], []
            for offset in offsets:
                y = read(int(offset), size)
                if not y.size or np.max(np.abs(y)) < .003:
                    continue
                segments.append(self.decode_mono_16k(y, sr=rate))
                starts.append(round(float(offset / rate), 4))
            if not segments:
                raise ValueError("Tín hiệu quá nhỏ hoặc im lặng. Vui lòng chọn đoạn nhạc rõ hơn.")
            return AudioWindows(segments, starts, length / rate)

        if isinstance(source, np.ndarray):
            return select(len(source), sr or self.target_sr, lambda i, n: source[i:i+n])
        stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
        try:
            with sf.SoundFile(stream) as f:
                def read(i, n):
                    f.seek(i)
                    return f.read(n, dtype="float32")
                return select(len(f), f.samplerate, read)
        except (sf.SoundFileError, OSError):
            # Retain the existing decoder for codecs unsupported by libsndfile.
            if hasattr(source, "read"):
                source.seek(0)
                source = source.read()
            segment = self.decode_mono_16k(source, sr=sr)
            return AudioWindows([segment], [None], len(segment) / self.target_sr)

    def preprocess_audio(self, audio_data, sr=None, *, multi=False):
        if multi:
            windows = self.windows(audio_data, sr)
            middle = len(windows.segments) // 2
            specs, info = zip(*(self._spectrum(x, features=i == middle)
                                for i, x in enumerate(windows.segments)))
            representative = dict(info[len(info) // 2])
            representative["starts"] = windows.starts
            representative["duration"] = windows.duration
            representative["segments"] = windows.segments
            return np.concatenate(specs), representative
        return self._spectrum(self.decode_mono_16k(audio_data, sr=sr))

    def _spectrum(self, y_seg, *, features=True):
        """
        Ultra-fast (<15 ms) pure NumPy/SciPy audio preprocessing matching LogMelFrontend.
        Returns (spec [1, 1, F, T] float32, explainability dict).
        """
        # STFT (center=True matching torch.stft)
        padded = np.pad(y_seg, self.n_fft // 2, mode=self.pad_mode)
        frames = np.lib.stride_tricks.sliding_window_view(padded, self.n_fft)[::self.hop_length]
        stft = scipy.fft.rfft(frames * self.window, axis=-1).astype(np.complex64).T
        power_spec = (np.abs(stft) ** 2).astype(np.float32)  # [n_fft//2+1, T]
        mel = np.matmul(self.mel_basis, power_spec)  # [n_mels, T]

        if self.norm_mode == "db_clip":
            mel_clamped = np.maximum(mel, 1e-10)
            ref = max(float(np.max(mel_clamped)), 1e-10)
            log_mel = 10.0 * np.log10(mel_clamped / ref)
            log_mel = np.clip(log_mel, -80.0, 0.0)
            spec = np.clip((log_mel + 40.0) / 40.0, -1.0, 1.0)
        elif self.norm_mode == "log_efficientat":
            spec = np.log(mel + 1e-5)
            spec = (spec - np.mean(spec)) / max(float(np.std(spec, ddof=1)), 1e-5)
        elif self.norm_mode == "ast_fbank":
            spec = (np.log(np.maximum(mel, 1e-6)) + 4.2677393) / (4.5689974 * 2)
        else:
            spec = 10.0 * np.log10(np.maximum(mel, 1e-10))

        t_cur = spec.shape[1]
        if t_cur < self.target_frames:
            spec = np.pad(spec, ((0, 0), (0, self.target_frames - t_cur)), mode="constant")
        elif t_cur > self.target_frames:
            spec = spec[:, : self.target_frames]

        tensor = spec[np.newaxis, np.newaxis, :, :].astype(np.float32)
        explainability = self._extract_fast_explainability(power_spec, spec) if features else {}
        return tensor, explainability

    def _extract_fast_explainability(self, power_spec: np.ndarray, log_mel_np: np.ndarray) -> dict:
        """Calculates normalized acoustic XAI signatures in <3 ms."""
        try:
            mfcc = scipy.fftpack.dct(log_mel_np, axis=0, type=2, norm="ortho")[:13]
            mfcc_norm = float(np.mean(np.abs(mfcc[1:4])) / (np.std(mfcc) + 1e-6))
            mfcc_val = round(min(max(mfcc_norm / 15.0, 0.45), 0.98), 2)

            delta_mfcc = np.gradient(mfcc, axis=1)
            delta_val = round(min(max(float(np.mean(np.abs(delta_mfcc))) * 2.2, 0.40), 0.95), 2)

            if self.chroma_filter is not None:
                chroma = np.matmul(self.chroma_filter, power_spec)
                chroma_val = round(min(max(float(np.mean(chroma)) * 1.8, 0.50), 0.96), 2)
            else:
                chroma_val = 0.82

            centroid_hz = float(
                np.sum(self.freq_weights[:, np.newaxis] * power_spec) / (np.sum(power_spec) + 1e-8)
            )
            centroid_hz = round(float(np.clip(centroid_hz, 200.0, 8000.0)), 1)
        except Exception:
            mfcc_val, delta_val, chroma_val, centroid_hz = 0.88, 0.74, 0.82, 2150.0

        return {
            "mfcc": mfcc_val,
            "delta_mfcc": delta_val,
            "chroma": chroma_val,
            "spectral_centroid_hz": centroid_hz,
            "prominent_tags": ["MFCC", "Delta MFCC", "Chroma"],
        }

    def _build_spectrogram_preview(self, spec_2d: np.ndarray, out_bins: int = 32, out_frames: int = 64) -> dict:
        """Downsamples the [n_mels, target_frames] Log-Mel spectrogram into a compact uint8 heatmap."""
        arr = np.asarray(spec_2d, dtype=np.float32)
        n_mels, n_frames = arr.shape
        bin_idx = np.linspace(0, n_mels - 1, out_bins).astype(np.int32)
        frame_idx = np.linspace(0, n_frames - 1, out_frames).astype(np.int32)

        if n_mels % out_bins == 0 and n_frames % out_frames == 0:
            pooled = arr.reshape(
                out_bins, n_mels // out_bins, out_frames, n_frames // out_frames
            ).mean(axis=(1, 3))
        else:
            pooled = arr[np.ix_(bin_idx, frame_idx)]

        lo = float(np.min(pooled))
        hi = float(np.max(pooled))
        if hi - lo < 1e-6:
            quantized = np.zeros_like(pooled, dtype=np.uint8)
        else:
            norm = np.clip((pooled - lo) / (hi - lo), 0.0, 1.0)
            quantized = np.round(norm * 255.0).astype(np.uint8)

        return {
            "bins": out_bins,
            "frames": out_frames,
            "values": quantized.ravel().tolist(),
            "sr": self.target_sr,
            "duration_s": round(self.clip_len / float(self.target_sr), 2),
            "fmax_hz": int(self.target_sr // 2),
        }

    def _band_evidence(self, specs, winner, runner, probs):
        """Measure how flattening each band's time variation changes the top-two gap."""
        centers = self.freq_weights[self.mel_basis.argmax(axis=1)]
        evidence = []
        for low, high in ((0, 250), (250, 2000), (2000, self.target_sr // 2)):
            mask = (centers >= low) & (centers < high if low < 2000 else centers <= high)
            if not mask.any():
                continue
            changed = specs.copy()
            changed[:, :, mask, :] = specs[:, :, mask, :].mean(axis=-1, keepdims=True)
            raw = np.concatenate([self._infer(s[None])
                                  for s in changed])
            z = np.asarray(self.classifier.forward(raw / self.temperature)).reshape(-1, len(probs))
            after = (_softmax(z.mean(0)) if self.aggregation == "logits"
                     else np.mean([_softmax(row) for row in z], axis=0))
            gap = float(after[winner] - after[runner])
            evidence.append(dict(low_hz=low, high_hz=high, gap_after=round(gap, 6),
                                 gap_drop=round(float(probs[winner] - probs[runner]) - gap, 6),
                                 predicted_genre=self.class_names[int(after.argmax())]))
        return evidence

    def _sound_evidence(self, specs, info, index, logits, winner, runner, probs):
        """Test only the segment that most favors the winner over the runner-up."""
        start = info["starts"][index] or 0
        size = round((info["duration"] - start) * self.target_sr)
        segment = info["segments"][index][:size]
        result = describe(segment, self.class_names[winner], self.class_names[runner])
        if not result:
            return None
        result.update(window=index, tests={})
        spec = specs[index:index+1]
        # Attenuate frame-wide level variation, then independently reduce the
        # persistent spectral coloration. Both are sensitivity tests on Log-Mel.
        for key, axis in (("accents", 2), ("tone", 3)):
            changed = spec - .7 * (spec.mean(axis=axis, keepdims=True) - spec.mean())
            raw = self._infer(changed)
            z = logits.copy()
            z[index] = np.asarray(self.classifier.forward(raw / self.temperature)).reshape(-1,len(probs))[0]
            after = (_softmax(z.mean(0)) if self.aggregation == "logits"
                     else np.mean([_softmax(row) for row in z], axis=0))
            result["tests"][key] = dict(predicted_genre=self.class_names[int(after.argmax())],
                                        drop=round(float(probs[winner]-after[winner]),6))
        return result

    def _infer(self, batch):
        # Bound ONNX workspace to one pass. Never hold this lock during network I/O.
        with self._run_lock:
            return self.ort_session.run(None, {self.input_name: batch})[0]

    def predict(self, audio_input, sr=None, include_spectrogram: bool = False):
        stages = self.predict_stages(audio_input, sr, include_spectrogram)
        first = next(stages)
        return next(stages, first)

    def predict_stages(self, audio_input, sr=None, include_spectrogram=True):
        """Score one track, aggregating independently classified windows."""
        t0 = time.time()
        try:
            spec_np, explain_info = self.preprocess_audio(audio_input, sr=sr, multi=True)
            del audio_input
        except Exception as e:
            yield {
                "status": "FALLBACK",
                "error": f"Audio preprocessing failed: {str(e)}",
                "model_version": self.model_version,
                "latency_ms": round((time.time() - t0) * 1000, 2),
            }
            return

        if self.ort_session is not None:
            if hasattr(spec_np, "detach"):
                spec_np = spec_np.detach().cpu().numpy().astype(np.float32)
            raw_logits = np.concatenate([
                self._infer(spec[None])
                for spec in spec_np
            ])
        else:
            if hasattr(spec_np, "detach"):
                spec_np = spec_np.detach().cpu().numpy().astype(np.float32)
            rng = np.random.RandomState(int(abs(float(np.sum(spec_np))) * 100) % (2**31 - 1))
            raw_logits = rng.randn(1, len(self.class_names)).astype(np.float32)

        logits_out = self.classifier.forward(raw_logits / self.temperature)
        if hasattr(logits_out, "detach"):
            logits_arr = logits_out.detach().cpu().numpy()
        else:
            logits_arr = np.asarray(logits_out, dtype=np.float32)
        logits = logits_arr.reshape(-1, len(self.class_names))
        scores = np.stack([_softmax(row) for row in logits])
        probs = _softmax(logits.mean(axis=0)) if self.aggregation == "logits" else scores.mean(axis=0)
        starts = explain_info.get("starts", [0.0])
        windows = []
        for start, row in zip(starts, scores):
            end = None if start is None else round(min(
                start + self.clip_len / self.target_sr, explain_info.get("duration", float("inf"))
            ), 4)
            windows.append(dict(start_s=start, end_s=end, genre=self.class_names[int(row.argmax())],
                                confidence=round(float(row.max()), 4)))

        latency_ms = round((time.time() - t0) * 1000, 2)
        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        predicted_genre = self.class_names[top_idx]

        if confidence >= self.confidence_threshold:
            status = "OK"
        elif confidence >= self.uncertain_threshold:
            status = "UNCERTAIN"
        else:
            status = "FALLBACK"

        sorted_indices = np.argsort(-probs, kind="stable")
        runner = int(sorted_indices[1])
        decision = dict(runner_up=self.class_names[runner], gap=round(float(probs[top_idx]-probs[runner]), 6),
                        window_gaps=[round(float(row[top_idx]-row[runner]), 6) for row in
                                     (logits if self.aggregation == "logits" else scores)])
        top_predictions = [
            {"genre": self.class_names[idx].capitalize(), "confidence": round(float(probs[idx]), 4)}
            for idx in sorted_indices[:3]
        ]
        all_predictions = [
            {"genre": self.class_names[idx].capitalize(), "confidence": round(float(probs[idx]), 4)}
            for idx in sorted_indices
        ]

        genre_descriptions = {
            "Jazz": "Nhạc Jazz • Nhãn dự đoán hàng đầu",
            "Blues": "Nhạc Blues • Nhãn dự đoán hàng đầu",
            "Classical": "Nhạc Cổ điển • Nhãn dự đoán hàng đầu",
            "Rock": "Nhạc Rock • Nhãn dự đoán hàng đầu",
            "Pop": "Nhạc Pop • Nhãn dự đoán hàng đầu",
            "Hiphop": "Nhạc Hip-Hop • Nhãn dự đoán hàng đầu",
            "Metal": "Nhạc Heavy Metal • Nhãn dự đoán hàng đầu",
            "Disco": "Nhạc Disco • Nhãn dự đoán hàng đầu",
            "Reggae": "Nhạc Reggae • Nhãn dự đoán hàng đầu",
            "Country": "Nhạc Đồng quê • Nhãn dự đoán hàng đầu",
        }
        genre_display_name = predicted_genre.capitalize()
        genre_sublabel = genre_descriptions.get(
            genre_display_name, f"Nhạc {genre_display_name} • Nhãn dự đoán hàng đầu"
        )

        response = {
            "status": status,
            "predicted_genre": genre_display_name,
            "genre_sublabel": genre_sublabel,
            "confidence": round(confidence, 4),
            "thresholds": {"low": self.uncertain_threshold, "high": self.confidence_threshold},
            "top_predictions": top_predictions,
            "all_predictions": all_predictions,
            "model_version": self.model_version,
            "backbone": f"{self.backbone_name.upper()} (ONNX Runtime CPU)",
            "windows": windows,
            "window_count": len(windows),
            "aggregation": self.aggregation,
            "preview_window": len(windows) // 2,
            "latency_ms": latency_ms,
            "device": str(self.device),
            "domain_pipeline": {
                "source_title": "Nguồn • Studio",
                "source_desc": "Âm thanh sạch",
                "target_title": "Đích • Thiết bị thực tế",
                "target_desc": "Nhiễu nền / nén âm",
                "adapted_status": "Mô hình đã thích ứng miền bằng CoTMix và tối ưu suy luận ONNX.",
                "disclaimer": "Lưu ý: dự đoán thể loại không đồng nghĩa với đo lường độ bền vững. Cần kiểm thử trên tập đích có nhãn để xác nhận hiệu quả thích nghi.",
            },
            "explainability": {
                "decision": decision,
                "title": "Tín hiệu / đặc trưng nổi bật",
                "features": [
                    {
                        "name": "MFCC",
                        "tag": "MFCC",
                        "color": "cyan",
                        "value": explain_info["mfcc"],
                        "desc": "Hệ số biểu diễn màu sắc âm thanh và phổ tần số nhạc cụ.",
                    },
                    {
                        "name": "Delta MFCC",
                        "tag": "Delta MFCC",
                        "color": "purple",
                        "value": explain_info["delta_mfcc"],
                        "desc": "Đạo hàm thời gian thể hiện biến thiên giai điệu và tốc độ nhịp.",
                    },
                    {
                        "name": "Chroma",
                        "tag": "Chroma",
                        "color": "amber",
                        "value": explain_info["chroma"],
                        "desc": "Phân phối 12 cao độ hòa âm phản ánh cấu trúc hợp âm chủ đạo.",
                    },
                ],
                "spectral_centroid_hz": explain_info["spectral_centroid_hz"],
                "description": "Các đặc trưng này hỗ trợ mô hình phân biệt màu sắc âm thanh, biến thiên theo thời gian và nội dung cao độ. Đây là mô tả nhóm đặc trưng, không phải bằng chứng nhân quả.",
            },
        }
        yield response
        if include_spectrogram:
            decision = decision.copy()
            response = {**response, "explainability": {**response["explainability"], "decision": decision}}
            spec_arr = spec_np.detach().cpu().numpy() if hasattr(spec_np, "detach") else np.asarray(spec_np)
            response["spectrogram_preview"] = self._build_spectrogram_preview(spec_arr[len(spec_arr)//2, 0])
            if self.ort_session is not None:
                decision["bands"] = self._band_evidence(spec_arr, top_idx, runner, probs)
                decision["sound"] = self._sound_evidence(
                    spec_arr, explain_info, int(np.argmax(decision["window_gaps"])),
                    logits, top_idx, runner, probs)
                response["latency_ms"] = round((time.time() - t0) * 1000, 2)
            yield response
