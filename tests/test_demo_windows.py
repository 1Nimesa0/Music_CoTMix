import io
import os
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from app.main import _run_domain_simulation, serving_model_path
from app.service import MusicGenrePredictor


class WindowTests(unittest.TestCase):
    def test_render_migration_preserves_rollback_and_custom_models(self):
        legacy = "models/checkpoints/music_cotmix_prod.onnx"
        with patch.dict(os.environ, {"RENDER": "true", "MODEL_PATH": legacy, "DEMO_WINDOWS": "3"}):
            self.assertEqual(serving_model_path(), "models/checkpoints/efficientat.onnx")
            os.environ["DEMO_WINDOWS"] = "1"
            self.assertEqual(serving_model_path(), legacy)
            os.environ["MODEL_PATH"] = "custom.onnx"
            os.environ["DEMO_WINDOWS"] = "3"
            self.assertEqual(serving_model_path(), "custom.onnx")

    def test_precomputed_filters_and_fft_match_reference(self):
        import librosa
        p = MusicGenrePredictor(checkpoint_path="models/checkpoints/efficientat.onnx")
        x = self.wave[:p.clip_len]
        expected = librosa.filters.mel(sr=16000, n_fft=512, n_mels=128)
        np.testing.assert_allclose(p.mel_basis, expected, atol=1e-7)
        ref = librosa.stft(x, n_fft=512, hop_length=160, pad_mode="reflect")
        mel = expected @ (np.abs(ref) ** 2)
        spec = np.log(mel + 1e-5)
        spec = (spec - spec.mean()) / spec.std(ddof=1)
        actual, _ = p._spectrum(x)
        np.testing.assert_allclose(actual[0, 0], spec, atol=1e-5)

    @classmethod
    def setUpClass(cls):
        cls.p = MusicGenrePredictor(checkpoint_path="models/checkpoints/music_cotmix_prod.onnx")
        cls.p.max_windows = 3
        cls.wave = np.sin(np.arange(480000, dtype=np.float32) * .1)

    def test_offsets_and_microphone(self):
        windows = self.p.windows(self.wave)
        self.assertEqual(windows.starts, [0., 10.904, 21.808])
        self.assertTrue(all(len(x) == 131072 for x in windows.segments))
        self.assertEqual(len(self.p.windows(self.wave[:240000]).segments), 2)
        self.assertEqual(len(self.p.windows(self.wave[:64000]).segments), 1)
        result = self.p.predict(self.wave[:64000])
        self.assertEqual(result["windows"][0]["end_s"], 4.)

    def test_stereo_resampling_and_silent_intro(self):
        audio = self.wave.copy()
        audio[:131072] = 0
        buf = io.BytesIO()
        sf.write(buf, np.stack([audio, audio], axis=1)[::2], 8000, format="WAV")
        windows = self.p.windows(buf.getvalue())
        self.assertEqual(windows.starts, [10.904, 21.808])
        self.assertTrue(all(len(x) == 131072 for x in windows.segments))

    def test_average_probabilities_and_preview(self):
        logits = np.full((3, 10), -15.)
        logits[0, 1] = logits[2, 1] = 3
        logits[1, 5] = 50
        with patch.object(self.p.classifier, "forward", return_value=logits):
            r = self.p.predict(self.wave, include_spectrogram=True)
        self.assertEqual(r["window_count"], 3)
        self.assertEqual(r["preview_window"], 1)
        self.assertEqual(r["windows"][1]["genre"], "jazz")
        self.assertEqual(r["predicted_genre"], "Classical")
        self.assertAlmostEqual(r["confidence"], 2/3, places=3)
        self.assertIn("spectrogram_preview", r)

    def test_simulation_uses_same_offsets(self):
        payload = _run_domain_simulation(self.p, self.wave, "test", "cafe", 8, 42)
        for source in ("clean", "noisy"):
            self.assertEqual([w["start_s"] for w in payload[source]["windows"]],
                             [0., 10.904, 21.808])
        self.assertEqual(payload["clean"]["predicted_genre"], self.p.predict(self.wave)["predicted_genre"])

    def test_metadata_calibrated_thresholds_and_explicit_override(self):
        p_meta = MusicGenrePredictor(checkpoint_path="models/checkpoints/efficientat.onnx")
        self.assertAlmostEqual(p_meta.confidence_threshold, 0.75, places=3)
        self.assertAlmostEqual(p_meta.uncertain_threshold, 0.45, places=3)
        p_override = MusicGenrePredictor(
            checkpoint_path="models/checkpoints/efficientat.onnx",
            confidence_threshold=0.80,
            uncertain_threshold=0.60,
        )
        self.assertAlmostEqual(p_override.confidence_threshold, 0.80, places=3)
        self.assertAlmostEqual(p_override.uncertain_threshold, 0.60, places=3)
