import io
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from app.main import _run_domain_simulation
from app.service import MusicGenrePredictor


class WindowTests(unittest.TestCase):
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
