"""
TC-11: Polished Demo UI, Spectrogram Preview, System Info & Cross-Environment Lab Tests
=======================================================================================
Verifies all new capabilities added for the upgraded Music_CoTMix Demo while ensuring
strict security (profile/genre whitelists) and zero regression on existing contracts.
"""

import base64
import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def _make_wav_bytes(freq_hz: float = 440.0, duration_s: float = 3.0, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    y = (0.45 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


class TestDemoEnhancements:

    def test_root_ui_and_static_assets(self):
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        assert "Music DOMAIN AI" in html
        assert resp.headers["cache-control"] == "no-store"
        for asset in ("/static/styles.css", "/static/studio.css", "/static/i18n.js", "/static/app.js"):
            assert asset + "?v=" in html
            a_resp = client.get(asset)
            assert a_resp.status_code == 200
            assert len(a_resp.text) > 100

        for tab_id in ("tab-predict", "tab-domain", "tab-history", "tab-settings", "xai-toggle-checkbox"):
            assert f'id="{tab_id}"' in html

    def test_system_info_endpoint(self):
        resp = client.get("/api/system-info")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["ram_budget_mb"] == 512.0
        assert isinstance(data["ram_usage_mb"], (int, float))
        assert len(data["classes"]) == 10
        assert "frontend" in data
        assert set(data["profiles"]) == {"clean", "phone", "cafe", "street", "reverb"}

    def test_predict_spectrogram_opt_in(self):
        wav = _make_wav_bytes()

        # Default call keeps compact contract (no spectrogram_preview bloat)
        default_resp = client.post("/predict", files={"file": ("tone.wav", wav, "audio/wav")})
        assert default_resp.status_code == 200
        assert "spectrogram_preview" not in default_resp.json()

        # Opt-in call returns compact 32x64 uint8 spectrogram preview
        spec_resp = client.post(
            "/predict?include_spectrogram=true",
            files={"file": ("tone.wav", wav, "audio/wav")},
        )
        assert spec_resp.status_code == 200
        spec = spec_resp.json().get("spectrogram_preview")
        assert spec is not None
        assert spec["bins"] == 32
        assert spec["frames"] == 64
        assert len(spec["values"]) == 32 * 64
        assert min(spec["values"]) >= 0 and max(spec["values"]) <= 255

    def test_fast_predict_skips_heavy_xai(self, monkeypatch):
        from app.service import MusicGenrePredictor

        def _should_not_run(*args, **kwargs):
            raise AssertionError("Stage-2 XAI should be skipped when XAI toggle is OFF")

        monkeypatch.setattr(MusicGenrePredictor, "_band_evidence", _should_not_run)
        monkeypatch.setattr(MusicGenrePredictor, "_sound_evidence", _should_not_run)

        wav = _make_wav_bytes()
        resp = client.post(
            "/predict?include_spectrogram=false&stream_xai=false",
            files={"file": ("fast.wav", wav, "audio/wav")},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        data = resp.json()
        assert data["predicted_genre"]
        assert "spectrogram_preview" not in data
        assert "bands" not in data["explainability"]["decision"]
        assert "sound" not in data["explainability"]["decision"]

    def test_sample_predict_with_spectrogram(self):
        resp = client.post("/sample-predict/jazz?include_spectrogram=true")
        assert resp.status_code == 200
        data = resp.json()
        assert data["sample_genre"] == "jazz"
        assert "spectrogram_preview" in data
        assert len(data["spectrogram_preview"]["values"]) == 2048

    def test_simulate_domain_with_preset(self):
        resp = client.post(
            "/api/simulate-domain",
            data={"genre": "jazz", "profile": "cafe", "snr_db": "8", "seed": "42"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "clean" in data and "noisy" in data and "comparison" in data
        assert data["comparison"]["profile"] == "cafe"
        assert data["comparison"]["snr_db"] == 8.0
        assert "spectrogram_preview" in data["clean"]
        assert "spectrogram_preview" in data["noisy"]

        # Verify both returned A/B WAV audios decode cleanly
        clean_wav = base64.b64decode(data["clean_audio_b64"])
        noisy_wav = base64.b64decode(data["noisy_audio_b64"])
        y_clean, sr_c = sf.read(io.BytesIO(clean_wav))
        y_noisy, sr_n = sf.read(io.BytesIO(noisy_wav))
        assert sr_c == 16000 and sr_n == 16000
        assert len(y_clean) > 1000 and len(y_noisy) > 1000

    def test_simulate_domain_with_uploaded_file(self):
        wav = _make_wav_bytes(freq_hz=330.0)
        resp = client.post(
            "/api/simulate-domain",
            data={"profile": "street", "snr_db": "5", "seed": "7"},
            files={"file": ("custom_clip.wav", wav, "audio/wav")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["source_name"] == "custom_clip.wav"
        assert data["comparison"]["profile"] == "street"
        assert data["comparison"]["mic_filter"] is True

    def test_simulate_domain_validation_and_security(self):
        # Invalid profile blocked
        r_prof = client.post("/api/simulate-domain", data={"genre": "jazz", "profile": "evil_profile"})
        assert r_prof.status_code == 400

        # Path traversal in genre blocked
        r_trav = client.post("/api/simulate-domain", data={"genre": "../../../etc/passwd", "profile": "cafe"})
        assert r_trav.status_code == 404

        # Missing both genre and file
        r_empty = client.post("/api/simulate-domain", data={"profile": "cafe"})
        assert r_empty.status_code == 400
