import json

from app.service import MusicGenrePredictor


def test_stream_upload(client, real_blues_audio_bytes):
    files = {"file": ("track.wav", real_blues_audio_bytes, "audio/wav")}
    res = client.post("/predict?stream_xai=true", files=files)
    assert res.headers["content-type"].startswith("application/x-ndjson")
    first, last = map(json.loads, res.iter_lines())
    assert first["stage"] == "prediction" and first["filename"] == "track.wav"
    assert "bands" not in first["explainability"]["decision"]
    assert last["stage"] == "xai" and last["spectrogram_preview"]
    assert len(last["explainability"]["decision"]["bands"]) == 3
    assert last["explainability"]["decision"]["sound"]
    plain = client.post("/predict", files=files).json()
    assert first["all_predictions"] == plain["all_predictions"]


def test_deferred_xai_failure(client, monkeypatch):
    def fail(*args):
        raise RuntimeError("XAI unavailable")

    monkeypatch.setattr(MusicGenrePredictor, "_band_evidence", fail)
    res = client.post("/sample-predict/rock?stream_xai=true")
    first, last = map(json.loads, res.iter_lines())
    assert first["predicted_genre"] and first["sample_genre"] == "rock"
    assert last == {"stage": "xai_error"}
