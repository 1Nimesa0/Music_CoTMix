import numpy as np
import pytest


def test_xai_uses_model_thresholds_and_does_not_change_prediction(predictor):
    track = "data/demo_samples/rock_demo.wav"
    plain = predictor.predict(track)
    result = predictor.predict(track, include_spectrogram=True)
    assert result["all_predictions"] == plain["all_predictions"]
    assert result["thresholds"] == {"low": predictor.uncertain_threshold, "high": predictor.confidence_threshold}
    decision = result["explainability"]["decision"]
    first, second = result["top_predictions"][:2]
    assert decision["runner_up"] == second["genre"].lower()
    assert decision["gap"] == pytest.approx(first["confidence"]-second["confidence"], abs=.00011)
    assert len(decision["window_gaps"]) == len(result["windows"])
    assert np.mean(decision["window_gaps"]) >= -1e-6
    assert "bands" not in plain["explainability"]["decision"]
    assert [(b["low_hz"], b["high_hz"]) for b in decision["bands"]] == [(0,250),(250,2000),(2000,8000)]
    for band in decision["bands"]:
        assert band["gap_drop"] + band["gap_after"] == pytest.approx(decision["gap"], abs=2e-6)


def test_constant_spectrum_has_no_time_variation_effect(predictor):
    spec = np.zeros((1, 1, predictor.n_mels, predictor.target_frames), dtype=np.float32)
    from app.service import _softmax
    logits = predictor.ort_session.run(None, {predictor.input_name: spec})[0][0]
    p = _softmax(logits / predictor.temperature)
    winner, runner = np.argsort(-p)[:2]
    assert all(abs(b["gap_drop"]) < 1e-5 for b in predictor._band_evidence(spec, winner, runner, p))
