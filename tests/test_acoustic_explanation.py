import numpy as np
import pytest

from app.acoustic_explanation import RATE, measure


@pytest.mark.parametrize("bpm", [90, 120, 150])
def test_pulse_repetition(bpm):
    t = np.arange(RATE * 8) / RATE
    x = np.sin(2*np.pi*t*400)*np.exp(-40*(t % (60/bpm)))
    assert measure(x)["bpm"] == pytest.approx(bpm, abs=2)
    assert measure(x[:RATE])["bpm"] is None


def test_sustained_notes_have_no_invented_beat():
    t = np.arange(RATE * 5) / RATE
    low, high = [measure(np.sin(2*np.pi*t*f)) for f in (100, 3000)]
    assert low["brightness"] < high["brightness"]
    assert low["bass"] > 99 and high["bass"] < 1
    assert low["bpm"] is high["bpm"] is None
    assert measure(np.zeros(RATE)) is None


def test_sound_evidence_uses_strongest_window(predictor):
    track = "data/demo_samples/rock_demo.wav"
    plain = predictor.predict(track)
    result = predictor.predict(track, include_spectrogram=True)
    d = result["explainability"]["decision"]
    sound = d["sound"]
    assert sound["window"] == np.argmax(d["window_gaps"])
    assert result["all_predictions"] == plain["all_predictions"]
    assert "sound" not in plain["explainability"]["decision"]
    assert set(sound["tests"]) == {"tone", "accents"}
    assert all(test["predicted_genre"] in predictor.class_names for test in sound["tests"].values())
    assert {"bass", "brightness", "dynamics"} <= sound["comparisons"].keys()


def test_short_recording_does_not_infer_tempo_from_wrapping(predictor):
    t = np.arange(RATE//2) / RATE
    audio = np.sin(2*np.pi*t*400)*np.exp(-40*t)
    result = predictor.predict(audio, sr=RATE, include_spectrogram=True)
    assert result["explainability"]["decision"]["sound"]["values"]["bpm"] is None
