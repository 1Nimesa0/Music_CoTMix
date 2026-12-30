import os
from pathlib import Path

from scripts.run_demo import configure_local_model


def test_launcher_requires_complete_local_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_PATH", "")
    web = Path("models/checkpoints/efficientat.onnx")
    refit = Path("models/local/efficientat_v23_refit.onnx")
    for path in (web, refit):
        path.parent.mkdir(parents=True)
        path.touch()
    refit.with_suffix(".meta.json").touch()
    configure_local_model()
    assert Path(os.environ["MODEL_PATH"]) == web
    monkeypatch.delenv("MODEL_PATH")
    refit.with_suffix(".filters.npz").touch()
    configure_local_model()
    assert Path(os.environ["MODEL_PATH"]) == refit
    focus = refit.with_name("efficientat_v24_focus.onnx")
    focus.touch()
    focus.with_suffix(".meta.json").touch()
    monkeypatch.delenv("MODEL_PATH")
    configure_local_model()
    assert Path(os.environ["MODEL_PATH"]) == refit
    focus.with_suffix(".filters.npz").touch()
    monkeypatch.delenv("MODEL_PATH")
    configure_local_model()
    assert Path(os.environ["MODEL_PATH"]) == focus
    rock = focus.with_name("efficientat_v26_rock.onnx")
    rock.touch()
    rock.with_suffix(".filters.npz").touch()
    monkeypatch.delenv("MODEL_PATH")
    configure_local_model()
    assert Path(os.environ["MODEL_PATH"]) == focus
    rock.with_suffix(".meta.json").touch()
    monkeypatch.delenv("MODEL_PATH")
    configure_local_model()
    assert Path(os.environ["MODEL_PATH"]) == rock
    monkeypatch.setenv("MODEL_PATH", "custom.onnx")
    configure_local_model()
    assert os.environ["MODEL_PATH"] == "custom.onnx"
