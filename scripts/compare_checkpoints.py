"""Screen validation checkpoints or verify the three frozen configurations offline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from app.acoustic_sim import simulate_domain_shift

ROOT = Path("experiments_logs/cross_environment_music")
OUT = Path("build/screen")
LENGTH = 131072


def prepare(final=False):
    waves, labels, tracks, masks = [], [], [], []
    public = {hashlib.md5(p.read_bytes()).hexdigest() for p in Path("data/demo_samples").glob("*.wav")}
    with open("data/MusicGenre/manifest.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["split"] != ("test" if final else "val") or r["md5"] in public:
                continue
            path = Path("data/audio") / r["rel_path"]
            if hashlib.md5(path.read_bytes()).hexdigest() != r["md5"]:
                raise ValueError(f"Manifest mismatch: {path}")
            y, sr = sf.read(path, dtype="float32")
            assert sr == 16000 and y.ndim == 1 and len(y) >= LENGTH
            if np.max(np.abs(y)) < .003:
                continue
            parts = []
            valid = []
            for start in np.linspace(0, len(y) - LENGTH, 3, dtype=int):
                x = y[start:start + LENGTH]
                valid.append(np.max(np.abs(x)) >= .003)
                x = .95 * x / max(np.max(np.abs(x)), 1e-8)
                parts.append([x] + [simulate_domain_shift(x, profile=p, snr_db=8, seed=42)[0]
                                    for p in ("cafe", "street")])
            if not valid[1]:
                raise ValueError(f"Missing baseline center: {path}")
            masks.append(valid)
            waves.append(parts)
            labels.append(int(r["label"]))
            tracks.append(r["track_id"])
    (OUT / "tracks.json").write_text(json.dumps(tracks))
    np.save(OUT / "labels.npy", labels)
    np.save(OUT / "valid.npy", masks)
    np.save(OUT / "waves.npy", np.asarray(waves, dtype=np.float32))


def scores(p, labels):
    pred = p.argmax(-1)
    return [round(float(100 * (pred[:, i] == labels).mean()), 1) for i in range(3)]


def screen(names, final=False):
    import torch
    from configs.data_model_configs import MusicGenre
    from models.models import classifier, get_backbone_class

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    x = np.load(OUT / "waves.npy", mmap_mode="c").reshape(-1, LENGTH)
    labels = np.load(OUT / "labels.npy")
    cfg = MusicGenre()
    report = {}
    for name in names:
        seed = "0" if final else "*"
        paths = sorted(ROOT.glob(f"B1_{name}_cotmix_s{seed}/clean_to_noisy_run_*/checkpoint.pt"))
        if not paths:
            raise FileNotFoundError(name)
        for path in paths:
            key = path.parents[1].name
            fe = get_backbone_class(name)(cfg).eval()
            head = classifier(cfg, feature_dim=fe.feature_dim).eval()
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert checkpoint["configs"]["class_names"] == cfg.class_names
            state = checkpoint["model_dict"]
            if name == "ASTBackbone" and "encoder.encoder.layer.0.layernorm_before.weight" in fe.state_dict():
                # Transformers 5 checkpoint names -> Transformers 4 ASTModel names.
                aliases = {"encoder.layers.": "encoder.encoder.layer.",
                           "attention.q_proj.": "attention.attention.query.",
                           "attention.k_proj.": "attention.attention.key.",
                           "attention.v_proj.": "attention.attention.value.",
                           "attention.o_proj.": "attention.output.dense.",
                           "mlp.fc1.": "intermediate.dense.", "mlp.fc2.": "output.dense."}
                for old, new in aliases.items():
                    state = {k.replace(old, new): v for k, v in state.items()}
            for prefix, module in (("feature_extractor.", fe), ("classifier.", head)):
                module.load_state_dict({k[len(prefix):]: v for k, v in state.items()
                                        if k.startswith(prefix)}, strict=True)
            net = torch.nn.Sequential(fe, head).eval().to(device)
            if final and name == "AudioCNN":
                # Original librosa.stft used zeros outside the waveform.
                fe.frontend.pad_mode = "constant"
            with torch.inference_mode():
                values = [net(torch.from_numpy(x[i:i+16]).to(device)).cpu()
                          for i in range(0, len(x), 16)]
                logits = torch.cat(values).reshape(len(labels), 3, 3, 10)
                np.save(OUT / (key + ".npy"), logits.numpy())
                if final:
                    valid = torch.from_numpy(np.load(OUT / "valid.npy"))[:, :, None, None]
                    combined = (logits * valid).sum(1) / valid.sum(1)
                    pred = (logits[:, 1] if name == "AudioCNN" else combined).argmax(-1).numpy()
                    result = {}
                    for i, group in enumerate(("clean", "cafe", "street")):
                        actual = labels
                        counts = np.zeros((10, 10), dtype=int)
                        np.add.at(counts, (actual, pred[:, i]), 1)
                        total = counts.sum(0) + counts.sum(1)
                        result[group] = dict(correct=int(counts.trace()), n=len(actual),
                                             macro_f1=float((2 * counts.diagonal() / total.clip(min=1)).mean()),
                                             confusion=counts.tolist())
                    report[name] = result
                    print(name, [m["correct"] for m in result.values()], len(labels), flush=True)
                    continue
                probs = logits.softmax(-1)
                print(key, "center", scores(probs[:, 1].numpy(), labels),
                      "3prob", scores(probs.mean(1).numpy(), labels),
                      "3logit", scores(logits.mean(1).numpy(), labels), flush=True)
            del net, fe, head, checkpoint, state
    if final:
        (OUT / "holdout.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--final", action="store_true", help="Fixed held-out test, excluding the public samples")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    if args.final:
        if args.models or args.prepare:
            parser.error("Final evaluation uses only the frozen model list")
        OUT = Path("build/holdout")
        OUT.mkdir(parents=True, exist_ok=True)
        prepare(final=True)
        screen(["AudioCNN", "EfficientAT", "PANNsCNN14"], final=True)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        prepare()
    if args.models:
        screen(args.models)
