"""
Production ONNX Export & Numerical Parity Verification Utility (`export.py`).

Exports any trained AudioBackbone (`encoder + classifier`) to ONNX (opset 14)
with spectrogram input [B, 1, F, T] -> logits [B, 10], writes accompanying
metadata JSON (`*.meta.json`) recording frontend parameters and class names,
and verifies numerical parity against PyTorch (< 1e-4 max absolute difference).
"""

import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import torch

from configs.data_model_configs import MusicGenre
from models.models import classifier, get_backbone_class


class SpectrogramToLogits(torch.nn.Module):
    """Wraps backbone.encode + classifier for clean ONNX export without STFT ops."""

    def __init__(self, feature_extractor, cls_head):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.classifier = cls_head

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        feat = self.feature_extractor.encode(spec)
        return self.classifier(feat)


def export_onnx(
    backbone_name: str,
    checkpoint_path: str,
    output_dir: str = "models/checkpoints",
    output_name: str = "music_cotmix_prod",
    parity_out: str = "docs/report/evidence/E9/onnx_parity.json",
    temperature: float = 1.0,
    aggregation: str = "probabilities",
    model_version: str = "",
):
    if not np.isfinite(temperature) or temperature <= 0 or aggregation not in ("probabilities", "logits"):
        raise ValueError("Invalid inference configuration")
    cfg = MusicGenre()
    cfg.pretrained = False
    fe = get_backbone_class(backbone_name)(cfg).eval()
    cls = classifier(cfg, feature_dim=fe.feature_dim).eval()

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"[Export] Loading checkpoint '{checkpoint_path}' for backbone '{backbone_name}'...")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if ckpt.get("configs", {}).get("class_names", cfg.class_names) != cfg.class_names:
        raise ValueError("Checkpoint uses a different label order")
    state_dict = ckpt.get("model_dict", ckpt)

    fe_dict, cls_dict = {}, {}
    for k, v in state_dict.items():
        if k.startswith("feature_extractor."):
            fe_dict[k[len("feature_extractor.") :]] = v
        elif k.startswith("classifier."):
            cls_dict[k[len("classifier.") :]] = v
        elif k.startswith("network.0."):
            fe_dict[k[len("network.0.") :]] = v
        elif k.startswith("network.1."):
            cls_dict[k[len("network.1.") :]] = v

    fe.load_state_dict(fe_dict, strict=True)
    cls.load_state_dict(cls_dict, strict=True)

    wrapper = SpectrogramToLogits(fe, cls).eval()

    # Create deterministic dummy waveform and pass through exact PyTorch frontend
    torch.manual_seed(42)
    dummy_wav = torch.randn(1, 131072, dtype=torch.float32)
    with torch.no_grad():
        dummy_spec = fe.extract_spectrogram(dummy_wav)
        pt_logits = wrapper(dummy_spec).numpy()

    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, f"{output_name}.onnx")
    meta_path = os.path.join(output_dir, f"{output_name}.meta.json")

    print(f"[Export] Exporting ONNX graph (input shape={tuple(dummy_spec.shape)}) -> '{onnx_path}'...")
    torch.onnx.export(
        wrapper,
        dummy_spec,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["spectrogram"],
        output_names=["logits"],
        dynamic_axes={"spectrogram": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    # Verify strict numerical parity with ONNX Runtime
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"spectrogram": dummy_spec.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_abs_diff = float(np.mean(np.abs(pt_logits - ort_logits)))
    onnx_size_mb = round(os.path.getsize(onnx_path) / (1024 * 1024), 2)
    parity_pass = max_abs_diff < 1e-4

    fe_front = fe.frontend
    import librosa
    np.savez_compressed(
        os.path.join(output_dir, output_name + ".filters.npz"),
        mel=fe_front.mel_fb.detach().cpu().numpy(),
        chroma=librosa.filters.chroma(sr=fe_front.sample_rate, n_fft=fe_front.n_fft),
    )
    meta = {
        "backbone": backbone_name,
        "model_version": model_version or f"cotmix-{backbone_name.lower()}-onnx-v2.0.0",
        "temperature": temperature,
        "aggregation": aggregation,
        "class_names": cfg.class_names,
        "onnx_file": os.path.basename(onnx_path),
        "onnx_size_mb": onnx_size_mb,
        "input_shape": list(dummy_spec.shape),
        "frontend": {
            "sample_rate": fe_front.sample_rate,
            "n_fft": fe_front.n_fft,
            "hop_length": fe_front.hop_length,
            "n_mels": fe_front.n_mels,
            "fmin": fe_front.fmin,
            "fmax": fe_front.fmax,
            "pad_mode": fe_front.pad_mode,
            "target_frames": fe_front.target_frames,
            "norm_mode": fe_front.norm_mode,
        },
        "parity": {
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "threshold": 1e-4,
            "passed": parity_pass,
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if parity_out:
        os.makedirs(os.path.dirname(parity_out), exist_ok=True)
        with open(parity_out, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    print(
        f"[Export] ONNX saved ({onnx_size_mb:.2f} MB) | max_abs_diff={max_abs_diff:.2e} | "
        f"parity={'PASS' if parity_pass else 'FAIL'}"
    )
    if not parity_pass:
        sys.exit(1)
    return onnx_path, meta_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export winning AudioBackbone to ONNX with parity check")
    parser.add_argument("--backbone", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--output_dir", default="models/checkpoints", type=str)
    parser.add_argument("--output_name", default="music_cotmix_prod", type=str)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--aggregation", choices=["probabilities", "logits"], default="probabilities")
    parser.add_argument("--model_version", default="")
    args = parser.parse_args()
    export_onnx(args.backbone, args.checkpoint, args.output_dir, args.output_name,
                temperature=args.temperature, aggregation=args.aggregation, model_version=args.model_version)
