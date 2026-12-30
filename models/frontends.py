"""
Unified PyTorch Audio Frontends for Cross-Environment Music Genre Recognition.

Every AudioBackbone exposes a `frontend` module that converts raw 16 kHz mono
waveforms [B, L] (or [B, 1, L]) into 2D time-frequency representations [B, 1, F, T].
CoTMix 2D Temporal Mixup operates strictly between `frontend` and `encoder`,
guaranteeing identical preprocessing between offline training and online serving.
"""

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogMelFrontend(nn.Module):
    """
    Standard 128-bin Log-Mel Spectrogram frontend [B, 1, 128, 256] at 16 kHz.
    Matches legacy AudioCNN / CRNN / ShortChunkResNet / DinoV3 input contract.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        fmin: float = 0.0,
        fmax: float = 8000.0,
        target_frames: int = 256,
        norm_mode: str = "db_clip",
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.pad_mode = "reflect"
        self.target_frames = target_frames
        self.norm_mode = norm_mode

        mel_fb = librosa.filters.mel(
            sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
        )
        self.register_buffer("mel_fb", torch.from_numpy(mel_fb).float())
        self.register_buffer("window", torch.hann_window(n_fft))

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        # Allow passing precomputed 4D spectrograms directly (e.g. unit tests)
        if x.dim() == 4:
            return x
        if x.dim() == 3:
            x = x.squeeze(1)

        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            center=True,
            pad_mode=self.pad_mode,
            return_complex=True,
        )
        power = stft.abs().pow(2)  # [B, n_fft//2+1, T]
        mel = torch.matmul(self.mel_fb, power)  # [B, n_mels, T]

        if self.norm_mode == "db_clip":
            mel_clamped = torch.clamp(mel, min=1e-10)
            ref = mel_clamped.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-10)
            log_mel = 10.0 * torch.log10(mel_clamped / ref)
            log_mel = torch.clamp(log_mel, min=-80.0, max=0.0)
            out = torch.clamp((log_mel + 40.0) / 40.0, -1.0, 1.0)
        elif self.norm_mode == "log10_panns":
            out = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        elif self.norm_mode == "log_efficientat":
            out = torch.log(mel + 1e-5)
            mean = out.mean(dim=(-2, -1), keepdim=True)
            std = out.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
            out = (out - mean) / std
        elif self.norm_mode == "ast_fbank":
            # Log-mel energy standardized with AudioSet AST statistics
            out = torch.log(torch.clamp(mel, min=1e-6))
            out = (out - (-4.2677393)) / (4.5689974 * 2.0)
        else:
            out = torch.log1p(mel)

        # Pad or crop time dimension if target_frames is fixed
        if self.target_frames is not None:
            t_cur = out.shape[-1]
            if t_cur < self.target_frames:
                out = F.pad(out, (0, self.target_frames - t_cur))
            elif t_cur > self.target_frames:
                out = out[..., : self.target_frames]

        return out.unsqueeze(1)  # [B, 1, F, T]


def make_frontend(name: str) -> LogMelFrontend:
    """Factory returning the exact frontend matched to each backbone."""
    key = name.lower()
    if key in ("audiocnn", "cnn", "crnn", "shortchunkresnet", "resnet", "dinov3"):
        return LogMelFrontend(
            sample_rate=16000, n_fft=2048, hop_length=512,
            n_mels=128, fmin=0.0, fmax=8000.0,
            target_frames=256, norm_mode="db_clip",
        )
    if key in ("efficientat", "mobilenetv3", "mn10"):
        return LogMelFrontend(
            sample_rate=16000, n_fft=512, hop_length=160,
            n_mels=128, fmin=0.0, fmax=8000.0,
            target_frames=820, norm_mode="log_efficientat",
        )
    if key in ("panns", "cnn14", "panns_cnn14"):
        return LogMelFrontend(
            sample_rate=16000, n_fft=512, hop_length=160,
            n_mels=64, fmin=50.0, fmax=8000.0,
            target_frames=820, norm_mode="log10_panns",
        )
    if key in ("ast",):
        return LogMelFrontend(
            sample_rate=16000, n_fft=400, hop_length=160,
            n_mels=128, fmin=20.0, fmax=8000.0,
            target_frames=1024, norm_mode="ast_fbank",
        )
    raise ValueError(f"Unknown frontend name: {name}")
