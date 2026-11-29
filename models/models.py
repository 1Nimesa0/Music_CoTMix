"""
Audio Backbone Models for Cross-Environment Music Genre Recognition.

Provides a unified `AudioBackbone` interface decoupling:
  1. `frontend`: raw 16 kHz waveform [B, L] -> 2D spectrogram [B, 1, F, T]
  2. `encode`:   2D spectrogram [B, 1, F, T] -> latent embedding [B, feature_dim]

Backbones implemented:
  - AudioCNN         (M1): Lightweight 4-block 2D CNN (~0.3M params, from scratch)
  - CRNN             (M2): 4-block 2D CNN + 2-layer BiGRU (Choi et al., 2017, ~0.4M params)
  - ShortChunkResNet (M3): 7-block residual 2D CNN (Won et al., 2020, ~13M params)
  - EfficientAT      (M4): MobileNetV3-Large adapted for audio spectrograms (~4.9M params, pretrained)
  - PANNsCNN14       (M5): PANNs CNN14-16k (Kong et al., 2020, ~80M params, AudioSet pretrained)
  - ASTBackbone      (M6): Audio Spectrogram Transformer (Gong et al., 2021, ~87M params, AudioSet pretrained)
  - DinoV3           (B4): Vision Transformer baseline retained strictly for quantitative comparison
"""

import os
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.frontends import make_frontend

PRETRAINED_CACHE_DIR = os.path.join("models", "pretrained_cache")


def _download_if_missing(url: str, filename: str) -> str:
    os.makedirs(PRETRAINED_CACHE_DIR, exist_ok=True)
    dst = os.path.join(PRETRAINED_CACHE_DIR, filename)
    if not os.path.exists(dst) or os.path.getsize(dst) < 1024:
        print(f"[Pretrained] Downloading {filename} from {url} ...")
        urllib.request.urlretrieve(url, dst)
        print(f"[Pretrained] Saved {dst} ({os.path.getsize(dst) / (1024 * 1024):.1f} MB)")
    return dst


def get_backbone_class(backbone_name: str):
    """Return the backbone class matching `backbone_name` (case-insensitive aliases supported)."""
    key = backbone_name.strip().lower()
    registry = {
        "audiocnn": AudioCNN,
        "cnn": AudioCNN,
        "crnn": CRNN,
        "shortchunkresnet": ShortChunkResNet,
        "resnet": ShortChunkResNet,
        "efficientat": EfficientAT,
        "mobilenetv3": EfficientAT,
        "mn10": EfficientAT,
        "panns": PANNsCNN14,
        "cnn14": PANNsCNN14,
        "panns_cnn14": PANNsCNN14,
        "pannscnn14": PANNsCNN14,
        "ast": ASTBackbone,
        "astbackbone": ASTBackbone,
        "dinov3": DinoV3,
    }
    if key in registry:
        return registry[key]
    if backbone_name in globals():
        return globals()[backbone_name]
    raise NotImplementedError(f"Backbone not found: {backbone_name}")


class AudioBackbone(nn.Module):
    """Unified interface for all audio backbones."""

    sample_rate: int = 16000
    feature_dim: int = 384

    def __init__(self, frontend_name: str):
        super().__init__()
        self.frontend = make_frontend(frontend_name)
        self.backbone_id = frontend_name

    def extract_spectrogram(self, x: torch.Tensor) -> torch.Tensor:
        return self.frontend(x)

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spec = self.extract_spectrogram(x)
        return self.encode(spec)


# ==============================================================================
# M1: AudioCNN (Lightweight 4-block 2D CNN, ~0.3M params)
# ==============================================================================
class AudioCNN(AudioBackbone):
    def __init__(self, configs):
        super().__init__("audiocnn")
        in_channels = getattr(configs, "input_channels", 1)
        base_channels = getattr(configs, "mid_channels", 32)
        dropout = getattr(configs, "dropout", 0.2)
        out_dim = getattr(configs, "feature_dim", 384)

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Dropout(dropout),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_channels * 4, out_dim),
            nn.ReLU(inplace=True),
        )
        self.feature_dim = out_dim

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        x = self.conv1(spec)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return self.proj(x)


# ==============================================================================
# M2: CRNN (Choi et al., 2017 — 2D CNN + 2-layer BiGRU, ~0.4M params)
# ==============================================================================
class CRNN(AudioBackbone):
    def __init__(self, configs):
        super().__init__("crnn")
        dropout = getattr(configs, "dropout", 0.2)
        self.bn_in = nn.BatchNorm2d(1)
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            nn.MaxPool2d((2, 2)),
            nn.Dropout(dropout * 0.5),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ELU(inplace=True),
            nn.MaxPool2d((4, 2)),
            nn.Dropout(dropout * 0.5),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ELU(inplace=True),
            nn.MaxPool2d((4, 2)),
            nn.Dropout(dropout * 0.5),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ELU(inplace=True),
            nn.MaxPool2d((4, 2)),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=64,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.feature_dim = 256  # concat(mean_pool, max_pool) over 128-dim BiGRU outputs

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        x = self.bn_in(spec)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)  # [B, 64, F'=1, T'=16]
        x = x.mean(dim=2).transpose(1, 2)  # [B, T', 64]
        out, _ = self.gru(x)  # [B, T', 128]
        mean_pool = out.mean(dim=1)
        max_pool = out.amax(dim=1)
        return torch.cat([mean_pool, max_pool], dim=-1)


# ==============================================================================
# M3: Short-chunk ResNet (Won et al., 2020 — 7 residual blocks, ~13M params)
# ==============================================================================
class Res2dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool: tuple = (2, 2)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.pool = nn.MaxPool2d(pool) if pool is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + identity, inplace=True)
        return self.pool(out)


class ShortChunkResNet(AudioBackbone):
    def __init__(self, configs):
        super().__init__("shortchunkresnet")
        dropout = getattr(configs, "dropout", 0.3)
        self.bn_in = nn.BatchNorm2d(1)
        self.layer1 = Res2dBlock(1, 128, pool=(2, 2))
        self.layer2 = Res2dBlock(128, 128, pool=(2, 2))
        self.layer3 = Res2dBlock(128, 256, pool=(2, 2))
        self.layer4 = Res2dBlock(256, 256, pool=(2, 2))
        self.layer5 = Res2dBlock(256, 256, pool=(2, 2))
        self.layer6 = Res2dBlock(256, 256, pool=(2, 2))
        self.layer7 = Res2dBlock(256, 512, pool=(2, 2))
        self.dropout = nn.Dropout(dropout)
        self.feature_dim = 512

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        x = self.bn_in(spec)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = F.adaptive_max_pool2d(x, (1, 1)).flatten(1) + F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        return self.dropout(x)


# ==============================================================================
# M4: EfficientAT MobileNetV3-Large (~4.9M params, pretrained)
# ==============================================================================
class EfficientAT(AudioBackbone):
    """
    MobileNetV3-Large audio spectrogram backbone inspired by EfficientAT (Schmid et al., 2023).
    Loads pretrained MobileNetV3-Large weights adapted to 1-channel Log-Mel spectrograms
    with global average + max pooling for low-latency CPU deployment.
    """

    def __init__(self, configs):
        super().__init__("efficientat")
        import timm

        pretrained = getattr(configs, "pretrained", True)
        self.encoder = timm.create_model(
            "mobilenetv3_large_100",
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
            global_pool="avg",
        )
        self.feature_dim = getattr(self.encoder, "head_hidden_size", None) or 1280
        self.dropout = nn.Dropout(getattr(configs, "dropout", 0.2))

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(spec)
        return self.dropout(feat)


# ==============================================================================
# M5: PANNs CNN14-16k (Kong et al., 2020 — ~80M params, AudioSet pretrained)
# ==============================================================================
class PANNsConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, pool_size=(2, 2)) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class PANNsCNN14(AudioBackbone):
    ZENODO_URL = "https://zenodo.org/record/3987831/files/Cnn14_16k_mAP%3D0.438.pth?download=1"

    def __init__(self, configs):
        super().__init__("panns")
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = PANNsConvBlock(1, 64)
        self.conv_block2 = PANNsConvBlock(64, 128)
        self.conv_block3 = PANNsConvBlock(128, 256)
        self.conv_block4 = PANNsConvBlock(256, 512)
        self.conv_block5 = PANNsConvBlock(512, 1024)
        self.conv_block6 = PANNsConvBlock(1024, 2048)
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.feature_dim = 2048

        if getattr(configs, "pretrained", True):
            self._load_audioset_weights()

    def _load_audioset_weights(self):
        try:
            ckpt_path = _download_if_missing(self.ZENODO_URL, "Cnn14_16k_mAP=0.438.pth")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = ckpt.get("model", ckpt)
            own = self.state_dict()
            matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
            self.load_state_dict(matched, strict=False)
            print(f"[PANNsCNN14] Loaded {len(matched)}/{len(own)} AudioSet-16k pretrained tensors.")
        except Exception as e:
            print(f"[PANNsCNN14] Warning: Could not load AudioSet checkpoint ({e}). Training from scratch.")

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: [B, 1, 64, T] -> PANNs expects [B, 1, T, 64]
        x = spec.transpose(2, 3)  # [B, 1, T, 64]
        x = x.transpose(1, 3)  # [B, 64, T, 1]
        x = self.bn0(x)
        x = x.transpose(1, 3)  # [B, 1, T, 64]

        x = self.conv_block1(x, pool_size=(2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block5(x, pool_size=(2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block6(x, pool_size=(1, 1))
        x = F.dropout(x, p=0.2, training=self.training)

        x = torch.mean(x, dim=3)  # pool freq -> [B, 2048, T']
        x1, _ = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        x = F.dropout(x, p=0.5, training=self.training)
        return F.relu_(self.fc1(x))


# ==============================================================================
# M6: AST (Gong et al., 2021 — Audio Spectrogram Transformer, ~87M params)
# ==============================================================================
class ASTBackbone(AudioBackbone):
    MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"

    def __init__(self, configs):
        super().__init__("ast")
        from transformers import ASTConfig, ASTModel

        if getattr(configs, "pretrained", True):
            self.encoder = ASTModel.from_pretrained(self.MODEL_ID)
            print(f"[ASTBackbone] Loaded AudioSet pretrained model '{self.MODEL_ID}'.")
        else:
            self.encoder = ASTModel(ASTConfig())
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()
        self.feature_dim = self.encoder.config.hidden_size  # 768

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: [B, 1, 128, 1024] -> AST expects [B, 1024, 128]
        input_values = spec.squeeze(1).transpose(1, 2)
        outputs = self.encoder(input_values=input_values)
        return outputs.pooler_output


# ==============================================================================
# B4: DinoV3 (Vision Transformer baseline — kept ONLY for quantitative comparison)
# ==============================================================================
class DinoV3(AudioBackbone):
    def __init__(self, configs):
        super().__init__("dinov3")
        import timm

        model_name = getattr(configs, "dino_model_name", "vit_small_patch16_dinov3")
        pretrained = getattr(configs, "pretrained", False)
        in_chans = getattr(configs, "input_channels", 1)
        img_size = getattr(configs, "img_size", (128, 256))
        try:
            self.encoder = timm.create_model(
                model_name, pretrained=pretrained, in_chans=in_chans, img_size=img_size, num_classes=0
            )
        except Exception as e:
            print(f"[DinoV3] Warning: {e}. Falling back to 'vit_small_patch16_224'.")
            self.encoder = timm.create_model(
                "vit_small_patch16_224", pretrained=False, in_chans=in_chans, img_size=img_size, num_classes=0
            )
        self.feature_dim = self.encoder.num_features

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        return self.encoder(spec)


# ==============================================================================
# Shared Classification Head
# ==============================================================================
class classifier(nn.Module):
    """Linear classification head mapping latent embedding [B, feature_dim] -> [B, num_classes]."""

    def __init__(self, configs, feature_dim: int = None):
        super().__init__()
        in_dim = feature_dim if feature_dim is not None else getattr(configs, "feature_dim", 384)
        num_classes = getattr(configs, "num_classes", 10)
        self.logits = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits(x)
