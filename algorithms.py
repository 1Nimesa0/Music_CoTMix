import torch
import torch.nn as nn

from models.loss import (
    ConditionalEntropyLoss,
    ConfidenceGatedEntropyLoss,
    NTXentLoss,
    SupConLoss,
)
from models.models import classifier


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError(f"Algorithm not found: {algorithm_name}")
    return globals()[algorithm_name]


def _hp(hparams, key, default):
    if isinstance(hparams, dict):
        return hparams.get(key, default)
    val = getattr(hparams, key, None)
    return default if val is None else val


class Algorithm(nn.Module):
    """Base class for domain adaptation algorithms."""

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.cross_entropy = nn.CrossEntropyLoss()

    def update(self, *args, **kwargs):
        raise NotImplementedError


class CoTMix(Algorithm):
    """
    Contrastive Domain Adaptation via Spectrogram-Aware 2D Temporal Mixup (CoTMix).

    Supports:
      - Full CoTMix adaptation (default)
      - Source-only baseline (`no_adapt=True`)
      - Target-supervised upper bound (`target_supervised=True`)
      - Ablation switches: `disable_gating`, `drop_loss` in {supcon, ntxent, entropy},
        `mix_axis` in {time, freq}, `mix_ratio`, `temporal_shift`
      - Automatic Mixed Precision (AMP fp16) on CUDA for large backbones (CNN14, AST)
    """

    def __init__(self, backbone_fe, configs, hparams, device):
        super().__init__(configs)

        self.feature_extractor = backbone_fe(configs)
        feat_dim = getattr(self.feature_extractor, "feature_dim", getattr(configs, "feature_dim", 384))
        self.classifier = classifier(configs, feature_dim=feat_dim)
        self.network = nn.Sequential(self.feature_extractor, self.classifier)
        self.device = device
        self.hparams = hparams

        weight_decay = float(_hp(hparams, "weight_decay", 1e-2))
        lr = float(_hp(hparams, "learning_rate", 5e-5))
        self.optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        batch_size = int(_hp(hparams, "batch_size", 16))
        self.contrastive_loss = NTXentLoss(
            device, batch_size=batch_size, temperature=0.2, use_cosine_similarity=True
        )

        self.disable_gating = bool(_hp(hparams, "disable_gating", False))
        entropy_threshold = float(_hp(hparams, "entropy_threshold", 0.60))
        if self.disable_gating:
            self.entropy_loss = ConditionalEntropyLoss()
        else:
            self.entropy_loss = ConfidenceGatedEntropyLoss(threshold=entropy_threshold)

        self.sup_contrastive_loss = SupConLoss(device, temperature=0.2)
        self.no_adapt = bool(_hp(hparams, "no_adapt", False))
        self.target_supervised = bool(_hp(hparams, "target_supervised", False))
        self.drop_loss = str(_hp(hparams, "drop_loss", "none")).lower()
        self.mix_axis = str(_hp(hparams, "mix_axis", "time")).lower()
        self.use_amp = bool(_hp(hparams, "use_amp", True)) and ("cuda" in str(device))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _extract_spec(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.feature_extractor, "extract_spectrogram"):
            return self.feature_extractor.extract_spectrogram(x)
        return x

    def _encode(self, spec: torch.Tensor) -> torch.Tensor:
        if hasattr(self.feature_extractor, "encode"):
            return self.feature_extractor.encode(spec)
        return self.feature_extractor(spec)

    def update(self, src_x, src_y, trg_x, trg_y=None):
        self.optimizer.zero_grad(set_to_none=True)

        # Target-supervised upper bound (trains directly on labeled target noisy audio)
        if self.target_supervised:
            assert trg_y is not None, "target_supervised=True requires trg_y labels"
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                trg_spec = self._extract_spec(trg_x)
                trg_feat = self._encode(trg_spec)
                trg_logits = self.classifier(trg_feat)
                loss = self.cross_entropy(trg_logits, trg_y)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            return {"Total_loss": float(loss.item()), "trg_cls_loss": float(loss.item())}

        # Source-only baseline (clean studio audio only, no domain adaptation)
        if self.no_adapt:
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                src_spec = self._extract_spec(src_x)
                src_feat = self._encode(src_spec)
                src_logits = self.classifier(src_feat)
                loss = self.cross_entropy(src_logits, src_y)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            return {"Total_loss": float(loss.item()), "src_cls_loss": float(loss.item())}

        # Full CoTMix (with optional ablation switches)
        mix_ratio = float(_hp(self.hparams, "mix_ratio", 0.80))
        temporal_shift = int(_hp(self.hparams, "temporal_shift", 16))
        h = max(1, temporal_shift // 2)
        roll_dim = -1 if self.mix_axis == "time" else -2

        with torch.amp.autocast("cuda", enabled=self.use_amp):
            # 1. Extract spectrograms via backbone's native frontend
            src_spec = self._extract_spec(src_x)
            trg_spec = self._extract_spec(trg_x)

            # 2. 2D Spectrogram Temporal Mixup along time axis (dim=-1)
            src_shifted = torch.mean(
                torch.stack([torch.roll(trg_spec, -i, dims=roll_dim) for i in range(-h, h)], dim=0),
                dim=0,
            )
            trg_shifted = torch.mean(
                torch.stack([torch.roll(src_spec, -i, dims=roll_dim) for i in range(-h, h)], dim=0),
                dim=0,
            )
            src_dominant = mix_ratio * src_spec + (1.0 - mix_ratio) * src_shifted
            trg_dominant = mix_ratio * trg_spec + (1.0 - mix_ratio) * trg_shifted

            # 3. Forward passes through encoder + classifier
            src_orig_logits = self.classifier(self._encode(src_spec))
            trg_orig_logits = self.classifier(self._encode(trg_spec))

            src_cls_weight = float(_hp(self.hparams, "src_cls_weight", 1.0))
            trg_entropy_weight = 0.0 if self.drop_loss == "entropy" else float(_hp(self.hparams, "trg_entropy_weight", 0.05))
            src_supCon_weight = 0.0 if self.drop_loss == "supcon" else float(_hp(self.hparams, "src_supCon_weight", 0.15))
            trg_cont_weight = 0.0 if self.drop_loss == "ntxent" else float(_hp(self.hparams, "trg_cont_weight", 0.15))

            src_cls_loss = self.cross_entropy(src_orig_logits.float(), src_y)
            loss = src_cls_loss * src_cls_weight

            if trg_entropy_weight > 0:
                trg_entropy_loss = self.entropy_loss(trg_orig_logits.float())
                loss = loss + trg_entropy_loss * trg_entropy_weight
            else:
                trg_entropy_loss = torch.tensor(0.0, device=self.device)

            if src_supCon_weight > 0:
                src_dominant_logits = self.classifier(self._encode(src_dominant))
                src_concat = torch.cat([src_orig_logits.float().unsqueeze(1), src_dominant_logits.float().unsqueeze(1)], dim=1)
                src_supcon_loss = self.sup_contrastive_loss(src_concat, src_y)
                loss = loss + src_supcon_loss * src_supCon_weight
            else:
                src_supcon_loss = torch.tensor(0.0, device=self.device)

            if trg_cont_weight > 0:
                trg_dominant_logits = self.classifier(self._encode(trg_dominant))
                trg_con_loss = self.contrastive_loss(trg_orig_logits.float(), trg_dominant_logits.float())
                loss = loss + trg_con_loss * trg_cont_weight
            else:
                trg_con_loss = torch.tensor(0.0, device=self.device)

        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=5.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return {
            "Total_loss": float(loss.item()),
            "src_cls_loss": float(src_cls_loss.item()),
            "trg_entropy_loss": float(trg_entropy_loss.item()),
            "src_supcon_loss": float(src_supcon_loss.item()),
            "trg_con_loss": float(trg_con_loss.item()),
        }
