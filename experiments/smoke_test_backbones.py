"""Smoke test all 7 backbones (1 CoTMix GPU step each) to verify shapes, pretrained weights, and VRAM."""
import time
import torch
from algorithms import CoTMix
from configs.data_model_configs import MusicGenre
from configs.hparams import get_backbone_hparams
from models.models import get_backbone_class

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
cfg = MusicGenre()
cfg.pretrained = True

for name in ["AudioCNN", "CRNN", "ShortChunkResNet", "EfficientAT", "PANNsCNN14", "ASTBackbone", "DinoV3"]:
    hp = {
        "mix_ratio": 0.8,
        "temporal_shift": 16,
        "src_cls_weight": 1.0,
        "src_supCon_weight": 0.15,
        "trg_cont_weight": 0.15,
        "trg_entropy_weight": 0.05,
        "entropy_threshold": 0.6,
        "use_amp": True,
        **get_backbone_hparams(name),
    }
    bs = hp["batch_size"]
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(0)
    t0 = time.time()
    alg = CoTMix(get_backbone_class(name), cfg, hp, dev).to(dev)
    x1 = torch.randn(bs, 131072, device=dev)
    y1 = torch.randint(0, 10, (bs,), device=dev)
    x2 = torch.randn(bs, 131072, device=dev)
    out = alg.update(x1, y1, x2)
    dt = time.time() - t0
    vram = torch.cuda.max_memory_allocated(0) / (1024 * 1024) if torch.cuda.is_available() else 0.0
    n_p = sum(p.numel() for p in alg.network.parameters())
    print(f"[OK] {name:16s} | params={n_p:>10,} | bs={bs:2d} | 1-step={dt:.2f}s | peak_vram={vram:.0f}MB | loss={out['Total_loss']:.3f}")
    del alg, x1, y1, x2
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
