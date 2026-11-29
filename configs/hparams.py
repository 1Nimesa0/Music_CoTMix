def get_hparams_class(dataset_name):
    """Return the hyperparameters class with the given name."""
    if dataset_name not in globals():
        raise NotImplementedError(f"Dataset not found: {dataset_name}")
    return globals()[dataset_name]


BACKBONE_HPARAMS = {
    "audiocnn": {"learning_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 32, "num_epochs": 30},
    "cnn": {"learning_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 32, "num_epochs": 30},
    "crnn": {"learning_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 32, "num_epochs": 30},
    "shortchunkresnet": {"learning_rate": 5e-4, "weight_decay": 1e-4, "batch_size": 16, "num_epochs": 30},
    "resnet": {"learning_rate": 5e-4, "weight_decay": 1e-4, "batch_size": 16, "num_epochs": 30},
    "efficientat": {"learning_rate": 3e-4, "weight_decay": 1e-2, "batch_size": 16, "num_epochs": 25},
    "mobilenetv3": {"learning_rate": 3e-4, "weight_decay": 1e-2, "batch_size": 16, "num_epochs": 25},
    "panns": {"learning_rate": 1e-4, "weight_decay": 1e-4, "batch_size": 16, "num_epochs": 15},
    "cnn14": {"learning_rate": 1e-4, "weight_decay": 1e-4, "batch_size": 16, "num_epochs": 15},
    "pannscnn14": {"learning_rate": 1e-4, "weight_decay": 1e-4, "batch_size": 16, "num_epochs": 15},
    "ast": {"learning_rate": 3e-5, "weight_decay": 1e-2, "batch_size": 8, "num_epochs": 12},
    "astbackbone": {"learning_rate": 3e-5, "weight_decay": 1e-2, "batch_size": 8, "num_epochs": 12},
    "dinov3": {"learning_rate": 5e-5, "weight_decay": 1e-2, "batch_size": 16, "num_epochs": 20},
}


def get_backbone_hparams(backbone_name: str) -> dict:
    return dict(BACKBONE_HPARAMS.get(backbone_name.strip().lower(), {}))


class MusicGenre(object):
    """Hyperparameters for Cross-Environment Music Genre Adaptation."""

    def __init__(self):
        super().__init__()
        self.train_params = {
            "num_epochs": 30,
            "batch_size": 16,
            "weight_decay": 1e-2,
        }
        self.alg_hparams = {
            "CoTMix": {
                "learning_rate": 5e-5,
                "weight_decay": 1e-2,
                "mix_ratio": 0.80,
                "temporal_shift": 16,
                "src_cls_weight": 1.0,
                "src_supCon_weight": 0.15,
                "trg_cont_weight": 0.15,
                "trg_entropy_weight": 0.05,
                "entropy_threshold": 0.60,
                "batch_size": 16,
            }
        }


class HAR(object):
    def __init__(self):
        super().__init__()
        self.train_params = {"num_epochs": 40, "batch_size": 32, "weight_decay": 1e-4}
        self.alg_hparams = {
            "CoTMix": {
                "learning_rate": 0.001, "mix_ratio": 0.9, "temporal_shift": 14,
                "src_cls_weight": 0.78, "src_supCon_weight": 0.1, "trg_cont_weight": 0.1, "trg_entropy_weight": 0.05,
            }
        }


class EEG(object):
    def __init__(self):
        super().__init__()
        self.train_params = {"num_epochs": 40, "batch_size": 128, "weight_decay": 1e-4}
        self.alg_hparams = {
            "CoTMix": {
                "learning_rate": 0.001, "mix_ratio": 0.79, "temporal_shift": 300,
                "src_cls_weight": 0.96, "src_supCon_weight": 0.1, "trg_cont_weight": 0.1, "trg_entropy_weight": 0.05,
            }
        }


class WISDM(object):
    def __init__(self):
        super().__init__()
        self.train_params = {"num_epochs": 40, "batch_size": 32, "weight_decay": 1e-4}
        self.alg_hparams = {
            "CoTMix": {
                "learning_rate": 0.001, "mix_ratio": 0.72, "temporal_shift": 14,
                "src_cls_weight": 0.98, "src_supCon_weight": 0.1, "trg_cont_weight": 0.1, "trg_entropy_weight": 0.05,
            }
        }


class HHAR(object):
    def __init__(self):
        super().__init__()
        self.train_params = {"num_epochs": 40, "batch_size": 32, "weight_decay": 1e-4}
        self.alg_hparams = {
            "CoTMix": {
                "learning_rate": 0.001, "mix_ratio": 0.52, "temporal_shift": 14,
                "src_cls_weight": 0.8, "src_supCon_weight": 0.1, "trg_cont_weight": 0.1, "trg_entropy_weight": 0.05,
            }
        }
