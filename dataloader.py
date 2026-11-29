import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class Load_Dataset(Dataset):
    """
    Unified Dataset wrapper for CoTMix.
    Supports:
      - Lossless int16 mono waveforms [N, L] -> converted on-the-fly to float32 in [-1, 1]
      - Float32 waveforms [N, L] or [N, 1, L]
      - Legacy 4D Mel-Spectrograms [N, C, F, T] and 3D Sensor Series [N, C, L]
    """

    def __init__(self, dataset):
        super().__init__()
        X = dataset["samples"]
        y = dataset["labels"]

        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(y).long()
        if not torch.is_tensor(X):
            X = torch.tensor(X)
        if not torch.is_tensor(y):
            y = torch.tensor(y, dtype=torch.long)
        else:
            y = y.long()

        self.is_int16_waveform = (X.dtype == torch.int16)
        if not self.is_int16_waveform:
            X = X.float()
            if len(X.shape) == 3 and X.shape.index(min(X.shape)) != 1:
                X = X.permute(0, 2, 1)

        self.x_data = X
        self.y_data = y
        self.track_ids = dataset.get("track_ids", None)
        self.len = X.shape[0]

    def __getitem__(self, index):
        x = self.x_data[index]
        if self.is_int16_waveform:
            x = x.float() * (1.0 / 32767.0)
        return x, int(self.y_data[index])

    def __len__(self):
        return self.len


def load_pt_loader(pt_path: str, batch_size: int = 16, shuffle: bool = False, drop_last: bool = False):
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"Dataset file not found: '{pt_path}'")
    data = torch.load(pt_path, weights_only=False)
    ds = Load_Dataset(data)
    return DataLoader(
        dataset=ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last if len(ds) >= batch_size else False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def data_generator(data_path, domain_id, dataset_configs, hparams):
    """
    Loads train, validation (if present), and test DataLoaders for a domain.
    Returns (train_loader, test_loader) for backward compatibility;
    use `load_pt_loader` directly for val / SNR / ESC-50 splits.
    """
    train_path = os.path.join(data_path, f"train_{domain_id}.pt")
    test_path = os.path.join(data_path, f"test_{domain_id}.pt")
    batch_size = hparams.get("batch_size", 16) if isinstance(hparams, dict) else getattr(hparams, "batch_size", 16)

    train_loader = load_pt_loader(train_path, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = load_pt_loader(test_path, batch_size=batch_size, shuffle=False, drop_last=False)
    return train_loader, test_loader
