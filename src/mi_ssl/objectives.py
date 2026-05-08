from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from .data import EEGDataset


@dataclass
class AugmentConfig:
    prob: float = 0.5
    noise_std: float = 0.02
    crop_min_ratio: float = 0.7
    channel_dropout_min: int = 1
    channel_dropout_max: int = 2


def augment_trial(x: torch.Tensor, cfg: AugmentConfig) -> torch.Tensor:
    out = x.clone()
    channels, time = out.shape

    if torch.rand(()) < cfg.prob:
        out = out + torch.randn_like(out) * cfg.noise_std

    if torch.rand(()) < cfg.prob:
        crop_ratio = torch.empty(()).uniform_(cfg.crop_min_ratio, 1.0).item()
        crop_len = max(1, min(time, int(round(crop_ratio * time))))
        start = int(torch.randint(0, time - crop_len + 1, ()).item())
        crop = out[:, start : start + crop_len]
        padded = torch.zeros_like(out)
        pad_start = int(torch.randint(0, time - crop_len + 1, ()).item())
        padded[:, pad_start : pad_start + crop_len] = crop
        out = padded

    if torch.rand(()) < cfg.prob:
        low = max(0, min(cfg.channel_dropout_min, channels))
        high = max(low, min(cfg.channel_dropout_max, channels))
        if high > 0:
            n_drop = int(torch.randint(low, high + 1, ()).item())
            if n_drop > 0:
                drop_idx = torch.randperm(channels)[:n_drop]
                out[drop_idx] = 0.0

    return out


class ContrastiveDataset(Dataset):
    def __init__(self, base: EEGDataset, augment_config: AugmentConfig) -> None:
        self.base = base
        self.augment_config = augment_config

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        x, _ = self.base[idx]
        return augment_trial(x, self.augment_config), augment_trial(x, self.augment_config)


class MaskedDataset(Dataset):
    def __init__(self, base: EEGDataset, mask_ratio: float) -> None:
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("mask_ratio must be in (0, 1)")
        self.base = base
        self.mask_ratio = mask_ratio

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        x, _ = self.base[idx]
        mask = torch.rand_like(x) < self.mask_ratio
        masked = x.clone()
        masked[mask] = 0.0
        return masked, x, mask


class NTXentLoss(nn.Module):
    def __init__(self, temperature: float) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        if z1.shape != z2.shape:
            raise ValueError("Contrastive views must produce same-shaped embeddings")
        batch = z1.size(0)
        if batch < 2:
            raise ValueError("Contrastive loss needs batch size >= 2")
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        z = torch.cat([z1, z2], dim=0)
        logits = z @ z.T / self.temperature
        logits = logits.masked_fill(
            torch.eye(2 * batch, dtype=torch.bool, device=logits.device), -1e9
        )
        targets = torch.cat(
            [
                torch.arange(batch, 2 * batch, device=z.device),
                torch.arange(0, batch, device=z.device),
            ]
        )
        return F.cross_entropy(logits, targets)


def masked_reconstruction_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"pred shape {pred.shape} does not match target shape {target.shape}")
    selected = mask.bool()
    if not selected.any():
        return F.mse_loss(pred, target)
    return F.mse_loss(pred[selected], target[selected])
