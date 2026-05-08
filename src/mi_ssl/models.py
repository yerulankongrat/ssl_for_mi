from __future__ import annotations

import torch
import torch.nn as nn


class BaseEncoder(nn.Module):
    embed_dim: int

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class CNNEncoder(BaseEncoder):
    def __init__(self, in_channels: int, embed_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout),
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pool(self.features(x)))


class TransformerEncoder(BaseEncoder):
    def __init__(
        self,
        in_channels: int,
        trial_len: int,
        embed_dim: int,
        patch_size: int = 25,
        num_heads: int = 4,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if trial_len % patch_size != 0:
            raise ValueError(f"trial_len ({trial_len}) must be divisible by patch_size ({patch_size})")
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")

        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.num_patches = trial_len // patch_size
        patch_dim = in_channels * patch_size

        self.patch_embed = nn.Linear(patch_dim, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.input_norm = nn.LayerNorm(embed_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        if t != self.num_patches * self.patch_size:
            raise ValueError(
                f"Expected trial_len={self.num_patches * self.patch_size}, got {t}"
            )
        patches = x.view(b, c, self.num_patches, self.patch_size).permute(0, 2, 1, 3)
        patches = patches.reshape(b, self.num_patches, c * self.patch_size)
        tokens = self.patch_embed(patches)
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = self.input_norm(tokens + self.pos_embed)
        h = self.blocks(tokens)
        return self.out_norm(h[:, 0])


class MaskedDecoder(nn.Module):
    def __init__(self, embed_dim: int, out_channels: int, trial_len: int) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.trial_len = trial_len
        out_dim = out_channels * trial_len
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).view(z.size(0), self.out_channels, self.trial_len)


class EncoderClassifier(nn.Module):
    def __init__(self, encoder: BaseEncoder, num_classes: int, freeze_encoder: bool) -> None:
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        self.head = nn.Linear(encoder.embed_dim, num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            self.encoder.eval()
            with torch.no_grad():
                z = self.encoder(x)
        else:
            z = self.encoder(x)
        return self.head(z)


def build_encoder(
    name: str,
    in_channels: int,
    trial_len: int,
    embed_dim: int,
    patch_size: int,
    transformer_heads: int,
    transformer_layers: int,
    dropout: float,
) -> BaseEncoder:
    if name == "cnn":
        return CNNEncoder(in_channels=in_channels, embed_dim=embed_dim, dropout=dropout)
    if name == "transformer":
        return TransformerEncoder(
            in_channels=in_channels,
            trial_len=trial_len,
            embed_dim=embed_dim,
            patch_size=patch_size,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            dropout=dropout,
        )
    raise ValueError("--encoder must be one of: cnn, transformer")
