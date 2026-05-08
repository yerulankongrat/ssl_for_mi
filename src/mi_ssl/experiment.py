from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import (
    EEGDataset,
    compute_downsample_factor,
    fit_channel_standardizer,
    load_split_rows,
    read_npz_metadata,
    split_summary,
    stratified_label_indices,
)
from .models import EncoderClassifier, MaskedDecoder, build_encoder
from .objectives import AugmentConfig, ContrastiveDataset, MaskedDataset
from .train import DownstreamSettings, PretrainSettings, pretrain_ssl, train_classifier
from .utils import resolve_device, resolve_project_path, save_json, set_seed


@dataclass
class ExperimentConfig:
    data_root: str = "data/openbmi_preprocessed_base"
    split_root: str = "configs/splits"
    output_dir: str = "results/runs/default"
    protocol: str = "inter_subject"
    fold_id: int = 1
    seed: int = 42
    device: str = "auto"
    target_fs: int = 200
    encoder: str = "cnn"
    objective: str = "contrastive"
    embed_dim: int = 128
    batch_size: int = 128
    pretrain_epochs: int = 20
    downstream_epochs: int = 20
    pretrain_lr: float = 1e-3
    downstream_lr: float = 1e-3
    weight_decay: float = 1e-4
    temperature: float = 0.2
    mask_ratio: float = 0.4
    combined_contrastive_weight: float = 0.5
    label_fraction: float = 1.0
    classifier_mode: str = "linear_probe"
    dropout: float = 0.1
    patch_size: int = 25
    transformer_heads: int = 4
    transformer_layers: int = 4
    augment_prob: float = 0.5
    noise_std: float = 0.02
    crop_min_ratio: float = 0.7
    channel_dropout_min: int = 1
    channel_dropout_max: int = 2
    num_workers: int = 0
    pretrain_patience: int = 0
    downstream_patience: int = 0
    checkpoint_path: str | None = None
    skip_pretrain: bool = False
    skip_test: bool = False
    max_train_rows: int | None = None
    max_val_rows: int | None = None
    max_test_rows: int | None = None


def _limit_rows(rows: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    if limit is None or limit <= 0 or limit >= len(rows):
        return rows.reset_index(drop=True)
    idx = stratified_label_indices(rows["label"].to_numpy(), fraction=limit / len(rows), seed=seed)
    if len(idx) > limit:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
        idx = idx[:limit]
    return rows.iloc[idx].reset_index(drop=True)


def make_ssl_loaders(
    base_train: EEGDataset,
    base_val: EEGDataset,
    cfg: ExperimentConfig,
    pin_memory: bool,
) -> tuple[dict[str, DataLoader], dict[str, DataLoader]]:
    augment_cfg = AugmentConfig(
        prob=cfg.augment_prob,
        noise_std=cfg.noise_std,
        crop_min_ratio=cfg.crop_min_ratio,
        channel_dropout_min=cfg.channel_dropout_min,
        channel_dropout_max=cfg.channel_dropout_max,
    )

    train_loaders: dict[str, DataLoader] = {}
    val_loaders: dict[str, DataLoader] = {}

    if cfg.objective in {"contrastive", "combined"}:
        train_loaders["contrastive"] = DataLoader(
            ContrastiveDataset(base_train, augment_cfg),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=pin_memory,
            drop_last=len(base_train) > cfg.batch_size,
        )
        val_loaders["contrastive"] = DataLoader(
            ContrastiveDataset(base_val, augment_cfg),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )

    if cfg.objective in {"masked", "combined"}:
        train_loaders["masked"] = DataLoader(
            MaskedDataset(base_train, cfg.mask_ratio),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=pin_memory,
        )
        val_loaders["masked"] = DataLoader(
            MaskedDataset(base_val, cfg.mask_ratio),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin_memory,
        )

    return train_loaders, val_loaders


def _load_encoder_checkpoint(encoder, checkpoint_path: Path, device: torch.device) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = (
        checkpoint.get("encoder_state_dict")
        or checkpoint.get("encoder")
        or checkpoint.get("model_state_dict")
    )
    if state is None:
        raise ValueError(f"No encoder state found in checkpoint: {checkpoint_path}")
    filtered_state = {k: v for k, v in state.items() if not k.startswith("decoder")}
    encoder.load_state_dict(filtered_state, strict=False)
    return checkpoint


def run_experiment(cfg: ExperimentConfig) -> dict:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    data_root = resolve_project_path(cfg.data_root)
    split_root = resolve_project_path(cfg.split_root)
    output_dir = resolve_project_path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if cfg.objective not in {"contrastive", "masked", "combined"}:
        raise ValueError("--objective must be one of: contrastive, masked, combined")
    if cfg.classifier_mode not in {"linear_probe", "finetune"}:
        raise ValueError("--classifier_mode must be one of: linear_probe, finetune")

    train_rows, val_rows, test_rows = load_split_rows(split_root, cfg.protocol, cfg.fold_id)
    train_rows = _limit_rows(train_rows, cfg.max_train_rows, cfg.seed)
    val_rows = _limit_rows(val_rows, cfg.max_val_rows, cfg.seed + 1)
    test_rows = _limit_rows(test_rows, cfg.max_test_rows, cfg.seed + 2)

    meta = read_npz_metadata(data_root, train_rows)
    base_fs = int(meta["fs"] or cfg.target_fs)
    downsample_factor = compute_downsample_factor(base_fs, cfg.target_fs)
    trial_len = int(meta["trial_len"] // downsample_factor)
    in_channels = int(meta["in_channels"])
    labels = pd.concat([train_rows["label"], val_rows["label"], test_rows["label"]])
    num_classes = int(labels.max()) + 1
    pin_memory = torch.cuda.is_available()

    summary = split_summary(train_rows, val_rows, test_rows)
    save_json(asdict(cfg), output_dir / "config.json")
    save_json(
        {
            "protocol": cfg.protocol,
            "data_root": str(data_root),
            "split_root": str(split_root),
            "base_fs": base_fs,
            "target_fs": cfg.target_fs,
            "downsample_factor": downsample_factor,
            "in_channels": in_channels,
            "trial_len": trial_len,
            "channels": meta["channels"],
            "num_classes": num_classes,
            "split_summary": summary,
        },
        output_dir / "data_summary.json",
    )
    print(f"[Device] using {device.type}")
    print(f"[Data] base_fs={base_fs} target_fs={cfg.target_fs} downsample={downsample_factor} shape=({in_channels},{trial_len})")
    print(f"[Split] {summary}")

    standardizer = fit_channel_standardizer(train_rows, data_root, downsample_factor)
    save_json(standardizer.to_dict(), output_dir / "standardizer.json")

    base_train = EEGDataset(train_rows, data_root, downsample_factor, standardizer)
    base_val = EEGDataset(val_rows, data_root, downsample_factor, standardizer)
    base_test = EEGDataset(test_rows, data_root, downsample_factor, standardizer)

    val_loader = DataLoader(
        base_val,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = None
    if not cfg.skip_test:
        test_loader = DataLoader(
            base_test,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin_memory,
        )

    encoder = build_encoder(
        name=cfg.encoder,
        in_channels=in_channels,
        trial_len=trial_len,
        embed_dim=cfg.embed_dim,
        patch_size=cfg.patch_size,
        transformer_heads=cfg.transformer_heads,
        transformer_layers=cfg.transformer_layers,
        dropout=cfg.dropout,
    ).to(device)
    decoder = None
    if cfg.objective in {"masked", "combined"}:
        decoder = MaskedDecoder(cfg.embed_dim, in_channels, trial_len).to(device)

    pretrain_result: dict
    checkpoint_path = Path(cfg.checkpoint_path).expanduser() if cfg.checkpoint_path else None
    if checkpoint_path is not None and not checkpoint_path.is_absolute():
        checkpoint_path = resolve_project_path(checkpoint_path)

    if cfg.skip_pretrain or cfg.pretrain_epochs == 0:
        if checkpoint_path is not None:
            print(f"[SSL] loading checkpoint={checkpoint_path}")
            _load_encoder_checkpoint(encoder, checkpoint_path, device)
            pretrain_result = {"checkpoint_path": str(checkpoint_path), "skipped": True}
        else:
            print("[SSL] skipped; downstream will use randomly initialized encoder")
            torch.save({"encoder_state_dict": encoder.state_dict(), "epoch": 0}, output_dir / "random_encoder.pt")
            pretrain_result = {"checkpoint_path": str(output_dir / "random_encoder.pt"), "skipped": True}
    else:
        ssl_train_loaders, ssl_val_loaders = make_ssl_loaders(base_train, base_val, cfg, pin_memory)
        pretrain_result = pretrain_ssl(
            encoder=encoder,
            train_loaders=ssl_train_loaders,
            val_loaders=ssl_val_loaders,
            settings=PretrainSettings(
                objective=cfg.objective,
                epochs=cfg.pretrain_epochs,
                lr=cfg.pretrain_lr,
                weight_decay=cfg.weight_decay,
                combined_contrastive_weight=cfg.combined_contrastive_weight,
                patience=cfg.pretrain_patience,
            ),
            device=device,
            output_dir=output_dir,
            decoder=decoder,
            temperature=cfg.temperature,
        )
        _load_encoder_checkpoint(encoder, Path(pretrain_result["checkpoint_path"]), device)

    classifier = EncoderClassifier(
        encoder=encoder,
        num_classes=num_classes,
        freeze_encoder=cfg.classifier_mode == "linear_probe",
    ).to(device)
    downstream_result = train_classifier(
        classifier=classifier,
        train_dataset=base_train,
        val_loader=val_loader,
        test_loader=test_loader,
        batch_size=cfg.batch_size,
        settings=DownstreamSettings(
            epochs=cfg.downstream_epochs,
            lr=cfg.downstream_lr,
            weight_decay=cfg.weight_decay,
            label_fraction=cfg.label_fraction,
            classifier_mode=cfg.classifier_mode,
            patience=cfg.downstream_patience,
            seed=cfg.seed,
        ),
        device=device,
        output_dir=output_dir,
        num_classes=num_classes,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )

    metrics = {
        "status": "ok",
        "protocol": cfg.protocol,
        "encoder": cfg.encoder,
        "objective": cfg.objective,
        "seed": cfg.seed,
        "embed_dim": cfg.embed_dim,
        "batch_size": cfg.batch_size,
        "pretrain_lr": cfg.pretrain_lr,
        "downstream_lr": cfg.downstream_lr,
        "weight_decay": cfg.weight_decay,
        "temperature": cfg.temperature,
        "mask_ratio": cfg.mask_ratio,
        "label_fraction": cfg.label_fraction,
        "classifier_mode": cfg.classifier_mode,
        "pretrain": pretrain_result,
        "downstream": downstream_result,
        "selection_metric": "downstream.val.balanced_accuracy",
        "output_dir": str(output_dir),
    }
    save_json(metrics, output_dir / "metrics.json")
    return metrics
