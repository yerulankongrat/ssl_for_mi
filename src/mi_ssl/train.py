from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .data import EEGDataset, stratified_label_indices
from .metrics import classification_metrics, predict
from .models import BaseEncoder, EncoderClassifier, MaskedDecoder
from .objectives import NTXentLoss, masked_reconstruction_loss
from .utils import save_json


@dataclass
class PretrainSettings:
    objective: str
    epochs: int
    lr: float
    weight_decay: float
    combined_contrastive_weight: float
    patience: int


@dataclass
class DownstreamSettings:
    epochs: int
    lr: float
    weight_decay: float
    label_fraction: float
    classifier_mode: str
    patience: int
    seed: int


def _mean_loss(total: float, n_steps: int) -> float:
    return float(total / max(1, n_steps))


def _move_masked_batch(batch, device: torch.device):
    masked_x, original_x, mask = batch
    return masked_x.to(device), original_x.to(device), mask.to(device)


def _pretrain_contrastive_epoch(
    encoder: BaseEncoder,
    loader: DataLoader,
    loss_fn: NTXentLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    desc: str,
) -> float:
    train = optimizer is not None
    encoder.train(mode=train)
    total = 0.0
    n_steps = 0
    for view1, view2 in tqdm(loader, desc=desc, leave=False):
        view1 = view1.to(device)
        view2 = view2.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            loss = loss_fn(encoder(view1), encoder(view2))
            if train:
                loss.backward()
                optimizer.step()
        total += float(loss.item())
        n_steps += 1
    return _mean_loss(total, n_steps)


def _pretrain_masked_epoch(
    encoder: BaseEncoder,
    decoder: MaskedDecoder,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    desc: str,
) -> float:
    train = optimizer is not None
    encoder.train(mode=train)
    decoder.train(mode=train)
    total = 0.0
    n_steps = 0
    for batch in tqdm(loader, desc=desc, leave=False):
        masked_x, original_x, mask = _move_masked_batch(batch, device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            pred = decoder(encoder(masked_x))
            loss = masked_reconstruction_loss(pred, original_x, mask)
            if train:
                loss.backward()
                optimizer.step()
        total += float(loss.item())
        n_steps += 1
    return _mean_loss(total, n_steps)


def _pretrain_combined_epoch(
    encoder: BaseEncoder,
    decoder: MaskedDecoder,
    contrastive_loader: DataLoader,
    masked_loader: DataLoader,
    contrastive_loss: NTXentLoss,
    combined_weight: float,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    desc: str,
) -> float:
    train = optimizer is not None
    encoder.train(mode=train)
    decoder.train(mode=train)
    total = 0.0
    n_steps = max(len(contrastive_loader), len(masked_loader))
    c_iter = cycle(contrastive_loader)
    m_iter = cycle(masked_loader)

    for _ in tqdm(range(n_steps), desc=desc, leave=False):
        view1, view2 = next(c_iter)
        masked_batch = next(m_iter)
        view1 = view1.to(device)
        view2 = view2.to(device)
        masked_x, original_x, mask = _move_masked_batch(masked_batch, device)

        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            c_loss = contrastive_loss(encoder(view1), encoder(view2))
            pred = decoder(encoder(masked_x))
            m_loss = masked_reconstruction_loss(pred, original_x, mask)
            loss = combined_weight * c_loss + (1.0 - combined_weight) * m_loss
            if train:
                loss.backward()
                optimizer.step()
        total += float(loss.item())
    return _mean_loss(total, n_steps)


def pretrain_ssl(
    encoder: BaseEncoder,
    train_loaders: dict[str, DataLoader],
    val_loaders: dict[str, DataLoader],
    settings: PretrainSettings,
    device: torch.device,
    output_dir: Path,
    decoder: MaskedDecoder | None = None,
    temperature: float = 0.2,
) -> dict:
    """Pretrain using only SSL losses; checkpoint selection never touches labels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_ssl_encoder.pt"
    last_path = output_dir / "last_ssl_encoder.pt"
    history: list[dict] = []

    params = list(encoder.parameters())
    if decoder is not None:
        params += list(decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=settings.lr, weight_decay=settings.weight_decay)
    contrastive_loss = NTXentLoss(temperature=temperature)

    best_val_loss = float("inf")
    best_epoch = -1
    stale_epochs = 0

    for epoch in range(1, settings.epochs + 1):
        if settings.objective == "contrastive":
            train_loss = _pretrain_contrastive_epoch(
                encoder,
                train_loaders["contrastive"],
                contrastive_loss,
                device,
                optimizer,
                desc=f"SSL train {epoch}/{settings.epochs}",
            )
            val_loss = _pretrain_contrastive_epoch(
                encoder,
                val_loaders["contrastive"],
                contrastive_loss,
                device,
                optimizer=None,
                desc=f"SSL val {epoch}/{settings.epochs}",
            )
        elif settings.objective == "masked":
            if decoder is None:
                raise ValueError("Masked pretraining requires a decoder")
            train_loss = _pretrain_masked_epoch(
                encoder,
                decoder,
                train_loaders["masked"],
                device,
                optimizer,
                desc=f"SSL train {epoch}/{settings.epochs}",
            )
            val_loss = _pretrain_masked_epoch(
                encoder,
                decoder,
                val_loaders["masked"],
                device,
                optimizer=None,
                desc=f"SSL val {epoch}/{settings.epochs}",
            )
        elif settings.objective == "combined":
            if decoder is None:
                raise ValueError("Combined pretraining requires a decoder")
            train_loss = _pretrain_combined_epoch(
                encoder,
                decoder,
                train_loaders["contrastive"],
                train_loaders["masked"],
                contrastive_loss,
                settings.combined_contrastive_weight,
                device,
                optimizer,
                desc=f"SSL train {epoch}/{settings.epochs}",
            )
            val_loss = _pretrain_combined_epoch(
                encoder,
                decoder,
                val_loaders["contrastive"],
                val_loaders["masked"],
                contrastive_loss,
                settings.combined_contrastive_weight,
                device,
                optimizer=None,
                desc=f"SSL val {epoch}/{settings.epochs}",
            )
        else:
            raise ValueError("objective must be one of: contrastive, masked, combined")

        row = {"epoch": epoch, "train_ssl_loss": train_loss, "val_ssl_loss": val_loss}
        history.append(row)
        print(
            f"[SSL] epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}"
        )

        save_obj = {
            "encoder_state_dict": encoder.state_dict(),
            "decoder_state_dict": decoder.state_dict() if decoder is not None else None,
            "settings": asdict(settings),
            "epoch": epoch,
            "train_ssl_loss": train_loss,
            "val_ssl_loss": val_loss,
        }
        torch.save(save_obj, last_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save(save_obj, checkpoint_path)
        else:
            stale_epochs += 1

        if settings.patience > 0 and stale_epochs >= settings.patience:
            print(f"[SSL] early stopping after {stale_epochs} stale epochs")
            break

    save_json(history, output_dir / "pretrain_history.json")
    print(
        f"[SSL] best_epoch={best_epoch:03d} best_val_ssl_loss={best_val_loss:.6f} "
        f"checkpoint={checkpoint_path}"
    )
    return {
        "checkpoint_path": str(checkpoint_path),
        "last_checkpoint_path": str(last_path),
        "best_epoch": best_epoch,
        "best_val_ssl_loss": best_val_loss,
        "history": history,
    }


def make_label_fraction_loader(
    dataset: EEGDataset,
    batch_size: int,
    fraction: float,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    labels = dataset.rows["label"].to_numpy()
    indices = stratified_label_indices(labels, fraction=fraction, seed=seed)
    subset = Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def train_classifier(
    classifier: EncoderClassifier,
    train_dataset: EEGDataset,
    val_loader: DataLoader,
    test_loader: DataLoader | None,
    batch_size: int,
    settings: DownstreamSettings,
    device: torch.device,
    output_dir: Path,
    num_classes: int,
    num_workers: int,
    pin_memory: bool,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_loader = make_label_fraction_loader(
        train_dataset,
        batch_size=batch_size,
        fraction=settings.label_fraction,
        seed=settings.seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if settings.classifier_mode == "linear_probe":
        trainable = classifier.head.parameters()
    elif settings.classifier_mode == "finetune":
        trainable = (p for p in classifier.parameters() if p.requires_grad)
    else:
        raise ValueError("classifier_mode must be one of: linear_probe, finetune")

    optimizer = torch.optim.AdamW(trainable, lr=settings.lr, weight_decay=settings.weight_decay)
    criterion = nn.CrossEntropyLoss()
    checkpoint_path = output_dir / "best_downstream.pt"
    history: list[dict] = []
    best_val_bacc = -float("inf")
    best_epoch = -1
    stale_epochs = 0

    for epoch in range(1, settings.epochs + 1):
        classifier.train()
        total_loss = 0.0
        n_steps = 0
        for x, y in tqdm(train_loader, desc=f"Downstream train {epoch}/{settings.epochs}", leave=False):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = classifier(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_steps += 1

        val_pred, val_true, _ = predict(classifier, val_loader, device)
        val_metrics = classification_metrics(val_true, val_pred, num_classes=num_classes)
        train_loss = _mean_loss(total_loss, n_steps)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
            "val_cohen_kappa": val_metrics["cohen_kappa"],
        }
        history.append(row)
        print(
            f"[Downstream] epoch={epoch:03d} loss={train_loss:.6f} "
            f"val_bacc={row['val_balanced_accuracy']:.4f} val_f1_macro={row['val_f1_macro']:.4f}"
        )

        if row["val_balanced_accuracy"] > best_val_bacc:
            best_val_bacc = row["val_balanced_accuracy"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": classifier.state_dict(),
                    "settings": asdict(settings),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1

        if settings.patience > 0 and stale_epochs >= settings.patience:
            print(f"[Downstream] early stopping after {stale_epochs} stale epochs")
            break

    best = torch.load(checkpoint_path, map_location=device)
    classifier.load_state_dict(best["model_state_dict"])
    save_json(history, output_dir / "downstream_history.json")

    val_pred, val_true, val_logits = predict(classifier, val_loader, device)
    final_val_metrics = classification_metrics(val_true, val_pred, num_classes=num_classes)
    result = {
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": best_val_bacc,
        "val": final_val_metrics,
        "checkpoint_path": str(checkpoint_path),
        "history": history,
        "labeled_train_examples": int(len(train_loader.dataset)),
    }

    save_json(
        {"predictions": val_pred, "true_labels": val_true, "logits": val_logits},
        output_dir / "val_predictions.json",
    )

    if test_loader is not None:
        test_pred, test_true, test_logits = predict(classifier, test_loader, device)
        result["test"] = classification_metrics(test_true, test_pred, num_classes=num_classes)
        save_json(
            {"predictions": test_pred, "true_labels": test_true, "logits": test_logits},
            output_dir / "test_predictions.json",
        )
        print(
            f"[Downstream] best_epoch={best_epoch:03d} "
            f"val_bacc={result['val']['balanced_accuracy']:.4f} "
            f"test_bacc={result['test']['balanced_accuracy']:.4f}"
        )
    else:
        print(
            f"[Downstream] best_epoch={best_epoch:03d} "
            f"val_bacc={result['val']['balanced_accuracy']:.4f} test=skipped"
        )

    return result
