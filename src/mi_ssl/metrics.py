from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader


def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits_all: list[np.ndarray] = []
    pred_all: list[np.ndarray] = []
    true_all: list[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            logits_all.append(logits.detach().cpu().numpy())
            pred_all.append(pred.detach().cpu().numpy())
            true_all.append(y.numpy())
    return (
        np.concatenate(pred_all),
        np.concatenate(true_all),
        np.concatenate(logits_all),
    )


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    labels = list(range(num_classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    for idx, label in enumerate(labels):
        metrics[f"class_{label}_precision"] = float(precision[idx])
        metrics[f"class_{label}_recall"] = float(recall[idx])
        metrics[f"class_{label}_f1"] = float(f1[idx])
        metrics[f"class_{label}_support"] = int(support[idx])
    return metrics
