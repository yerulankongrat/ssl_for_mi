from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


REQUIRED_SPLIT_COLUMNS = {
    "file_stem",
    "subject",
    "session",
    "split_in_file",
    "trial_in_file",
    "label",
    "npz_path",
}


def normalize_npz_path(value: str | Path) -> str:
    return str(value).replace("\\", "/")


def resolve_npz_path(npz_root: Path, value: str | Path) -> Path:
    normalized = normalize_npz_path(value)
    rel = Path(normalized)

    candidates = [
        npz_root / rel.name,
        npz_root.parent / rel,
        rel,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not resolve NPZ path from metadata value: {value}")


def validate_split_frame(rows: pd.DataFrame, name: str) -> None:
    missing = REQUIRED_SPLIT_COLUMNS - set(rows.columns)
    if missing:
        raise ValueError(f"{name} split is missing columns: {sorted(missing)}")
    if rows.empty:
        raise ValueError(f"{name} split is empty")


def load_split_rows(split_root: Path, protocol: str, fold_id: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train/val/test CSVs for a protocol.

    The new inter-session protocol uses splits/inter_session/{train,val,test}.csv.
    A fallback for the older fold_XX layout is kept so legacy folders still run.
    """
    split_root = Path(split_root)
    if protocol == "inter_subject":
        base = split_root / "inter_subject"
        paths = (base / "train.csv", base / "val.csv", base / "test.csv")
    elif protocol == "inter_session":
        base = split_root / "inter_session"
        direct = (base / "train.csv", base / "val.csv", base / "test.csv")
        if all(path.exists() for path in direct):
            paths = direct
        else:
            fold_base = base / f"fold_{fold_id:02d}"
            paths = (fold_base / "train.csv", fold_base / "val.csv", base / "test.csv")
    else:
        raise ValueError("--protocol must be one of: inter_subject, inter_session")

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing split CSV: {path}")

    train_rows, val_rows, test_rows = (pd.read_csv(path) for path in paths)
    validate_split_frame(train_rows, "train")
    validate_split_frame(val_rows, "val")
    validate_split_frame(test_rows, "test")
    return train_rows, val_rows, test_rows


def read_npz_metadata(npz_root: Path, rows: pd.DataFrame) -> dict:
    first_path = resolve_npz_path(npz_root, rows.iloc[0]["npz_path"])
    with np.load(first_path, allow_pickle=True) as data:
        x = data["X_train"]
        fs = int(np.asarray(data["fs"]).item()) if "fs" in data.files else None
        channels = [str(v) for v in data["channels"].tolist()] if "channels" in data.files else None
    return {
        "in_channels": int(x.shape[1]),
        "trial_len": int(x.shape[2]),
        "fs": fs,
        "channels": channels,
    }


def compute_downsample_factor(base_fs: int, target_fs: int) -> int:
    if base_fs <= 0 or target_fs <= 0:
        raise ValueError("base_fs and target_fs must be positive")
    if target_fs > base_fs:
        raise ValueError(f"target_fs ({target_fs}) cannot exceed base_fs ({base_fs})")
    if base_fs % target_fs != 0:
        raise ValueError(f"base_fs ({base_fs}) must be divisible by target_fs ({target_fs})")
    return base_fs // target_fs


@dataclass
class ChannelStandardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device).view(-1, 1)
        std = torch.as_tensor(self.std, dtype=x.dtype, device=x.device).view(-1, 1)
        return (x - mean) / std

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def _iter_group_arrays(rows: pd.DataFrame, npz_root: Path, downsample_factor: int) -> Iterator[np.ndarray]:
    grouped = rows.copy()
    grouped["_npz_file"] = grouped["npz_path"].map(lambda v: resolve_npz_path(npz_root, v))

    for npz_path, file_rows in grouped.groupby("_npz_file", sort=False):
        with np.load(npz_path, allow_pickle=True) as data:
            for split_name, split_rows in file_rows.groupby("split_in_file", sort=False):
                split = str(split_name)
                if split not in {"train", "test"}:
                    raise ValueError(f"Unexpected split_in_file value: {split}")
                x_key = "X_train" if split == "train" else "X_test"
                indices = split_rows["trial_in_file"].to_numpy(dtype=int)
                arr = data[x_key][indices, :, ::downsample_factor].astype(np.float64, copy=False)
                yield arr


def fit_channel_standardizer(rows: pd.DataFrame, npz_root: Path, downsample_factor: int) -> ChannelStandardizer:
    """Fit per-channel z-score statistics from train rows only."""
    total = None
    total_sq = None
    count = 0

    for arr in _iter_group_arrays(rows, npz_root, downsample_factor):
        # arr: trials x channels x time
        if total is None:
            total = np.zeros(arr.shape[1], dtype=np.float64)
            total_sq = np.zeros(arr.shape[1], dtype=np.float64)
        total += arr.sum(axis=(0, 2))
        total_sq += np.square(arr).sum(axis=(0, 2))
        count += arr.shape[0] * arr.shape[2]

    if total is None or total_sq is None or count == 0:
        raise ValueError("Cannot fit standardizer on an empty split")

    mean = total / count
    var = np.maximum(total_sq / count - np.square(mean), 1e-12)
    std = np.sqrt(var)
    return ChannelStandardizer(mean=mean.astype(np.float32), std=std.astype(np.float32))


class EEGDataset(Dataset):
    """Lazy OpenBMI trial dataset backed by split CSV rows."""

    def __init__(
        self,
        rows: pd.DataFrame,
        npz_root: Path,
        downsample_factor: int = 1,
        standardizer: ChannelStandardizer | None = None,
    ) -> None:
        validate_split_frame(rows, "dataset")
        self.rows = rows.reset_index(drop=True)
        self.npz_root = Path(npz_root)
        self.downsample_factor = int(downsample_factor)
        self.standardizer = standardizer
        self._cache: dict[str, np.lib.npyio.NpzFile] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _get_npz(self, value: str | Path):
        path = resolve_npz_path(self.npz_root, value)
        key = str(path)
        if key not in self._cache:
            self._cache[key] = np.load(path, allow_pickle=True)
        return self._cache[key]

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        data = self._get_npz(row["npz_path"])
        split = str(row["split_in_file"])
        trial_idx = int(row["trial_in_file"])
        if split == "train":
            x_arr = data["X_train"][trial_idx]
            y_arr = data["y_train"][trial_idx]
        elif split == "test":
            x_arr = data["X_test"][trial_idx]
            y_arr = data["y_test"][trial_idx]
        else:
            raise ValueError(f"Unexpected split_in_file value: {split}")

        x = torch.from_numpy(x_arr[:, :: self.downsample_factor]).float()
        if self.standardizer is not None:
            x = self.standardizer.transform(x)
        y = torch.tensor(int(y_arr), dtype=torch.long)
        return x, y


def stratified_label_indices(labels: np.ndarray, fraction: float, seed: int) -> list[int]:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("label_fraction must be in (0, 1]")
    n = len(labels)
    if fraction >= 1.0:
        return list(range(n))

    rng = np.random.default_rng(seed)
    keep: list[int] = []
    for label in np.unique(labels):
        label_idx = np.flatnonzero(labels == label)
        rng.shuffle(label_idx)
        n_keep = max(1, int(round(len(label_idx) * fraction)))
        keep.extend(label_idx[:n_keep].tolist())
    rng.shuffle(keep)
    return keep


def split_summary(train_rows: pd.DataFrame, val_rows: pd.DataFrame, test_rows: pd.DataFrame) -> dict:
    def one(rows: pd.DataFrame) -> dict:
        return {
            "rows": int(len(rows)),
            "subjects": int(rows["subject"].nunique()),
            "sessions": {str(k): int(v) for k, v in rows["session"].value_counts().sort_index().items()},
            "labels": {str(k): int(v) for k, v in rows["label"].value_counts().sort_index().items()},
            "split_in_file": {str(k): int(v) for k, v in rows["split_in_file"].value_counts().sort_index().items()},
        }

    return {"train": one(train_rows), "val": one(val_rows), "test": one(test_rows)}
