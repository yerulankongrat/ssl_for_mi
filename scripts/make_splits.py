#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "file_stem",
    "subject",
    "session",
    "split_in_file",
    "trial_in_file",
    "label",
    "npz_path",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create leakage-controlled split CSVs for SSL MI experiments."
    )
    parser.add_argument("--meta_csv", default="data/openbmi_preprocessed_base/meta.csv")
    parser.add_argument("--output_dir", default="configs/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_fraction", type=float, default=0.70)
    parser.add_argument("--val_fraction", type=float, default=0.15)
    parser.add_argument("--inter_subject_sessions", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--train_session", type=int, default=1)
    parser.add_argument("--test_session", type=int, default=2)
    return parser.parse_args()


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def split_subjects(subjects: np.ndarray, train_fraction: float, val_fraction: float, seed: int):
    if len(subjects) < 3:
        raise ValueError("Need at least 3 subjects")
    rng = np.random.default_rng(seed)
    subjects = subjects.copy()
    rng.shuffle(subjects)
    n = len(subjects)
    n_train = max(1, int(round(n * train_fraction)))
    n_val = max(1, int(round(n * val_fraction)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    train = subjects[:n_train]
    val = subjects[n_train : n_train + n_val]
    test = subjects[n_train + n_val :]
    return train, val, test


def stratified_group_sample(
    rows: pd.DataFrame,
    group_cols: list[str],
    fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    val_indices: list[int] = []
    for _, group in rows.groupby(group_cols, sort=False):
        idx = group.index.to_numpy(copy=True)
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * fraction)))
        n_val = min(n_val, max(1, len(idx) - 1))
        val_indices.extend(idx[:n_val].tolist())
    val = rows.loc[val_indices].copy()
    train = rows.drop(index=val_indices).copy()
    return train.reset_index(drop=True), val.reset_index(drop=True)


def create_inter_subject(meta: pd.DataFrame, output_dir: Path, args: argparse.Namespace) -> None:
    rows = meta.loc[meta["session"].isin(args.inter_subject_sessions)].copy()
    subjects = rows["subject"].drop_duplicates().to_numpy()
    train_subjects, val_subjects, test_subjects = split_subjects(
        subjects, args.train_fraction, args.val_fraction, args.seed
    )
    train = rows.loc[rows["subject"].isin(train_subjects)].copy()
    val = rows.loc[rows["subject"].isin(val_subjects)].copy()
    test = rows.loc[rows["subject"].isin(test_subjects)].copy()

    base = output_dir / "inter_subject"
    save_csv(train, base / "train.csv")
    save_csv(val, base / "val.csv")
    save_csv(test, base / "test.csv")
    manifest = pd.DataFrame(
        [
            {
                "split": "train",
                "sessions": ",".join(map(str, args.inter_subject_sessions)),
                "n_subjects": len(train_subjects),
                "subjects": ",".join(map(str, sorted(train_subjects.tolist()))),
                "n_rows": len(train),
            },
            {
                "split": "val",
                "sessions": ",".join(map(str, args.inter_subject_sessions)),
                "n_subjects": len(val_subjects),
                "subjects": ",".join(map(str, sorted(val_subjects.tolist()))),
                "n_rows": len(val),
            },
            {
                "split": "test",
                "sessions": ",".join(map(str, args.inter_subject_sessions)),
                "n_subjects": len(test_subjects),
                "subjects": ",".join(map(str, sorted(test_subjects.tolist()))),
                "n_rows": len(test),
            },
        ]
    )
    save_csv(manifest, base / "manifest.csv")


def create_inter_session(meta: pd.DataFrame, output_dir: Path, args: argparse.Namespace) -> None:
    trainval = meta.loc[meta["session"] == args.train_session].copy()
    test = meta.loc[meta["session"] == args.test_session].copy()
    if trainval.empty or test.empty:
        raise ValueError("Requested train/test sessions produced an empty split")
    train, val = stratified_group_sample(
        trainval,
        group_cols=["subject", "label", "split_in_file"],
        fraction=args.val_fraction,
        seed=args.seed,
    )
    base = output_dir / "inter_session"
    save_csv(train, base / "train.csv")
    save_csv(val, base / "val.csv")
    save_csv(test, base / "test.csv")
    manifest = pd.DataFrame(
        [
            {"split": "train", "session": args.train_session, "n_subjects": train["subject"].nunique(), "n_rows": len(train)},
            {"split": "val", "session": args.train_session, "n_subjects": val["subject"].nunique(), "n_rows": len(val)},
            {"split": "test", "session": args.test_session, "n_subjects": test["subject"].nunique(), "n_rows": len(test)},
        ]
    )
    save_csv(manifest, base / "manifest.csv")


def main() -> None:
    args = parse_args()
    meta_path = Path(args.meta_csv)
    output_dir = Path(args.output_dir)
    meta = pd.read_csv(meta_path)
    missing = REQUIRED_COLUMNS - set(meta.columns)
    if missing:
        raise ValueError(f"meta.csv missing columns: {sorted(missing)}")

    create_inter_subject(meta, output_dir, args)
    create_inter_session(meta, output_dir, args)

    print(f"Saved split CSVs under {output_dir.resolve()}")
    print("- inter_subject: subject-disjoint train/val/test over selected sessions")
    print("- inter_session: train/val on session 1, test on session 2 by default")


if __name__ == "__main__":
    main()
