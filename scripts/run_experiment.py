#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mi_ssl.experiment import ExperimentConfig, run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one leakage-safe SSL motor-imagery experiment."
    )
    parser.add_argument("--data_root", default=ExperimentConfig.data_root)
    parser.add_argument("--split_root", default=ExperimentConfig.split_root)
    parser.add_argument("--output_dir", default=ExperimentConfig.output_dir)
    parser.add_argument("--protocol", choices=["inter_subject", "inter_session"], default=ExperimentConfig.protocol)
    parser.add_argument("--fold_id", type=int, default=ExperimentConfig.fold_id)
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default=ExperimentConfig.device)
    parser.add_argument("--target_fs", type=int, default=ExperimentConfig.target_fs)
    parser.add_argument("--encoder", choices=["cnn", "transformer"], default=ExperimentConfig.encoder)
    parser.add_argument("--objective", choices=["contrastive", "masked", "combined"], default=ExperimentConfig.objective)
    parser.add_argument("--embed_dim", type=int, default=ExperimentConfig.embed_dim)
    parser.add_argument("--batch_size", type=int, default=ExperimentConfig.batch_size)
    parser.add_argument("--pretrain_epochs", type=int, default=ExperimentConfig.pretrain_epochs)
    parser.add_argument("--downstream_epochs", type=int, default=ExperimentConfig.downstream_epochs)
    parser.add_argument("--pretrain_lr", type=float, default=ExperimentConfig.pretrain_lr)
    parser.add_argument("--downstream_lr", type=float, default=ExperimentConfig.downstream_lr)
    parser.add_argument("--weight_decay", type=float, default=ExperimentConfig.weight_decay)
    parser.add_argument("--temperature", type=float, default=ExperimentConfig.temperature)
    parser.add_argument("--mask_ratio", type=float, default=ExperimentConfig.mask_ratio)
    parser.add_argument("--combined_contrastive_weight", type=float, default=ExperimentConfig.combined_contrastive_weight)
    parser.add_argument("--label_fraction", type=float, default=ExperimentConfig.label_fraction)
    parser.add_argument("--classifier_mode", choices=["linear_probe", "finetune"], default=ExperimentConfig.classifier_mode)
    parser.add_argument("--dropout", type=float, default=ExperimentConfig.dropout)
    parser.add_argument("--patch_size", type=int, default=ExperimentConfig.patch_size)
    parser.add_argument("--transformer_heads", type=int, default=ExperimentConfig.transformer_heads)
    parser.add_argument("--transformer_layers", type=int, default=ExperimentConfig.transformer_layers)
    parser.add_argument("--augment_prob", type=float, default=ExperimentConfig.augment_prob)
    parser.add_argument("--noise_std", type=float, default=ExperimentConfig.noise_std)
    parser.add_argument("--crop_min_ratio", type=float, default=ExperimentConfig.crop_min_ratio)
    parser.add_argument("--channel_dropout_min", type=int, default=ExperimentConfig.channel_dropout_min)
    parser.add_argument("--channel_dropout_max", type=int, default=ExperimentConfig.channel_dropout_max)
    parser.add_argument("--num_workers", type=int, default=ExperimentConfig.num_workers)
    parser.add_argument("--pretrain_patience", type=int, default=ExperimentConfig.pretrain_patience)
    parser.add_argument("--downstream_patience", type=int, default=ExperimentConfig.downstream_patience)
    parser.add_argument("--checkpoint_path", default=None)
    parser.add_argument("--skip_pretrain", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--max_train_rows", type=int, default=None)
    parser.add_argument("--max_val_rows", type=int, default=None)
    parser.add_argument("--max_test_rows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    values = vars(args)
    cfg_fields = {f.name for f in fields(ExperimentConfig)}
    cfg = ExperimentConfig(**{k: v for k, v in values.items() if k in cfg_fields})
    run_experiment(cfg)


if __name__ == "__main__":
    main()
