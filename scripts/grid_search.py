#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mi_ssl.experiment import ExperimentConfig, run_experiment
from mi_ssl.utils import Tee, load_json, save_json, write_csv_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a real SSL hyperparameter grid. Model/objective/protocol are experiment axes; "
            "learning rates, dimensions, temperatures, masks, etc. are swept inside each axis."
        )
    )
    parser.add_argument("--output_root", default="results/grid")
    parser.add_argument("--data_root", default="data/openbmi_preprocessed_base")
    parser.add_argument("--split_root", default="configs/splits")
    parser.add_argument("--protocols", nargs="+", default=["inter_subject", "inter_session"])
    parser.add_argument("--encoders", nargs="+", default=["cnn", "transformer"])
    parser.add_argument("--objectives", nargs="+", default=["contrastive", "masked"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--target_fs", type=int, default=200)
    parser.add_argument("--pretrain_epochs", type=int, default=20)
    parser.add_argument("--downstream_epochs", type=int, default=20)
    parser.add_argument(
        "--embed_dims",
        type=int,
        nargs="+",
        default=[64, 128],
        help="Compact capacity sweep. 64 is faster; 128 is the main model size.",
    )
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[128])
    parser.add_argument(
        "--pretrain_lrs",
        type=float,
        nargs="+",
        default=[1e-3, 3e-4],
        help="Main SSL optimizer sweep. These two values usually capture the speed/stability tradeoff.",
    )
    parser.add_argument("--downstream_lrs", type=float, nargs="+", default=[1e-3])
    parser.add_argument("--weight_decays", type=float, nargs="+", default=[1e-4])
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=[0.1, 0.2],
        help="Contrastive-only sweep for NT-Xent temperature.",
    )
    parser.add_argument(
        "--mask_ratios",
        type=float,
        nargs="+",
        default=[0.25, 0.4],
        help="Masked-only sweep for reconstruction mask ratio.",
    )
    parser.add_argument("--label_fraction", type=float, default=1.0)
    parser.add_argument("--classifier_mode", choices=["linear_probe", "finetune"], default="linear_probe")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patch_size", type=int, default=25)
    parser.add_argument("--transformer_heads", type=int, default=4)
    parser.add_argument("--transformer_layers", type=int, default=4)
    parser.add_argument("--augment_prob", type=float, default=0.5)
    parser.add_argument("--noise_std", type=float, default=0.02)
    parser.add_argument("--crop_min_ratio", type=float, default=0.7)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pretrain_patience", type=int, default=0)
    parser.add_argument("--downstream_patience", type=int, default=0)
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the grid size and run names, then exit without training.",
    )
    parser.add_argument("--max_runs", type=int, default=None)
    parser.add_argument("--max_train_rows", type=int, default=None)
    parser.add_argument("--max_val_rows", type=int, default=None)
    parser.add_argument("--max_test_rows", type=int, default=None)
    return parser.parse_args()


def _fmt_float(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def run_name(cfg: ExperimentConfig) -> str:
    parts = [
        cfg.protocol,
        cfg.encoder,
        cfg.objective,
        f"seed{cfg.seed}",
        f"ed{cfg.embed_dim}",
        f"bs{cfg.batch_size}",
        f"plr{_fmt_float(cfg.pretrain_lr)}",
        f"dlr{_fmt_float(cfg.downstream_lr)}",
        f"wd{_fmt_float(cfg.weight_decay)}",
    ]
    if cfg.objective in {"contrastive", "combined"}:
        parts.append(f"tmp{_fmt_float(cfg.temperature)}")
    if cfg.objective in {"masked", "combined"}:
        parts.append(f"mask{_fmt_float(cfg.mask_ratio)}")
    return "__".join(parts)


def metric_row(metrics: dict, cfg: ExperimentConfig, status: str, error: str | None = None) -> dict:
    downstream = metrics.get("downstream", {}) if metrics else {}
    val = downstream.get("val", {}) if downstream else {}
    test = downstream.get("test", {}) if downstream else {}
    pretrain = metrics.get("pretrain", {}) if metrics else {}
    return {
        "status": status,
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
        "best_val_ssl_loss": pretrain.get("best_val_ssl_loss"),
        "best_ssl_epoch": pretrain.get("best_epoch"),
        "val_balanced_accuracy": val.get("balanced_accuracy"),
        "val_accuracy": val.get("accuracy"),
        "val_f1_macro": val.get("f1_macro"),
        "val_cohen_kappa": val.get("cohen_kappa"),
        "test_balanced_accuracy": test.get("balanced_accuracy"),
        "test_accuracy": test.get("accuracy"),
        "test_f1_macro": test.get("f1_macro"),
        "test_cohen_kappa": test.get("cohen_kappa"),
        "output_dir": metrics.get("output_dir", cfg.output_dir) if metrics else cfg.output_dir,
        "checkpoint_path": pretrain.get("checkpoint_path"),
        "error": error,
    }


def build_configs(args: argparse.Namespace) -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    axes = itertools.product(
        args.protocols,
        args.encoders,
        args.objectives,
        args.seeds,
        args.embed_dims,
        args.batch_sizes,
        args.pretrain_lrs,
        args.downstream_lrs,
        args.weight_decays,
    )
    output_root = Path(args.output_root)
    for protocol, encoder, objective, seed, embed_dim, batch_size, plr, dlr, wd in axes:
        temperatures = args.temperatures if objective in {"contrastive", "combined"} else [0.2]
        mask_ratios = args.mask_ratios if objective in {"masked", "combined"} else [0.4]
        for temperature, mask_ratio in itertools.product(temperatures, mask_ratios):
            cfg = ExperimentConfig(
                data_root=args.data_root,
                split_root=args.split_root,
                protocol=protocol,
                seed=seed,
                device=args.device,
                target_fs=args.target_fs,
                encoder=encoder,
                objective=objective,
                embed_dim=embed_dim,
                batch_size=batch_size,
                pretrain_epochs=args.pretrain_epochs,
                downstream_epochs=args.downstream_epochs,
                pretrain_lr=plr,
                downstream_lr=dlr,
                weight_decay=wd,
                temperature=temperature,
                mask_ratio=mask_ratio,
                label_fraction=args.label_fraction,
                classifier_mode=args.classifier_mode,
                dropout=args.dropout,
                patch_size=args.patch_size,
                transformer_heads=args.transformer_heads,
                transformer_layers=args.transformer_layers,
                augment_prob=args.augment_prob,
                noise_std=args.noise_std,
                crop_min_ratio=args.crop_min_ratio,
                num_workers=args.num_workers,
                pretrain_patience=args.pretrain_patience,
                downstream_patience=args.downstream_patience,
                skip_test=args.skip_test,
                max_train_rows=args.max_train_rows,
                max_val_rows=args.max_val_rows,
                max_test_rows=args.max_test_rows,
            )
            cfg.output_dir = str(output_root / run_name(cfg))
            configs.append(cfg)
    return configs[: args.max_runs] if args.max_runs else configs


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    configs = build_configs(args)
    save_json([asdict(cfg) for cfg in configs], output_root / "grid_configs.json")
    print(f"Grid contains {len(configs)} runs.")
    if args.dry_run:
        for idx, cfg in enumerate(configs, start=1):
            print(f"{idx:03d}: {run_name(cfg)}")
        print(f"Dry run only. Configs saved to {output_root / 'grid_configs.json'}")
        return

    rows: list[dict] = []
    for idx, cfg in enumerate(configs, start=1):
        out_dir = Path(cfg.output_dir)
        metrics_path = out_dir / "metrics.json"
        print("\n" + "=" * 100)
        print(f"[{idx}/{len(configs)}] {run_name(cfg)}")
        print("=" * 100)

        if args.skip_existing and metrics_path.exists():
            metrics = load_json(metrics_path)
            rows.append(metric_row(metrics, cfg, status=metrics.get("status", "ok")))
            print(f"Skipping existing run: {metrics_path}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "run.log"
        try:
            with log_path.open("w", encoding="utf-8") as log_file:
                tee_out = Tee(sys.stdout, log_file)
                tee_err = Tee(sys.stderr, log_file)
                with redirect_stdout(tee_out), redirect_stderr(tee_err):
                    metrics = run_experiment(cfg)
            rows.append(metric_row(metrics, cfg, status="ok"))
        except Exception as exc:
            error = str(exc)
            print(f"[ERROR] {run_name(cfg)} failed: {error}")
            save_json({"status": "failed", "config": asdict(cfg), "error": error}, metrics_path)
            rows.append(metric_row({}, cfg, status="failed", error=error))

        save_json(rows, output_root / "summary.json")
        fieldnames = sorted({key for row in rows for key in row.keys()})
        write_csv_rows(rows, output_root / "summary.csv", fieldnames)

    ok_rows = [row for row in rows if row["status"] == "ok" and row["val_balanced_accuracy"] is not None]
    if ok_rows:
        best_overall = max(ok_rows, key=lambda row: row["val_balanced_accuracy"])
        best_by_axis = {}
        for key, group in itertools.groupby(
            sorted(ok_rows, key=lambda r: (r["protocol"], r["encoder"], r["objective"])),
            key=lambda r: (r["protocol"], r["encoder"], r["objective"]),
        ):
            best_by_axis["__".join(key)] = max(group, key=lambda row: row["val_balanced_accuracy"])
        save_json(
            {
                "selection_metric": "val_balanced_accuracy",
                "best_overall": best_overall,
                "best_by_protocol_encoder_objective": best_by_axis,
            },
            output_root / "best_by_val.json",
        )
        print("\nBest run selected by validation balanced accuracy:")
        print(best_overall)

    print(f"\nGrid search complete: {output_root.resolve()}")


if __name__ == "__main__":
    main()
