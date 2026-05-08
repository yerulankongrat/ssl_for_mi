#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mi_ssl.experiment import ExperimentConfig, run_experiment
from mi_ssl.utils import Tee, load_json, save_json, write_csv_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune fixed SSL checkpoints over labeled-data fractions."
    )
    parser.add_argument("--best_json", default="results/grid/best_by_val.json")
    parser.add_argument("--output_root", default="results/label_sweep")
    parser.add_argument("--label_fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0])
    parser.add_argument(
        "--selection",
        choices=["best_overall", "best_by_axis"],
        default="best_by_axis",
        help="Use either the single best run or every protocol/encoder/objective winner.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default=None)
    parser.add_argument("--downstream_epochs", type=int, default=None)
    parser.add_argument("--classifier_mode", choices=["linear_probe", "finetune"], default=None)
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    return parser.parse_args()


def _load_selected_runs(best_json: Path, selection: str) -> list[dict]:
    if not best_json.exists():
        candidates = sorted(Path("results").glob("*/best_by_val.json"))
        candidate_text = "\n".join(f"  - {path}" for path in candidates)
        hint = (
            f"\nAvailable best_by_val.json files:\n{candidate_text}"
            if candidates
            else "\nNo best_by_val.json files found under results/. Run scripts/grid_search.py first."
        )
        raise FileNotFoundError(
            f"Could not find {best_json}."
            f"{hint}\n\nExample:\n"
            f"  python scripts/label_sweep.py --best_json results/grid/best_by_val.json"
        )
    data = load_json(best_json)
    if selection == "best_overall":
        return [data["best_overall"]]
    return list(data["best_by_protocol_encoder_objective"].values())


def _cfg_from_prior(row: dict, label_fraction: float, output_dir: Path, args: argparse.Namespace) -> ExperimentConfig:
    prior_config = load_json(Path(row["output_dir"]) / "config.json")
    cfg_fields = {field.name for field in fields(ExperimentConfig)}
    cfg = ExperimentConfig(**{k: v for k, v in prior_config.items() if k in cfg_fields})
    cfg.output_dir = str(output_dir)
    cfg.checkpoint_path = row["checkpoint_path"]
    cfg.skip_pretrain = True
    cfg.label_fraction = label_fraction
    cfg.skip_test = args.skip_test
    if args.device is not None:
        cfg.device = args.device
    if args.downstream_epochs is not None:
        cfg.downstream_epochs = args.downstream_epochs
    if args.classifier_mode is not None:
        cfg.classifier_mode = args.classifier_mode
    return cfg


def _name(row: dict, label_fraction: float) -> str:
    return (
        f"lf{label_fraction:.2f}__{row['protocol']}__{row['encoder']}__"
        f"{row['objective']}__seed{row['seed']}"
    ).replace(".", "p")


def _summary_row(metrics: dict, row: dict, label_fraction: float, output_dir: Path) -> dict:
    downstream = metrics.get("downstream", {})
    val = downstream.get("val", {})
    test = downstream.get("test", {})
    return {
        "status": metrics.get("status", "ok"),
        "label_fraction": label_fraction,
        "protocol": row["protocol"],
        "encoder": row["encoder"],
        "objective": row["objective"],
        "seed": row["seed"],
        "classifier_mode": metrics.get("classifier_mode"),
        "labeled_train_examples": downstream.get("labeled_train_examples"),
        "val_balanced_accuracy": val.get("balanced_accuracy"),
        "val_f1_macro": val.get("f1_macro"),
        "val_cohen_kappa": val.get("cohen_kappa"),
        "test_balanced_accuracy": test.get("balanced_accuracy"),
        "test_f1_macro": test.get("f1_macro"),
        "test_cohen_kappa": test.get("cohen_kappa"),
        "checkpoint_path": row["checkpoint_path"],
        "output_dir": str(output_dir),
    }


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    try:
        selected = _load_selected_runs(Path(args.best_json), args.selection)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from None
    save_json(selected, output_root / "selected_pretrain_runs.json")
    print(f"Loaded {len(selected)} selected SSL checkpoints from {args.best_json}")

    rows: list[dict] = []
    total = len(selected) * len(args.label_fractions)
    run_id = 0
    for row in selected:
        for label_fraction in args.label_fractions:
            run_id += 1
            name = _name(row, label_fraction)
            out_dir = output_root / name
            metrics_path = out_dir / "metrics.json"
            print("\n" + "=" * 100)
            print(f"[{run_id}/{total}] {name}")
            print("=" * 100)

            if args.skip_existing and metrics_path.exists():
                metrics = load_json(metrics_path)
                rows.append(_summary_row(metrics, row, label_fraction, out_dir))
                continue

            cfg = _cfg_from_prior(row, label_fraction, out_dir, args)
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                with (out_dir / "run.log").open("w", encoding="utf-8") as log_file:
                    tee_out = Tee(sys.stdout, log_file)
                    tee_err = Tee(sys.stderr, log_file)
                    with redirect_stdout(tee_out), redirect_stderr(tee_err):
                        metrics = run_experiment(cfg)
                rows.append(_summary_row(metrics, row, label_fraction, out_dir))
            except Exception as exc:
                error_row = {
                    "status": "failed",
                    "label_fraction": label_fraction,
                    "protocol": row["protocol"],
                    "encoder": row["encoder"],
                    "objective": row["objective"],
                    "seed": row["seed"],
                    "error": str(exc),
                    "checkpoint_path": row["checkpoint_path"],
                    "output_dir": str(out_dir),
                }
                save_json(error_row, metrics_path)
                rows.append(error_row)
                print(f"[ERROR] {name} failed: {exc}")

            save_json(rows, output_root / "summary.json")
            fieldnames = sorted({key for item in rows for key in item.keys()})
            write_csv_rows(rows, output_root / "summary.csv", fieldnames)

    print(f"\nLabel sweep complete: {output_root.resolve()}")


if __name__ == "__main__":
    main()
