#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


PROTOCOL_ORDER = ["inter_session", "inter_subject"]
ENCODER_ORDER = ["cnn", "transformer"]
OBJECTIVE_ORDER = ["contrastive", "masked"]
COMBO_COLORS = {
    ("cnn", "contrastive"): "#2F6B9A",
    ("cnn", "masked"): "#57A773",
    ("transformer", "contrastive"): "#C05A4B",
    ("transformer", "masked"): "#7A5AA6",
}
PROTOCOL_MARKERS = {
    "inter_session": "o",
    "inter_subject": "^",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create paper-friendly figures from result summaries.")
    parser.add_argument("--input_dirs", nargs="+", default=["results/grid", "results/label_sweep"])
    parser.add_argument("--output_dir", default="results/figures")
    parser.add_argument(
        "--top_confusions",
        type=int,
        default=None,
        help="Deprecated; confusion matrices are now plotted for label_fraction=1.00 selected combinations.",
    )
    return parser.parse_args()


def load_summaries(input_dirs: list[str]) -> list[tuple[Path, pd.DataFrame]]:
    summaries = []
    for value in input_dirs:
        path = Path(value)
        csv_path = path / "summary.csv"
        if csv_path.exists():
            summaries.append((path, pd.read_csv(csv_path)))
    return summaries


def _metric_pair(df: pd.DataFrame, prefix: str) -> tuple[str, str]:
    test_metric = f"test_{prefix}"
    val_metric = f"val_{prefix}"
    if test_metric in df.columns and df[test_metric].notna().any():
        return test_metric, "test"
    return val_metric, "validation"


def _ordered_groups(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["protocol"] = pd.Categorical(out["protocol"], PROTOCOL_ORDER, ordered=True)
    out["encoder"] = pd.Categorical(out["encoder"], ENCODER_ORDER, ordered=True)
    out["objective"] = pd.Categorical(out["objective"], OBJECTIVE_ORDER, ordered=True)
    return out.sort_values(["protocol", "encoder", "objective"]).reset_index(drop=True)


def _tight_ylim(values: list[float] | np.ndarray, lower_floor: float = 0.0, upper_ceiling: float = 1.0) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return lower_floor, upper_ceiling
    lo = float(arr.min())
    hi = float(arr.max())
    span = hi - lo
    margin = 0.04 if span < 1e-9 else max(0.02, span * 0.18)
    bottom = max(lower_floor, lo - margin)
    top = min(upper_ceiling, hi + margin)
    if top - bottom < 0.05:
        center = (top + bottom) / 2
        bottom = max(lower_floor, center - 0.025)
        top = min(upper_ceiling, center + 0.025)
    return bottom, top


def _display_name(value: str) -> str:
    return str(value).replace("_", "-")


def _combo_label(row: pd.Series) -> str:
    return f"{_display_name(row['encoder'])}\n{_display_name(row['objective'])}"


def plot_grid_best_by_combo(path: Path, df: pd.DataFrame, output_dir: Path) -> None:
    if "label_fraction" in df.columns and df["label_fraction"].nunique(dropna=True) > 1:
        return
    ok = df.loc[df["status"].eq("ok")].copy()
    required = {"protocol", "encoder", "objective", "val_balanced_accuracy"}
    if ok.empty or not required.issubset(ok.columns):
        return

    score_col, score_source = _metric_pair(ok, "balanced_accuracy")
    selected_rows = []
    for _, group in ok.groupby(["protocol", "encoder", "objective"], sort=False):
        group = group.dropna(subset=["val_balanced_accuracy"])
        if group.empty:
            continue
        best = group.sort_values("val_balanced_accuracy", ascending=False).iloc[0].copy()
        best["plot_accuracy"] = best[score_col]
        selected_rows.append(best)
    if not selected_rows:
        return

    selected = _ordered_groups(pd.DataFrame(selected_rows))
    x = np.arange(len(selected))
    colors = [COMBO_COLORS[(str(row["encoder"]), str(row["objective"]))] for _, row in selected.iterrows()]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars = ax.bar(x, selected["plot_accuracy"], color=colors, width=0.72)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Best accuracy per protocol/model/objective ({score_source}; validation-selected)")
    ax.set_xticks(x)
    ax.set_xticklabels([_combo_label(row) for _, row in selected.iterrows()], fontsize=9)
    ax.set_ylim(*_tight_ylim(selected["plot_accuracy"].to_numpy()))
    ax.grid(axis="y", alpha=0.25)

    protocol_values = selected["protocol"].astype(str).tolist()
    if "inter_session" in protocol_values and "inter_subject" in protocol_values:
        last_session = max(i for i, value in enumerate(protocol_values) if value == "inter_session")
        ax.axvline(last_session + 0.5, color="black", linestyle="--", linewidth=1.1, alpha=0.65)

    ymin, ymax = ax.get_ylim()
    for bar, value in zip(bars, selected["plot_accuracy"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + (ymax - ymin) * 0.015,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    centers = selected.groupby(selected["protocol"].astype(str), observed=False).apply(
        lambda g: float(np.mean(g.index.to_numpy()))
    )
    for protocol, center in centers.items():
        ax.text(
            center,
            ymin - (ymax - ymin) * 0.11,
            _display_name(protocol),
            ha="center",
            va="top",
            fontsize=10,
            transform=ax.transData,
        )

    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_bars.png", dpi=240)
    plt.close(fig)


def plot_label_sweep_accuracy_kappa(path: Path, df: pd.DataFrame, output_dir: Path) -> None:
    if "label_fraction" not in df.columns or df["label_fraction"].nunique(dropna=True) <= 1:
        return
    ok = df.loc[df["status"].eq("ok")].copy()
    if ok.empty:
        return

    acc_col, acc_source = _metric_pair(ok, "balanced_accuracy")
    kappa_col, _ = _metric_pair(ok, "cohen_kappa")
    if acc_col not in ok.columns or kappa_col not in ok.columns:
        return

    ok["label_fraction"] = pd.to_numeric(ok["label_fraction"], errors="coerce")
    ok = ok.dropna(subset=["label_fraction", acc_col, kappa_col])
    if ok.empty:
        return

    fractions = sorted(ok["label_fraction"].unique())
    fraction_to_x = {fraction: idx for idx, fraction in enumerate(fractions)}

    y_values = []
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.7), sharey=True)
    for ax, protocol in zip(axes, PROTOCOL_ORDER):
        protocol_df = ok.loc[ok["protocol"].astype(str).eq(protocol)]
        if protocol_df.empty:
            ax.axis("off")
            continue
        marker = PROTOCOL_MARKERS.get(protocol, "s")
        for (_, encoder, objective), group in protocol_df.groupby(["protocol", "encoder", "objective"], sort=True):
            group = group.sort_values("label_fraction")
            x = [fraction_to_x[value] for value in group["label_fraction"]]
            color = COMBO_COLORS.get((encoder, objective), "#444444")
            ax.plot(
                x,
                group[acc_col],
                color=color,
                marker=marker,
                linestyle="-",
                linewidth=2.0,
                markersize=6,
            )
            ax.plot(
                x,
                group[kappa_col],
                color=color,
                marker=marker,
                linestyle="--",
                linewidth=1.8,
                markersize=5,
                alpha=0.9,
            )
            y_values.extend(group[acc_col].tolist())
            y_values.extend(group[kappa_col].tolist())
        ax.set_xticks(range(len(fractions)))
        ax.set_xticklabels([f"{value:g}" for value in fractions])
        ax.set_xlabel("Fraction of labeled training data")
        ax.set_title(_display_name(protocol))
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Score")
    ylim = _tight_ylim(y_values, lower_floor=-0.05, upper_ceiling=1.0)
    for ax in axes:
        ax.set_ylim(*ylim)

    fig.suptitle(f"Low-label transfer ({acc_source}): accuracy solid, kappa dashed", y=0.98)
    combo_handles = [
        Line2D([0], [0], color=color, linewidth=2.2, label=f"{_display_name(enc)} / {_display_name(obj)}")
        for (enc, obj), color in COMBO_COLORS.items()
    ]
    metric_handles = [
        Line2D([0], [0], color="#333333", linestyle="-", linewidth=2, label="Accuracy"),
        Line2D([0], [0], color="#333333", linestyle="--", linewidth=2, label="Kappa"),
    ]
    first = axes[0].legend(handles=combo_handles, frameon=False, fontsize=8, loc="best", title="Model / objective")
    axes[0].add_artist(first)
    axes[1].legend(handles=metric_handles, frameon=False, fontsize=9, loc="best")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_dir / "label_sweep.png", dpi=240)
    plt.close(fig)


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, list[int]]:
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            matrix[i, j] = int(((y_true == true_label) & (y_pred == pred_label)).sum())
    return matrix, labels


def plot_lf1_confusions(path: Path, df: pd.DataFrame, output_dir: Path) -> None:
    if "label_fraction" not in df.columns or "output_dir" not in df.columns:
        return
    ok = df.loc[df["status"].eq("ok")].copy()
    if ok.empty:
        return
    ok["label_fraction"] = pd.to_numeric(ok["label_fraction"], errors="coerce")
    lf1 = ok.loc[np.isclose(ok["label_fraction"], 1.0)].copy()
    if lf1.empty:
        return

    score_col, _ = _metric_pair(lf1, "balanced_accuracy")
    selected_rows = []
    for _, group in lf1.groupby(["protocol", "encoder", "objective"], sort=False):
        group = group.dropna(subset=[score_col])
        if group.empty:
            continue
        selected_rows.append(group.sort_values(score_col, ascending=False).iloc[0].copy())
    if not selected_rows:
        return

    selected = _ordered_groups(pd.DataFrame(selected_rows))
    panels = []
    for _, row in selected.iterrows():
        pred_path = Path(str(row["output_dir"])) / "test_predictions.json"
        if not pred_path.exists():
            continue
        data = json.loads(pred_path.read_text(encoding="utf-8"))
        y_true = np.asarray(data["true_labels"])
        y_pred = np.asarray(data["predictions"])
        matrix, labels = _confusion_matrix(y_true, y_pred)
        panels.append((row, matrix, labels))
    if not panels:
        return

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.7), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    axis_by_key = {}
    for r, protocol in enumerate(PROTOCOL_ORDER):
        for c, combo in enumerate([(enc, obj) for enc in ENCODER_ORDER for obj in OBJECTIVE_ORDER]):
            axis_by_key[(protocol, *combo)] = axes[r, c]

    for row, matrix, labels in panels:
        key = (str(row["protocol"]), str(row["encoder"]), str(row["objective"]))
        ax = axis_by_key.get(key)
        if ax is None:
            continue
        ax.axis("on")
        ax.imshow(matrix, cmap="Blues", alpha=0.82)
        score = float(row.get(score_col, np.nan))
        title = (
            f"{_display_name(row['protocol'])}\n"
            f"{_display_name(row['encoder'])} / {_display_name(row['objective'])}"
        )
        if np.isfinite(score):
            title += f"\nacc={score:.3f}"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        threshold = matrix.max() / 2 if matrix.size else 0
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="black",
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.78,
                    },
                )

    fig.suptitle("Confusion matrices at 100% labeled data (selected SSL checkpoints)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_dir / "confusion_lf1.png", dpi=240)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = load_summaries(args.input_dirs)
    for path, df in summaries:
        plot_grid_best_by_combo(path, df, output_dir)
        plot_label_sweep_accuracy_kappa(path, df, output_dir)
        plot_lf1_confusions(path, df, output_dir)
    print(f"Saved figures to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
