from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .utils import PROJECT_ROOT, ensure_dir


def read_history(path: str | Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({key: float(value) for key, value in row.items()})
    return rows


def plot_single_run(
    history: list[dict[str, float]], label: str, out_path: Path
) -> None:
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(epochs, train_loss, label="Train", linewidth=1.6)
    axes[0].plot(epochs, val_loss, label="Validation", linewidth=1.6)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, train_acc, label="Train", linewidth=1.6)
    axes[1].plot(epochs, val_acc, label="Validation", linewidth=1.6)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(frameon=False)

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_compare(
    histories: dict[str, list[dict[str, float]]],
    out_path: Path,
    title: str,
    metric: str = "val",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    colors = sns.color_palette("colorblind", n_colors=max(1, len(histories)))
    for color, (label, history) in zip(colors, histories.items()):
        epochs = [row["epoch"] for row in history]
        loss_key = "val_loss" if metric == "val" else "train_loss"
        acc_key = "val_acc" if metric == "val" else "train_acc"
        axes[0].plot(
            epochs,
            [row[loss_key] for row in history],
            label=label,
            linewidth=1.7,
            color=color,
        )
        axes[1].plot(
            epochs,
            [row[acc_key] for row in history],
            label=label,
            linewidth=1.7,
            color=color,
        )

    axes[0].set_title(f"{metric.capitalize()} loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_title(f"{metric.capitalize()} accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_compare_train_val(
    histories: dict[str, list[dict[str, float]]],
    out_path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    colors = sns.color_palette("colorblind", n_colors=max(1, len(histories)))
    for color, (label, history) in zip(colors, histories.items()):
        epochs = [row["epoch"] for row in history]
        axes[0].plot(
            epochs,
            [row["train_loss"] for row in history],
            linestyle="--",
            linewidth=1.2,
            color=color,
            alpha=0.8,
        )
        axes[0].plot(
            epochs,
            [row["val_loss"] for row in history],
            linestyle="-",
            linewidth=1.7,
            color=color,
            label=label,
        )
        axes[1].plot(
            epochs,
            [row["train_acc"] for row in history],
            linestyle="--",
            linewidth=1.2,
            color=color,
            alpha=0.8,
        )
        axes[1].plot(
            epochs,
            [row["val_acc"] for row in history],
            linestyle="-",
            linewidth=1.7,
            color=color,
            label=label,
        )

    axes[0].set_title("Loss (dashed: train, solid: val)")
    axes[1].set_title("Accuracy (dashed: train, solid: val)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Loss")
    axes[1].set_ylabel("Accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot training curves")
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument(
        "--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "figures")
    )
    parser.add_argument("--prefix", type=str, default="compare")
    parser.add_argument("--title", type=str, default="Validation curves")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dirs = [Path(path) for path in args.run_dirs]
    labels = args.labels or [path.name for path in run_dirs]
    if len(labels) != len(run_dirs):
        raise SystemExit("--labels must have the same length as --run-dirs")

    out_dir = ensure_dir(args.output_dir)
    histories: dict[str, list[dict[str, float]]] = {}
    for label, run_dir in zip(labels, run_dirs):
        history_path = run_dir / "history.csv"
        if not history_path.exists():
            raise SystemExit(f"Missing history: {history_path}")
        history = read_history(history_path)
        histories[label] = history
        plot_single_run(history, label, out_dir / f"curves_{run_dir.name}.png")

    plot_compare(histories, out_dir / f"{args.prefix}_val.png", args.title, "val")
    plot_compare_train_val(
        histories, out_dir / f"{args.prefix}_train_val.png", args.title
    )
    print(f"Saved figures to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
