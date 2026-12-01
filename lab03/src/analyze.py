from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from .data import CIFAR10Split, get_transforms
from .engine import evaluate, load_checkpoint
from .gradcam import GradCAM
from .models import build_model, get_gradcam_target_layer
from .utils import (
    CLASS_NAMES,
    DEFAULT_DATA_DIR,
    DEFAULT_SPLIT_FILE,
    ensure_dir,
    get_device,
    resolve_path,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze predictions and Grad-CAM")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--split-file", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-errors", type=int, default=12)
    parser.add_argument("--num-gradcam", type=int, default=8)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--prefix", type=str, default="")
    return parser.parse_args()


def load_predictions(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices: list[int] = []
    targets: list[int] = []
    preds: list[int] = []
    confidences: list[float] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            indices.append(int(row["index"]))
            targets.append(int(row["target"]))
            preds.append(int(row["prediction"]))
            confidences.append(float(row["confidence"]))
    return (
        np.asarray(indices, dtype=np.int64),
        np.asarray(targets, dtype=np.int64),
        np.asarray(preds, dtype=np.int64),
        np.asarray(confidences, dtype=np.float64),
    )


def select_diverse(
    candidates: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray,
    max_items: int,
    num_classes: int = 10,
) -> np.ndarray:
    """Round-robin select candidates across classes, highest confidence first."""

    groups: list[list[int]] = [[] for _ in range(num_classes)]
    for idx in candidates:
        groups[int(labels[idx])].append(int(idx))
    for group in groups:
        group.sort(key=lambda i: confidences[i], reverse=True)

    selected: list[int] = []
    while len(selected) < max_items and any(groups):
        for class_idx in range(num_classes):
            if groups[class_idx] and len(selected) < max_items:
                selected.append(groups[class_idx].pop(0))
    return np.asarray(selected, dtype=np.int64)


def plot_confusion(
    cm: np.ndarray,
    per_class_acc: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    tick_labels = [
        f"{name} ({acc:.2f})" for name, acc in zip(CLASS_NAMES, per_class_acc)
    ]
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    sns.heatmap(
        cm_norm,
        annot=cm,
        fmt="d",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=CLASS_NAMES,
        yticklabels=tick_labels,
        cbar_kws={"label": "Row-normalized rate"},
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label (per-class accuracy)")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_per_class(
    per_class_acc: np.ndarray, out_path: Path, title: str
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    colors = sns.color_palette("crest", n_colors=len(CLASS_NAMES))
    bars = ax.bar(CLASS_NAMES, per_class_acc, color=colors)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, per_class_acc):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(0.98, value + 0.015),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_errors(
    dataset: CIFAR10Split,
    selected: np.ndarray,
    targets: np.ndarray,
    preds: np.ndarray,
    confidences: np.ndarray,
    out_path: Path,
) -> None:
    if len(selected) == 0:
        return
    columns = 4
    rows = math.ceil(len(selected) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3.0 * rows))
    axes = np.atleast_1d(axes).reshape(rows, columns)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, idx in zip(axes.ravel(), selected):
        ax.imshow(dataset.raw_image(int(idx)))
        ax.set_title(
            f"T: {CLASS_NAMES[int(targets[idx])]}\n"
            f"P: {CLASS_NAMES[int(preds[idx])]} ({confidences[idx]:.2f})",
            fontsize=9,
        )
        ax.axis("off")
    fig.suptitle("High-confidence misclassified samples", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_gradcam(
    model: torch.nn.Module,
    dataset: CIFAR10Split,
    selected: np.ndarray,
    targets: np.ndarray,
    preds: np.ndarray,
    device: torch.device,
    out_path: Path,
) -> None:
    if len(selected) == 0:
        return
    target_layer = get_gradcam_target_layer(model)
    cam_generator = GradCAM(model, target_layer)
    columns = 4
    rows = math.ceil(len(selected) / 2)
    fig, axes = plt.subplots(rows, columns, figsize=(10, 2.6 * rows))
    axes = np.atleast_1d(axes).reshape(rows, columns)
    for ax in axes.ravel():
        ax.axis("off")

    try:
        for sample_idx, idx in enumerate(selected):
            row = sample_idx // 2
            pair = sample_idx % 2
            image_tensor, target, _ = dataset[int(idx)]
            input_tensor = image_tensor.unsqueeze(0).to(device)
            with torch.enable_grad():
                cam = cam_generator.generate(
                    input_tensor, target_class=int(preds[idx])
                )
            raw = np.asarray(dataset.raw_image(int(idx)).resize((32, 32))).astype(
                np.float32
            ) / 255.0
            heatmap = plt.cm.jet(cam)[..., :3]
            overlay = np.clip(0.55 * raw + 0.45 * heatmap, 0.0, 1.0)

            ax_original = axes[row, pair * 2]
            ax_cam = axes[row, pair * 2 + 1]
            ax_original.imshow(raw)
            ax_original.set_title(
                f"T: {CLASS_NAMES[int(target)]} | P: {CLASS_NAMES[int(preds[idx])]}",
                fontsize=8,
            )
            ax_original.axis("off")
            ax_cam.imshow(overlay)
            ax_cam.set_title("Grad-CAM", fontsize=8)
            ax_cam.axis("off")
    finally:
        cam_generator.close()

    fig.suptitle("Grad-CAM on correct and incorrect predictions", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = resolve_path(args.run_dir)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = run_dir / checkpoint_path

    device = get_device(args.device)
    checkpoint = load_checkpoint(checkpoint_path, device)
    cfg = checkpoint["config"]
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_dir = resolve_path(
        args.data_dir or cfg.get("data_dir", DEFAULT_DATA_DIR)
    )
    split_file = resolve_path(
        args.split_file or cfg.get("split_file", DEFAULT_SPLIT_FILE)
    )
    training_cfg = cfg["training"]
    batch_size = int(args.batch_size or training_cfg.get("batch_size", 128))

    model = build_model(cfg["model"], pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    _, eval_transform = get_transforms(strong_aug=False)
    dataset = CIFAR10Split(
        root=data_dir,
        split=args.split,
        transform=eval_transform,
        split_file=split_file,
        download=True,
    )

    predictions_path = run_dir / f"predictions_{args.split}.csv"
    if predictions_path.exists():
        indices, targets, preds, confidences = load_predictions(predictions_path)
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        result = evaluate(
            model=model,
            loader=loader,
            criterion=None,
            device=device,
            use_amp=bool(training_cfg.get("amp", True)) and device.type == "cuda",
            desc=args.split,
            return_predictions=True,
        )
        indices = result["indices"].astype(np.int64)
        targets = result["targets"].astype(np.int64)
        preds = result["predictions"].astype(np.int64)
        probs = result["probabilities"]
        confidences = probs[np.arange(len(preds)), preds]

    labels = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(targets, preds, labels=labels)
    per_class_acc = np.divide(
        cm.diagonal(),
        cm.sum(axis=1),
        out=np.zeros(len(labels), dtype=np.float64),
        where=cm.sum(axis=1) != 0,
    )

    out_dir = ensure_dir(
        Path(args.output_dir) if args.output_dir else run_dir / "analysis"
    )
    prefix = f"{args.prefix}_" if args.prefix else ""
    plot_confusion(
        cm,
        per_class_acc,
        out_dir / f"{prefix}confusion_matrix.png",
        title=f"{run_dir.name} - {args.split} ({np.trace(cm) / max(1, cm.sum()):.4f} acc)",
    )
    plot_per_class(
        per_class_acc,
        out_dir / f"{prefix}per_class_accuracy.png",
        title=f"Per-class accuracy - {run_dir.name}",
    )

    correct = np.where(targets == preds)[0]
    errors = np.where(targets != preds)[0]
    error_selection = select_diverse(
        errors, targets, confidences, args.num_errors
    )
    plot_errors(
        dataset,
        error_selection,
        targets,
        preds,
        confidences,
        out_dir / f"{prefix}misclassified.png",
    )

    num_gradcam = max(2, args.num_gradcam)
    num_correct = num_gradcam // 2
    num_wrong = num_gradcam - num_correct
    correct_selection = select_diverse(
        correct, targets, confidences, num_correct
    )
    wrong_selection = select_diverse(
        errors, targets, confidences, num_wrong
    )
    gradcam_selection = np.concatenate([correct_selection, wrong_selection])
    plot_gradcam(
        model,
        dataset,
        gradcam_selection,
        targets,
        preds,
        device,
        out_dir / f"{prefix}gradcam.png",
    )

    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)
    flat_indices = np.argsort(off_diagonal.ravel())[::-1][:10]
    top_confusions = []
    for flat_idx in flat_indices:
        true_idx, pred_idx = np.unravel_index(flat_idx, off_diagonal.shape)
        count = int(off_diagonal[true_idx, pred_idx])
        if count == 0:
            continue
        top_confusions.append(
            {
                "true": CLASS_NAMES[int(true_idx)],
                "predicted": CLASS_NAMES[int(pred_idx)],
                "count": count,
            }
        )

    analysis_summary = {
        "run_dir": str(run_dir),
        "split": args.split,
        "accuracy": float(np.trace(cm) / max(1, cm.sum())),
        "per_class_accuracy": {
            name: float(acc) for name, acc in zip(CLASS_NAMES, per_class_acc)
        },
        "top_confusions": top_confusions,
        "num_errors": int(len(errors)),
    }
    save_json(analysis_summary, out_dir / f"{prefix}analysis.json")
    print(f"Analysis saved to {out_dir.resolve()}")
    print("Top confusions:")
    for item in top_confusions:
        print(f"  {item['true']} -> {item['predicted']}: {item['count']}")


if __name__ == "__main__":
    main()
