from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from .data import CIFAR10Split, get_transforms
from .engine import evaluate, load_checkpoint
from .models import build_model
from .utils import (
    CLASS_NAMES,
    DEFAULT_DATA_DIR,
    DEFAULT_SPLIT_FILE,
    get_device,
    resolve_path,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved CIFAR-10 model")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--tta", action="store_true", help="Average original and hflip logits")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--split-file", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def save_confusion_matrix(path: Path, cm: np.ndarray) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *CLASS_NAMES])
        for name, row in zip(CLASS_NAMES, cm):
            writer.writerow([name, *row.tolist()])


def save_per_class(path: Path, metrics: dict[str, Any]) -> None:
    fields = [
        "class",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "support",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, name in enumerate(CLASS_NAMES):
            writer.writerow(
                {
                    "class": name,
                    "accuracy": round(float(metrics["per_class_accuracy"][i]), 6),
                    "precision": round(float(metrics["per_class_precision"][i]), 6),
                    "recall": round(float(metrics["per_class_recall"][i]), 6),
                    "f1": round(float(metrics["per_class_f1"][i]), 6),
                    "support": int(metrics["support"][i]),
                }
            )


def save_predictions(
    path: Path,
    indices: np.ndarray,
    targets: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
) -> None:
    fields = [
        "index",
        "target",
        "prediction",
        "confidence",
        "correct",
        *[f"p_{name}" for name in CLASS_NAMES],
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx, target, pred, prob in zip(indices, targets, preds, probs):
            row = {
                "index": int(idx),
                "target": int(target),
                "prediction": int(pred),
                "confidence": round(float(prob[pred]), 6),
                "correct": int(target == pred),
            }
            for class_idx, name in enumerate(CLASS_NAMES):
                row[f"p_{name}"] = round(float(prob[class_idx]), 6)
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    run_dir = resolve_path(args.run_dir)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = run_dir / checkpoint_path

    device = get_device(args.device)
    set_seed(42)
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
    num_workers = int(args.num_workers)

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
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    use_amp = bool(training_cfg.get("amp", True)) and device.type == "cuda"
    result = evaluate(
        model=model,
        loader=loader,
        criterion=None,
        device=device,
        use_amp=use_amp,
        tta=args.tta,
        desc=f"{args.split}{' tta' if args.tta else ''}",
        return_predictions=True,
    )

    targets = result["targets"].astype(np.int64)
    preds = result["predictions"].astype(np.int64)
    probs = result["probabilities"]
    indices = result["indices"].astype(np.int64)

    labels = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(targets, preds, labels=labels)
    per_class_accuracy = np.divide(
        cm.diagonal(),
        cm.sum(axis=1),
        out=np.zeros(len(labels), dtype=np.float64),
        where=cm.sum(axis=1) != 0,
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, preds, labels=labels, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        targets, preds, labels=labels, average="macro", zero_division=0
    )
    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            targets, preds, labels=labels, average="weighted", zero_division=0
        )
    )

    suffix = "_tta" if args.tta else ""
    metrics: dict[str, Any] = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "split": args.split,
        "tta": bool(args.tta),
        "num_samples": int(len(targets)),
        "accuracy": float((targets == preds).mean()),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "per_class_accuracy": per_class_accuracy.tolist(),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "support": support.tolist(),
        "class_names": CLASS_NAMES,
        "confusion_matrix": cm.tolist(),
    }
    save_json(metrics, run_dir / f"{args.split}_metrics{suffix}.json")
    save_confusion_matrix(run_dir / f"confusion_matrix_{args.split}{suffix}.csv", cm)
    save_per_class(run_dir / f"per_class_{args.split}{suffix}.csv", metrics)
    save_predictions(
        run_dir / f"predictions_{args.split}{suffix}.csv",
        indices=indices,
        targets=targets,
        preds=preds,
        probs=probs,
    )

    print(
        f"{args.split.upper()}{' + TTA' if args.tta else ''}: "
        f"accuracy={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} n={metrics['num_samples']}"
    )
    for name, acc, p, r, f in zip(
        CLASS_NAMES, per_class_accuracy, precision, recall, f1
    ):
        print(
            f"  {name:<10s} acc={acc:.4f} precision={p:.4f} "
            f"recall={r:.4f} f1={f:.4f}"
        )
    print(f"Saved metrics to {run_dir}")


if __name__ == "__main__":
    main()
