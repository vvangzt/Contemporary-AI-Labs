from __future__ import annotations

import argparse
import csv
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from .data import build_dataloaders, ensure_split
from .engine import (
    build_optimizer,
    build_scheduler,
    current_lrs,
    evaluate,
    load_checkpoint,
    save_checkpoint,
    train_one_epoch,
)
from .models import build_model
from .utils import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SPLIT_FILE,
    count_parameters,
    ensure_dir,
    format_seconds,
    get_device,
    load_yaml,
    resolve_path,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 classifier")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--split-file", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def setup_logger(log_path: Path, name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def write_history(history: list[dict[str, Any]], path: Path) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    experiment = str(cfg.get("experiment") or Path(args.config).stem)
    seed = int(cfg.get("seed", 42))
    data_dir = resolve_path(args.data_dir or cfg.get("data_dir", DEFAULT_DATA_DIR))
    split_file = resolve_path(
        args.split_file or cfg.get("split_file", DEFAULT_SPLIT_FILE)
    )
    output_dir = resolve_path(
        args.output_dir or cfg.get("output_dir", DEFAULT_OUTPUT_DIR)
    )
    if args.smoke_test:
        output_dir = output_dir / "smoke"
        experiment = f"{experiment}_smoke"

    run_dir = ensure_dir(output_dir / experiment)
    if not args.overwrite and not args.smoke_test:
        existing = [run_dir / "history.csv", run_dir / "best.pt"]
        if any(path.exists() for path in existing):
            raise SystemExit(
                f"Run directory already contains results: {run_dir}\n"
                "Use --overwrite to replace it or choose another experiment name."
            )

    logger = setup_logger(run_dir / "train.log", f"train.{experiment}")
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    set_seed(seed)
    device = get_device(args.device)
    model_cfg = cfg["model"]
    training_cfg = cfg["training"]

    max_epochs = int(
        args.max_epochs
        or (1 if args.smoke_test else training_cfg.get("epochs", 40))
    )
    batch_size = int(training_cfg.get("batch_size", 128))
    num_workers = int(
        training_cfg.get("num_workers", 4) if not args.smoke_test else 0
    )
    strong_aug = bool(training_cfg.get("strong_aug", False))
    label_smoothing = float(training_cfg.get("label_smoothing", 0.0))
    use_amp = bool(training_cfg.get("amp", True)) and device.type == "cuda"
    grad_clip = training_cfg.get("grad_clip", 1.0)
    patience = int(training_cfg.get("early_stopping_patience", 8))
    min_delta = float(training_cfg.get("early_stopping_min_delta", 1e-4))

    logger.info("=" * 70)
    logger.info("Experiment: %s", experiment)
    logger.info("Config: %s", Path(args.config).resolve())
    logger.info("Device: %s", device)
    logger.info("Seed: %d", seed)
    logger.info("Split file: %s", split_file)
    logger.info(
        "Model: %s | strong_aug=%s | label_smoothing=%.2f | amp=%s",
        model_cfg.get("name"),
        strong_aug,
        label_smoothing,
        use_amp,
    )

    split_data = ensure_split(
        data_dir=data_dir,
        split_file=split_file,
        seed=seed,
        val_size=float(cfg.get("val_size", 0.2)),
        download=True,
    )
    logger.info(
        "Data: train=%d, val=%d, test=%d",
        split_data["num_train"],
        split_data["num_val"],
        split_data["num_test"],
    )

    loaders, datasets_dict = build_dataloaders(
        data_dir=data_dir,
        split_file=split_file,
        batch_size=batch_size,
        num_workers=num_workers,
        strong_aug=strong_aug,
        seed=seed,
        download=True,
    )

    model = build_model(model_cfg).to(device)
    logger.info("Parameters: %s", f"{count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = build_optimizer(model, training_cfg)
    scheduler = build_scheduler(
        optimizer,
        epochs=max_epochs,
        warmup_epochs=int(training_cfg.get("warmup_epochs", 2)),
        eta_min=float(training_cfg.get("eta_min", 1e-6)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    start = time.perf_counter()
    max_batches = 2 if args.smoke_test else None

    for epoch in range(max_epochs):
        train_loss, train_acc, train_seconds = train_one_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_clip=grad_clip,
            max_batches=max_batches,
            desc=f"train {epoch + 1}/{max_epochs}",
        )
        val_result = evaluate(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            max_batches=max_batches,
            desc=f"val   {epoch + 1}/{max_epochs}",
        )
        val_loss = float(val_result["loss"])
        val_acc = float(val_result["accuracy"])
        lrs = current_lrs(optimizer)
        scheduler.step()

        row = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr_backbone": round(lrs[0], 8),
            "lr_head": round(lrs[-1], 8),
            "train_seconds": round(train_seconds, 2),
        }
        history.append(row)
        write_history(history, run_dir / "history.csv")

        improved = val_acc > best_val_acc + min_delta
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            save_checkpoint(
                run_dir / "best.pt",
                model=model,
                config=cfg,
                epoch=epoch + 1,
                val_accuracy=val_acc,
                val_loss=val_loss,
            )
            marker = " *"
        else:
            epochs_without_improvement += 1
            marker = ""

        logger.info(
            "epoch %02d | train loss %.4f acc %.4f | val loss %.4f acc %.4f | "
            "lr %.2e/%.2e | %s%s",
            epoch + 1,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            lrs[0],
            lrs[-1],
            format_seconds(train_seconds),
            marker,
        )

        if not args.smoke_test and epochs_without_improvement >= patience:
            logger.info(
                "Early stopping at epoch %d (best epoch %d, val acc %.4f)",
                epoch + 1,
                best_epoch,
                best_val_acc,
            )
            break

    elapsed = time.perf_counter() - start
    save_checkpoint(
        run_dir / "last.pt",
        model=model,
        config=cfg,
        epoch=len(history),
        val_accuracy=float(history[-1]["val_acc"]) if history else -1.0,
        val_loss=float(history[-1]["val_loss"]) if history else -1.0,
    )

    best_checkpoint_path = run_dir / "best.pt"
    if best_checkpoint_path.exists():
        checkpoint = load_checkpoint(best_checkpoint_path, device)
        model.load_state_dict(checkpoint["model_state"])

    summary = {
        "experiment": experiment,
        "config": str(Path(args.config).resolve()),
        "seed": seed,
        "device": str(device),
        "model": model_cfg.get("name"),
        "parameters": count_parameters(model),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "best_val_loss": best_val_loss,
        "elapsed_seconds": elapsed,
        "elapsed": format_seconds(elapsed),
    }
    save_json(summary, run_dir / "summary.json")
    logger.info("-" * 70)
    logger.info(
        "Finished: best epoch %d, val acc %.4f, elapsed %s",
        best_epoch,
        best_val_acc,
        format_seconds(elapsed),
    )
    logger.info("Run directory: %s", run_dir.resolve())


if __name__ == "__main__":
    mp.freeze_support()
    main()
