from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm


def build_optimizer(model: nn.Module, training_cfg: dict[str, Any]) -> AdamW:
    weight_decay = float(training_cfg.get("weight_decay", 0.01))

    if hasattr(model, "fc") and training_cfg.get("lr_backbone") is not None:
        backbone_params = [
            p for n, p in model.named_parameters() if not n.startswith("fc.")
        ]
        head_params = list(model.fc.parameters())
        groups = [
            {
                "params": backbone_params,
                "lr": float(training_cfg["lr_backbone"]),
                "weight_decay": weight_decay,
            },
            {
                "params": head_params,
                "lr": float(training_cfg["lr_head"]),
                "weight_decay": float(
                    training_cfg.get("weight_decay_head", weight_decay)
                ),
            },
        ]
    else:
        groups = [
            {
                "params": model.parameters(),
                "lr": float(training_cfg.get("lr", 1e-3)),
                "weight_decay": weight_decay,
            }
        ]

    return AdamW(groups, betas=(0.9, 0.999))


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int = 2,
    eta_min: float = 1e-6,
) -> torch.optim.lr_scheduler._LRScheduler:
    warmup_epochs = max(0, min(int(warmup_epochs), max(0, epochs - 1)))
    if warmup_epochs > 0:
        warmup = LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs - warmup_epochs),
            eta_min=eta_min,
        )
        return SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )
    return CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=eta_min)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool = True,
    grad_clip: float | None = None,
    max_batches: int | None = None,
    desc: str = "train",
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    start = time.perf_counter()

    progress = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for batch_idx, (images, targets, _) in enumerate(progress):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp
        ):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        if grad_clip is not None and grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.size(0)
        total_loss += loss.detach().float().item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_samples += batch_size

        progress.set_postfix(
            loss=f"{total_loss / max(1, total_samples):.4f}",
            acc=f"{total_correct / max(1, total_samples):.4f}",
        )

    elapsed = time.perf_counter() - start
    progress.close()
    return (
        total_loss / max(1, total_samples),
        total_correct / max(1, total_samples),
        elapsed,
    )


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module | None,
    device: torch.device,
    use_amp: bool = True,
    tta: bool = False,
    max_batches: int | None = None,
    desc: str = "eval",
    return_predictions: bool = False,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []

    progress = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for batch_idx, (images, targets, indices) in enumerate(progress):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp
        ):
            logits = model(images)
            if tta:
                logits = (logits + model(torch.flip(images, dims=[3]))) / 2.0
            loss = criterion(logits, targets) if criterion is not None else None

        probs = torch.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)
        batch_size = targets.size(0)

        if loss is not None:
            total_loss += loss.detach().float().item() * batch_size
        total_correct += (preds == targets).sum().item()
        total_samples += batch_size

        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_indices.append(indices.cpu().numpy())
        if return_predictions:
            all_probs.append(probs.cpu().numpy())

        progress.set_postfix(
            acc=f"{total_correct / max(1, total_samples):.4f}",
            loss=f"{total_loss / max(1, total_samples):.4f}"
            if criterion is not None
            else "n/a",
        )

    progress.close()
    result: dict[str, Any] = {
        "loss": total_loss / max(1, total_samples) if criterion is not None else None,
        "accuracy": total_correct / max(1, total_samples),
        "num_samples": total_samples,
        "targets": np.concatenate(all_targets) if all_targets else np.array([]),
        "predictions": np.concatenate(all_preds) if all_preds else np.array([]),
        "indices": np.concatenate(all_indices) if all_indices else np.array([]),
    }
    if return_predictions:
        result["probabilities"] = (
            np.concatenate(all_probs) if all_probs else np.empty((0, 10))
        )
    return result


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: dict[str, Any],
    epoch: int,
    val_accuracy: float,
    val_loss: float,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    checkpoint = {
        "model_state": model.state_dict(),
        "config": config,
        "epoch": int(epoch),
        "val_accuracy": float(val_accuracy),
        "val_loss": float(val_loss),
    }
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    path: str | Path, device: torch.device
) -> dict[str, Any]:
    checkpoint = torch.load(
        str(path), map_location=device, weights_only=False
    )
    return checkpoint


def current_lrs(optimizer: torch.optim.Optimizer) -> list[float]:
    return [float(group["lr"]) for group in optimizer.param_groups]
