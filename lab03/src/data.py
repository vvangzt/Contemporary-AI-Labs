from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .utils import (
    CIFAR_MEAN,
    CIFAR_STD,
    CLASS_NAMES,
    DEFAULT_DATA_DIR,
    DEFAULT_SPLIT_FILE,
    ensure_dir,
    load_json,
    make_generator,
    save_json,
    seed_worker,
)


class CIFAR10Split(Dataset):
    """CIFAR-10 split backed by a fixed JSON index file."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        transform: transforms.Compose | None,
        split_file: str | Path = DEFAULT_SPLIT_FILE,
        download: bool = False,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")

        self.root = Path(root)
        self.split = split
        self.transform = transform

        if split in {"train", "val"}:
            base = datasets.CIFAR10(
                root=str(self.root), train=True, download=download
            )
            split_data = load_json(split_file)
            indices = np.asarray(split_data[f"{split}_indices"], dtype=np.int64)
            self.images = base.data[indices]
            self.targets = np.asarray(base.targets, dtype=np.int64)[indices]
            self.indices = indices
        else:
            base = datasets.CIFAR10(
                root=str(self.root), train=False, download=download
            )
            self.images = base.data
            self.targets = np.asarray(base.targets, dtype=np.int64)
            self.indices = np.arange(len(self.targets), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image = Image.fromarray(self.images[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.targets[index]), index

    def raw_image(self, index: int) -> Image.Image:
        return Image.fromarray(self.images[index])


def get_transforms(strong_aug: bool = False) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform).

    RandomErasing is placed after ToTensor and before Normalize so that the
    erased region is a black patch in pixel space rather than a value on the
    normalized scale.
    """

    normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)

    if strong_aug:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.RandAugment(num_ops=2, magnitude=9),
                transforms.ToTensor(),
                transforms.RandomErasing(
                    p=0.25, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0
                ),
                normalize,
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )

    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


def create_split(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    split_file: str | Path = DEFAULT_SPLIT_FILE,
    seed: int = 42,
    val_size: float = 0.2,
    download: bool = True,
) -> dict[str, Any]:
    """Create a stratified 8:2 train/val split and save the exact indices."""

    data_dir = ensure_dir(data_dir)
    split_file = Path(split_file)
    ensure_dir(split_file.parent)

    base = datasets.CIFAR10(
        root=str(data_dir), train=True, download=download
    )
    targets = np.asarray(base.targets, dtype=np.int64)
    all_indices = np.arange(len(targets), dtype=np.int64)

    train_indices, val_indices = train_test_split(
        all_indices,
        test_size=val_size,
        random_state=seed,
        stratify=targets,
        shuffle=True,
    )

    split_data = {
        "seed": seed,
        "val_size": val_size,
        "num_train": int(len(train_indices)),
        "num_val": int(len(val_indices)),
        "num_test": 10000,
        "train_indices": train_indices.tolist(),
        "val_indices": val_indices.tolist(),
        "class_names": CLASS_NAMES,
        "class_counts": {
            "train": np.bincount(targets[train_indices], minlength=10).tolist(),
            "val": np.bincount(targets[val_indices], minlength=10).tolist(),
            "test": None,
        },
        "source": "CIFAR-10 official train split (50,000 images)",
    }
    save_json(split_data, split_file)
    return split_data


def ensure_split(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    split_file: str | Path = DEFAULT_SPLIT_FILE,
    seed: int = 42,
    val_size: float = 0.2,
    download: bool = True,
) -> dict[str, Any]:
    split_file = Path(split_file)
    if split_file.exists():
        return load_json(split_file)
    return create_split(
        data_dir=data_dir,
        split_file=split_file,
        seed=seed,
        val_size=val_size,
        download=download,
    )


def build_datasets(
    data_dir: str | Path,
    split_file: str | Path,
    strong_aug: bool = False,
    download: bool = False,
) -> dict[str, CIFAR10Split]:
    train_transform, eval_transform = get_transforms(strong_aug=strong_aug)
    datasets_dict = {
        "train": CIFAR10Split(
            root=data_dir,
            split="train",
            transform=train_transform,
            split_file=split_file,
            download=download,
        ),
        "val": CIFAR10Split(
            root=data_dir,
            split="val",
            transform=eval_transform,
            split_file=split_file,
            download=download,
        ),
        "test": CIFAR10Split(
            root=data_dir,
            split="test",
            transform=eval_transform,
            split_file=split_file,
            download=download,
        ),
    }
    return datasets_dict


def build_dataloaders(
    data_dir: str | Path,
    split_file: str | Path,
    batch_size: int = 128,
    num_workers: int = 4,
    strong_aug: bool = False,
    seed: int = 42,
    download: bool = False,
) -> tuple[dict[str, DataLoader], dict[str, CIFAR10Split]]:
    datasets_dict = build_datasets(
        data_dir=data_dir,
        split_file=split_file,
        strong_aug=strong_aug,
        download=download,
    )
    generator = make_generator(seed)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "generator": generator,
        "persistent_workers": num_workers > 0,
    }
    loaders = {
        "train": DataLoader(
            datasets_dict["train"], shuffle=True, drop_last=True, **common
        ),
        "val": DataLoader(datasets_dict["val"], shuffle=False, drop_last=False, **common),
        "test": DataLoader(datasets_dict["test"], shuffle=False, drop_last=False, **common),
    }
    return loaders, datasets_dict
