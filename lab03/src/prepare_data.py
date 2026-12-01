from __future__ import annotations

import argparse
from pathlib import Path

from torchvision import datasets

from .data import ensure_split
from .utils import DEFAULT_DATA_DIR, DEFAULT_SPLIT_FILE, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CIFAR-10 and the 8:2 split")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--split-file", type=str, default=str(DEFAULT_SPLIT_FILE))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = ensure_dir(args.data_dir)
    split_file = Path(args.split_file)
    split_data = ensure_split(
        data_dir=data_dir,
        split_file=split_file,
        seed=args.seed,
        val_size=args.val_size,
        download=True,
    )
    datasets.CIFAR10(root=str(data_dir), train=False, download=True)

    print(f"Data directory: {data_dir.resolve()}")
    print(f"Split file: {split_file.resolve()}")
    print(
        f"Train: {split_data['num_train']} | "
        f"Val: {split_data['num_val']} | Test: {split_data['num_test']}"
    )
    print("Per-class train counts:", split_data["class_counts"]["train"])
    print("Per-class val counts:  ", split_data["class_counts"]["val"])


if __name__ == "__main__":
    main()
