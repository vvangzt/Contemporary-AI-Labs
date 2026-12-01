from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import yaml

from .utils import PROJECT_ROOT, load_json, resolve_path, save_json


def read_history(path: Path) -> list[dict[str, float]]:
    with open(path, "r", encoding="utf-8") as f:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(f)
        ]


def accuracy_at_epoch(history: list[dict[str, float]], epoch: int) -> float | None:
    for row in history:
        if int(row["epoch"]) == epoch:
            return row["val_acc"]
    return None


def collect_run(run_dir: Path) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    history_path = run_dir / "history.csv"
    if not summary_path.exists() or not history_path.exists():
        raise FileNotFoundError(f"Missing summary/history in {run_dir}")

    summary = load_json(summary_path)
    history = read_history(history_path)
    with open(run_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    result: dict[str, Any] = {
        "experiment": summary.get("experiment", run_dir.name),
        "model": cfg.get("model", {}).get("name"),
        "parameters": summary.get("parameters"),
        "best_epoch": summary.get("best_epoch"),
        "epochs_completed": summary.get("epochs_completed"),
        "best_val_accuracy": summary.get("best_val_accuracy"),
        "elapsed": summary.get("elapsed"),
        "strong_aug": cfg.get("training", {}).get("strong_aug", False),
        "label_smoothing": cfg.get("training", {}).get("label_smoothing", 0.0),
        "val_acc_epoch_20": accuracy_at_epoch(history, 20),
        "val_acc_epoch_40": accuracy_at_epoch(history, 40),
        "val_acc_epoch_60": accuracy_at_epoch(history, 60),
    }

    for key, filename in [
        ("test_accuracy", "test_metrics.json"),
        ("test_accuracy_tta", "test_metrics_tta.json"),
    ]:
        metrics_path = run_dir / filename
        if metrics_path.exists():
            metrics = load_json(metrics_path)
            result[key] = metrics.get("accuracy")
            result[f"{key}_macro_f1"] = metrics.get("macro_f1")

    return result


def markdown_table(rows: list[dict[str, Any]]) -> str:
    columns = [
        ("实验", "experiment"),
        ("模型", "model"),
        ("参数量", "parameters"),
        ("最佳轮", "best_epoch"),
        ("完成轮", "epochs_completed"),
        ("最佳验证", "best_val_accuracy"),
        ("E20验证", "val_acc_epoch_20"),
        ("E40验证", "val_acc_epoch_40"),
        ("E60验证", "val_acc_epoch_60"),
        ("测试", "test_accuracy"),
        ("测试+TTA", "test_accuracy_tta"),
        ("耗时", "elapsed"),
    ]
    lines = [
        "| " + " | ".join(label for label, _ in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = []
        for _, key in columns:
            value = row.get(key)
            if key in {"best_val_accuracy", "val_acc_epoch_20", "val_acc_epoch_40", "val_acc_epoch_60", "test_accuracy", "test_accuracy_tta"}:
                values.append(f"{value:.4f}" if value is not None else "-")
            elif key == "parameters":
                values.append(f"{int(value):,}" if value is not None else "-")
            else:
                values.append(str(value) if value is not None else "-")
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize experiment results")
    parser.add_argument("--run-dirs", nargs="+", default=None)
    parser.add_argument(
        "--output-json", type=str, default="outputs/results_summary.json"
    )
    parser.add_argument(
        "--output-md", type=str, default="outputs/results_summary.md"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_dirs:
        run_dirs = [resolve_path(path) for path in args.run_dirs]
    else:
        run_dirs = sorted(
            path.parent
            for path in (PROJECT_ROOT / "outputs" / "runs").glob("*/summary.json")
        )

    rows = [collect_run(path) for path in run_dirs]
    rows.sort(key=lambda row: row["experiment"])
    table = markdown_table(rows)
    print(table)

    save_json(rows, args.output_json)
    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(table + "\n", encoding="utf-8")
    print(f"\nSaved {output_md} and {args.output_json}")


if __name__ == "__main__":
    main()
