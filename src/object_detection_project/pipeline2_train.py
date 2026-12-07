from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import yaml

from object_detection_project.logging_config import configure_logging
from object_detection_project.paths import ensure_directory, require_file
from object_detection_project.yolo import load_yolo_model, normalize_pretrained_model_name

LOGGER = logging.getLogger(__name__)


def validate_dataset_yaml(dataset_yaml: str | Path) -> Path:
    """Validate the minimum YOLO dataset config needed by Ultralytics."""
    yaml_path = require_file(dataset_yaml, "dataset YAML")
    with yaml_path.open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.safe_load(handle) or {}

    missing = [key for key in ("train", "val", "names") if key not in config]
    if missing:
        raise ValueError(f"dataset.yaml is missing required key(s): {', '.join(missing)}")

    names = config["names"]
    if not isinstance(names, (list, dict)) or len(names) == 0:
        raise ValueError("dataset.yaml must define at least one class in 'names'.")

    return yaml_path


def train_custom_model(
    dataset_yaml: str | Path = "configs/dataset.yaml",
    base_model: str = "yolo11n",
    project_dir: str | Path = "runs/train",
    run_name: str = "custom_yolo11",
    epochs: int = 50,
    image_size: int = 640,
    batch_size: int = 16,
    device: str | None = None,
    workers: int = 4,
    patience: int = 20,
    seed: int = 42,
    resume: bool = False,
) -> Path:
    """Train a custom YOLOv11 detector and return the best checkpoint path."""
    yaml_path = validate_dataset_yaml(dataset_yaml)
    project_path = ensure_directory(project_dir)
    weights = normalize_pretrained_model_name(base_model)

    LOGGER.info("Loading base model: %s", weights)
    model = load_yolo_model(weights)

    LOGGER.info("Starting training. Dataset: %s", yaml_path)
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        device=device,
        workers=workers,
        patience=patience,
        seed=seed,
        project=str(project_path),
        name=run_name,
        exist_ok=True,
        resume=resume,
    )

    save_dir = Path(getattr(results, "save_dir", project_path / run_name)).resolve()
    best_model = save_dir / "weights" / "best.pt"
    if not best_model.exists():
        raise FileNotFoundError(
            f"Training finished, but best.pt was not found at {best_model}. "
            "Check the Ultralytics training logs for details."
        )

    LOGGER.info("Training complete. Run artifacts: %s", save_dir)
    LOGGER.info("Best model: %s", best_model)
    return best_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pipeline 2: train a custom YOLOv11 model.")
    parser.add_argument("--data", default="configs/dataset.yaml", help="Path to dataset.yaml.")
    parser.add_argument("--model", default="yolo11n", help="Base YOLOv11 model or weights path.")
    parser.add_argument("--project", default="runs/train", help="Training artifact directory.")
    parser.add_argument("--name", default="custom_yolo11", help="Training run name.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size. Use -1 for auto batch.")
    parser.add_argument("--device", default=None, help="Device such as cpu, cuda, or 0. Auto by default.")
    parser.add_argument("--workers", type=int, default=4, help="Data loader workers.")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted training run.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(verbose=args.verbose)
    best_model = train_custom_model(
        dataset_yaml=args.data,
        base_model=args.model,
        project_dir=args.project,
        run_name=args.name,
        epochs=args.epochs,
        image_size=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        resume=args.resume,
    )
    print(f"Best model saved at: {best_model}")


if __name__ == "__main__":
    main()
