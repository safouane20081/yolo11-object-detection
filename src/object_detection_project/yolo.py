from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CACHE_DIR = _PROJECT_ROOT / ".cache"
_ULTRALYTICS_CONFIG_DIR = _CACHE_DIR / "ultralytics"
_TORCH_HOME = _CACHE_DIR / "torch"
_ULTRALYTICS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
_TORCH_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_ULTRALYTICS_CONFIG_DIR))
os.environ.setdefault("TORCH_HOME", str(_TORCH_HOME))

from ultralytics import YOLO


def normalize_pretrained_model_name(model_name: str) -> str:
    """Accept yolo11n or yolo11n.pt style names and return a weights filename."""
    clean_name = model_name.strip()
    if not clean_name:
        raise ValueError("Model name cannot be empty.")
    return clean_name if clean_name.endswith(".pt") else f"{clean_name}.pt"


def load_yolo_model(weights: str | Path) -> YOLO:
    """Load a YOLO model with a clear error when weights cannot be resolved."""
    try:
        return YOLO(str(weights))
    except Exception as exc:
        raise RuntimeError(
            "Failed to load YOLO weights. Check that the model name/path is valid and "
            "that Ultralytics can download pre-trained weights if they are not local."
        ) from exc
