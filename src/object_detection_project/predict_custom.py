from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2

from object_detection_project.drawing import draw_detections, extract_detections, save_annotated_image
from object_detection_project.logging_config import configure_logging
from object_detection_project.paths import ensure_directory, require_file, require_image
from object_detection_project.summary import format_detection_summary
from object_detection_project.yolo import load_yolo_model

LOGGER = logging.getLogger(__name__)


def predict_with_custom_model(
    weights: str | Path = "runs/train/custom_yolo11/weights/best.pt",
    image_path: str | Path = "images/room.jpg",
    output_dir: str | Path = "outputs",
    confidence: float = 0.25,
    image_size: int = 640,
    device: str | None = None,
) -> Path:
    """Run inference using a trained custom YOLO model checkpoint."""
    weights_path = require_file(weights, "model weights")
    image_file = require_image(image_path)
    output_directory = ensure_directory(output_dir)

    LOGGER.info("Loading custom model: %s", weights_path)
    model = load_yolo_model(weights_path)

    image = cv2.imread(str(image_file))
    if image is None:
        raise ValueError(f"OpenCV failed to read image: {image_file}")

    LOGGER.info("Running custom-model prediction on %s", image_file)
    results = model.predict(
        source=image,
        conf=confidence,
        imgsz=image_size,
        device=device,
        verbose=False,
    )
    result = results[0]
    names = {int(key): str(value) for key, value in result.names.items()}
    detections = extract_detections(result, names)

    annotated = draw_detections(image, detections)
    output_path = save_annotated_image(annotated, image_file, output_directory)

    print(format_detection_summary(image_file, detections))
    LOGGER.info("Annotated prediction saved to %s", output_path)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict with a trained YOLOv11 custom model.")
    parser.add_argument("--weights", default="runs/train/custom_yolo11/weights/best.pt")
    parser.add_argument("--image", default="images/room.jpg")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(verbose=args.verbose)
    predict_with_custom_model(
        weights=args.weights,
        image_path=args.image,
        output_dir=args.output_dir,
        confidence=args.conf,
        image_size=args.imgsz,
        device=args.device,
    )


if __name__ == "__main__":
    main()
