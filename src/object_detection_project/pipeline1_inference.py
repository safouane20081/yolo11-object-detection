from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2

from object_detection_project.drawing import draw_detections, extract_detections, save_annotated_image
from object_detection_project.logging_config import configure_logging
from object_detection_project.paths import ensure_directory, require_image
from object_detection_project.summary import format_detection_summary
from object_detection_project.yolo import load_yolo_model, normalize_pretrained_model_name

LOGGER = logging.getLogger(__name__)


def run_pretrained_inference(
    image_path: str | Path,
    output_dir: str | Path = "outputs",
    model_name: str = "yolo11n",
    confidence: float = 0.25,
    image_size: int = 640,
    device: str | None = None,
) -> Path:
    """Run pre-trained YOLOv11 inference on one image and save an annotated copy."""
    image_file = require_image(image_path)
    output_directory = ensure_directory(output_dir)
    weights = normalize_pretrained_model_name(model_name)

    LOGGER.info("Loading pre-trained YOLO model: %s", weights)
    model = load_yolo_model(weights)

    image = cv2.imread(str(image_file))
    if image is None:
        raise ValueError(f"OpenCV failed to read image: {image_file}")

    LOGGER.info("Running inference on %s", image_file)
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
    LOGGER.info("Annotated image saved to %s", output_path)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pipeline 1: pre-trained YOLOv11 inference.")
    parser.add_argument("--image", default="images/room.jpg", help="Image path inside images/ or elsewhere.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for annotated output images.")
    parser.add_argument(
        "--model",
        default="yolo11n",
        help="Pre-trained YOLOv11 variant or weights path, for example yolo11n or yolo11s.pt.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default=None, help="Device such as cpu, cuda, or 0. Auto by default.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(verbose=args.verbose)
    run_pretrained_inference(
        image_path=args.image,
        output_dir=args.output_dir,
        model_name=args.model,
        confidence=args.conf,
        image_size=args.imgsz,
        device=args.device,
    )


if __name__ == "__main__":
    main()
