from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """Serializable detection item extracted from an Ultralytics result."""

    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[int, int, int, int]


def color_for_class(class_id: int) -> tuple[int, int, int]:
    """Generate a stable, high-contrast BGR color for a class id."""
    hue = (class_id * 37) % 180
    color = np.uint8([[[hue, 210, 255]]])
    bgr = cv2.cvtColor(color, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def extract_detections(result: object, names: Mapping[int, str]) -> list[Detection]:
    """Convert Ultralytics boxes into plain Python detection records."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    detections: list[Detection] = []
    for index in range(len(boxes)):
        class_id = int(boxes.cls[index].detach().cpu().item())
        confidence = float(boxes.conf[index].detach().cpu().item())
        x1, y1, x2, y2 = boxes.xyxy[index].detach().cpu().numpy().round().astype(int).tolist()
        detections.append(
            Detection(
                class_id=class_id,
                class_name=names.get(class_id, f"class_{class_id}"),
                confidence=confidence,
                xyxy=(x1, y1, x2, y2),
            )
        )
    return detections


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draw bounding boxes, labels, and confidence scores on an image."""
    annotated = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        color = color_for_class(detection.class_id)
        label = f"{detection.class_name} {detection.confidence:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (text_width, text_height), baseline = cv2.getTextSize(label, font, 0.6, 2)
        label_y1 = max(0, y1 - text_height - baseline - 6)
        label_y2 = max(text_height + baseline + 6, y1)
        cv2.rectangle(annotated, (x1, label_y1), (x1 + text_width + 8, label_y2), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, label_y2 - baseline - 4),
            font,
            0.6,
            (255, 255, 255),
            2,
            lineType=cv2.LINE_AA,
        )

    return annotated


def save_annotated_image(image: np.ndarray, source_image: Path, output_dir: Path) -> Path:
    """Save an annotated image using a deterministic output filename."""
    output_path = output_dir / f"{source_image.stem}_annotated{source_image.suffix}"
    ok = cv2.imwrite(str(output_path), image)
    if not ok:
        raise OSError(f"OpenCV failed to write annotated image: {output_path}")
    return output_path
