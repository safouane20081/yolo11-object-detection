from __future__ import annotations

from collections import Counter
from pathlib import Path

from object_detection_project.drawing import Detection


def format_detection_summary(image_path: Path, detections: list[Detection]) -> str:
    """Build a readable terminal summary for one image."""
    lines = [
        "",
        "Detection Summary",
        f"Image: {image_path}",
        f"Total detections: {len(detections)}",
    ]
    if not detections:
        lines.append("No objects detected.")
        return "\n".join(lines)

    counts = Counter(detection.class_name for detection in detections)
    lines.append("Detections per class:")
    for class_name, count in sorted(counts.items()):
        lines.append(f"  - {class_name}: {count}")

    lines.append("Detections:")
    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        lines.append(
            "  - "
            f"{detection.class_name}: {detection.confidence:.3f} "
            f"bbox=({x1}, {y1}, {x2}, {y2})"
        )
    return "\n".join(lines)
