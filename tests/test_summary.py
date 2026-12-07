from pathlib import Path

from object_detection_project.drawing import Detection
from object_detection_project.summary import format_detection_summary


def test_format_detection_summary_counts_classes() -> None:
    detections = [
        Detection(0, "person", 0.91, (1, 2, 3, 4)),
        Detection(0, "person", 0.83, (5, 6, 7, 8)),
        Detection(2, "car", 0.77, (9, 10, 11, 12)),
    ]

    summary = format_detection_summary(Path("images/input.jpg"), detections)

    assert "Total detections: 3" in summary
    assert "  - car: 1" in summary
    assert "  - person: 2" in summary
    assert "person: 0.910 bbox=(1, 2, 3, 4)" in summary


def test_format_detection_summary_handles_no_detections() -> None:
    summary = format_detection_summary(Path("images/input.jpg"), [])

    assert "Total detections: 0" in summary
    assert "No objects detected." in summary
