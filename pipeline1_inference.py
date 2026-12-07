from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from object_detection_project.pipeline1_inference import main, run_pretrained_inference


if __name__ == "__main__":
    main()
