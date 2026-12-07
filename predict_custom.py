from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from object_detection_project.predict_custom import main, predict_with_custom_model


if __name__ == "__main__":
    main()
