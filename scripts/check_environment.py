from __future__ import annotations

import platform


def main() -> None:
    import cv2
    import torch
    import ultralytics

    print(f"Python: {platform.python_version()}")
    print(f"Platform: {platform.platform()}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
