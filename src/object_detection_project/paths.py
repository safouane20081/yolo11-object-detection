from __future__ import annotations

from pathlib import Path


IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if needed and return its resolved path."""
    directory = Path(path).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def require_file(path: str | Path, description: str = "file") -> Path:
    """Return a resolved file path or raise a clear exception."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{description.capitalize()} not found: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"{description.capitalize()} path is not a file: {resolved}")
    return resolved


def require_image(path: str | Path) -> Path:
    """Validate that a path points to a supported image file."""
    image_path = require_file(path, "image")
    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(IMAGE_EXTENSIONS))
        raise ValueError(f"Unsupported image extension '{image_path.suffix}'. Use one of: {allowed}")
    return image_path
