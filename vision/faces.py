"""Image helpers shared by labelling, training and inference.

Face crops are always cut the same way (square, with a margin), so the CNN
sees the same kind of picture when it trains and when it is used.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np

import config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: Path, recursive: bool = False) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    pattern = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(
        p for p in pattern
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
    )


def read_image(path: Path) -> np.ndarray | None:
    """Read an image as BGR (works with non-English characters in the path)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return decode_image(data.tobytes())


def decode_image(data: bytes) -> np.ndarray | None:
    """Image bytes -> BGR array, or None if it isn't an image we can read."""
    if not data:
        return None
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img if img is not None else _decode_with_pillow(data)


_heif_ready = False


def _decode_with_pillow(data: bytes) -> np.ndarray | None:
    """Formats OpenCV can't open, mainly iPhone photos (HEIC); also AVIF and GIF."""
    global _heif_ready
    from PIL import Image, ImageOps

    if not _heif_ready:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            pass
        _heif_ready = True
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")   # turn it the way the phone held it
            return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def write_image(path: Path, img: np.ndarray, quality: int = 92) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"Could not encode image as {ext}")
    buf.tofile(str(path))


def square_box(box, img_w: int, img_h: int, margin: float | None = None) -> tuple[int, int, int, int]:
    """Turn a face box into a square box with a margin, clipped to the image."""
    margin = config.FACE_MARGIN if margin is None else margin
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    nx1 = int(round(max(0.0, cx - side / 2)))
    ny1 = int(round(max(0.0, cy - side / 2)))
    nx2 = int(round(min(float(img_w), cx + side / 2)))
    ny2 = int(round(min(float(img_h), cy + side / 2)))
    return nx1, ny1, nx2, ny2


def crop_face(img: np.ndarray, box, margin: float | None = None) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = square_box(box, w, h, margin)
    return img[y1:y2, x1:x2].copy()


def sharpness(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_good_crop(crop: np.ndarray) -> bool:
    """Skip faces that are too small or too blurry to be useful training data."""
    if crop is None or crop.size == 0:
        return False
    if min(crop.shape[:2]) < config.MIN_FACE_SIZE:
        return False
    return sharpness(crop) >= config.MIN_SHARPNESS


def box_area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
