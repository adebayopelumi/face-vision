import cv2
import numpy as np


def noise_face(seed: int, size: int = 96) -> np.ndarray:
    """A sharp random image: passes the 'big and sharp enough' checks for face crops."""
    return np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)


def pattern_face(kind: str, seed: int, size: int = 120) -> np.ndarray:
    """Synthetic 'people': each kind is a different texture/colour the CNN can learn to tell apart."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    period = int(rng.integers(10, 16))
    phase = int(rng.integers(0, period))
    idx = (np.arange(size) + phase) // (period // 2) % 2
    if kind == "Alpha":      # horizontal red stripes
        img[idx.astype(bool), :] = (40, 40, 220)
    elif kind == "Beta":     # vertical green stripes
        img[:, idx.astype(bool)] = (40, 200, 40)
    else:                    # blue checkerboard
        img[np.add.outer(idx, idx) % 2 == 1] = (220, 60, 30)
    img = cv2.add(img, rng.integers(0, 40, img.shape, dtype=np.uint8))
    return img


def jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()
