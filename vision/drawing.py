"""Draw boxes and labels onto an image."""
from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
KNOWN_COLOR = (146, 217, 0)      # the app's green #00d992 (BGR)
UNKNOWN_COLOR = (40, 40, 220)    # red
OBJECT_COLOR = (200, 120, 30)    # blue
WHITE, DARK = (255, 255, 255), (16, 16, 16)


def text_scale(img: np.ndarray) -> float:
    """Text size grows with the image, so labels stay readable on 12-megapixel phone photos."""
    return float(np.clip(max(img.shape[:2]) / 1300, 0.45, 6.0))


def _text_thickness(scale: float) -> int:
    return max(1, int(round(scale * 1.3)))


def draw_box(img: np.ndarray, box, text: str, color, scale: float, text_color=WHITE) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    thickness = max(2, int(round(2 * scale + 0.5)))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    text_thick = _text_thickness(scale)
    (tw, th), base = cv2.getTextSize(text, FONT, scale, text_thick)
    ty = y1 - 6 if y1 - th - 10 > 0 else min(h - base - 2, y2 + th + 6)
    tx = min(max(0, x1), max(0, w - tw - 6))
    cv2.rectangle(img, (tx, ty - th - 4), (tx + tw + 6, ty + base), color, -1)
    cv2.putText(img, text, (tx + 3, ty - 2), FONT, scale, text_color, text_thick, cv2.LINE_AA)


def draw_status(img: np.ndarray, text: str, scale: float) -> None:
    thick = _text_thickness(scale)
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    pad = int(8 * max(scale, 1))
    cv2.rectangle(img, (0, 0), (tw + 2 * pad, th + base + 2 * pad), (30, 30, 30), -1)
    cv2.putText(img, text, (pad, th + pad), FONT, scale, (255, 255, 255), thick, cv2.LINE_AA)


def draw_text_lines(img: np.ndarray, lines: list[str], scale: float = 0.6, colors: list | None = None,
                    origin: tuple[int, int] = (6, 6)) -> None:
    """Help text in the top-left corner, white on dark bars so it is readable on any photo."""
    x, y = origin
    for i, text in enumerate(lines):
        color = colors[i] if colors and i < len(colors) and colors[i] else (255, 255, 255)
        (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
        pad = 4
        cv2.rectangle(img, (x, y), (x + tw + 2 * pad, y + th + base + 2 * pad), (30, 30, 30), -1)
        cv2.putText(img, text, (x + pad, y + pad + th), FONT, scale, color, 1, cv2.LINE_AA)
        y += th + base + 2 * pad + 2


def annotate(img: np.ndarray, result: dict, status: str | None = None) -> np.ndarray:
    out = img.copy()
    scale = text_scale(out)
    for obj in result.get("objects", []):
        parts = [f"{obj['label']} {obj['confidence']:.2f}"]
        if obj.get("distance_m") is not None:
            parts.append(f"{obj['distance_m']:.1f}m")
        parts.append(obj["direction"])
        draw_box(out, obj["box"], " | ".join(parts), OBJECT_COLOR, scale)
    for face in result.get("faces", []):
        label = face["name"]
        if face["known"] and face.get("probability") is not None:
            label += f" {face['probability']:.2f}"
        parts = [label]
        if face.get("distance_m") is not None:
            parts.append(f"{face['distance_m']:.1f}m")
        parts.append(face["direction"])
        if face["known"]:   # bright green label: dark text reads better on it
            draw_box(out, face["box"], " | ".join(parts), KNOWN_COLOR, scale, DARK)
        else:
            draw_box(out, face["box"], " | ".join(parts), UNKNOWN_COLOR, scale)
    if status:
        draw_status(out, status, max(0.5, scale * 0.8))
    return out
