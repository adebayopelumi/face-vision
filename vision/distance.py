"""Rough distance and direction from a single camera.

Pinhole-camera formula:

    distance (m) = real size (m) * focal length (px) / size in the image (px)

The focal length comes from calibrate_camera.py if you ran it, otherwise from
the camera's field of view (config.CAMERA_HFOV_DEG). Real sizes are typical
values, so treat the result as an estimate.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import config

# Typical real-world HEIGHT in metres for COCO classes (height varies less than width).
TYPICAL_HEIGHT_M = {
    "person": 1.70, "bicycle": 1.00, "car": 1.50, "motorcycle": 1.10, "bus": 3.00,
    "truck": 3.00, "train": 3.80, "boat": 1.50, "traffic light": 0.90, "fire hydrant": 0.75,
    "stop sign": 0.75, "parking meter": 1.20, "bench": 0.85, "bird": 0.25, "cat": 0.30,
    "dog": 0.60, "horse": 1.60, "sheep": 0.90, "cow": 1.40, "elephant": 3.00, "bear": 1.20,
    "zebra": 1.40, "giraffe": 5.00, "backpack": 0.45, "umbrella": 0.90, "handbag": 0.30,
    "suitcase": 0.65, "tie": 0.45, "sports ball": 0.22, "skateboard": 0.12, "surfboard": 1.80,
    "bottle": 0.25, "wine glass": 0.20, "cup": 0.10, "bowl": 0.08, "banana": 0.20,
    "apple": 0.08, "orange": 0.08, "chair": 0.90, "couch": 0.85, "potted plant": 0.50,
    "bed": 0.60, "dining table": 0.75, "toilet": 0.75, "tv": 0.60, "laptop": 0.25,
    "mouse": 0.04, "remote": 0.18, "keyboard": 0.04, "cell phone": 0.15, "microwave": 0.30,
    "oven": 0.85, "sink": 0.25, "refrigerator": 1.75, "book": 0.23, "clock": 0.30,
    "vase": 0.30, "scissors": 0.18, "teddy bear": 0.35, "hair drier": 0.25, "toothbrush": 0.19,
}
DEFAULT_HEIGHT_M = 0.5


@lru_cache(maxsize=4)
def _calibration(path: str, mtime: float) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def focal_length_px(frame_width: int) -> float:
    path = Path(config.CAMERA_CALIBRATION_PATH)
    if path.exists():
        calib = _calibration(str(path), path.stat().st_mtime)
        if calib and calib.get("focal_px") and calib.get("frame_width"):
            return float(calib["focal_px"]) * frame_width / float(calib["frame_width"])
    if config.FOCAL_LENGTH_PX > 0:
        return config.FOCAL_LENGTH_PX
    return (frame_width / 2) / math.tan(math.radians(config.CAMERA_HFOV_DEG) / 2)


PERSON_WIDTH_M = 0.5  # shoulder-to-shoulder incl. arms, used when the body is cut off
EDGE_MARGIN = 0.02    # a box within 2% of the top or bottom edge is treated as cut off by the frame
FULL_BODY_RATIO = 1.6  # a whole standing person is at least this much taller than wide


def person_is_partly_visible(box, frame_height: int | None = None) -> bool:
    """True for a head-and-shoulders or waist-up view: the box reaches the top or bottom
    of the frame (detectors stop a few pixels short of it), or it is too squat for a whole body."""
    x1, y1, x2, y2 = box[:4]
    if frame_height:
        margin = max(2.0, EDGE_MARGIN * frame_height)
        if y1 <= margin or y2 >= frame_height - margin:
            return True
    return (y2 - y1) < FULL_BODY_RATIO * (x2 - x1)


def estimate_distance(box, frame_width: int, label: str, frame_height: int | None = None) -> float | None:
    x1, y1, x2, y2 = box[:4]
    if label == "face":
        size_px, real_m = x2 - x1, config.FACE_WIDTH_M
    elif label == "person" and person_is_partly_visible(box, frame_height):
        # Only part of the body is visible, so its height would make the person look much
        # further away than they are. Shoulder width is still fully visible.
        size_px, real_m = x2 - x1, PERSON_WIDTH_M
    else:
        size_px, real_m = y2 - y1, TYPICAL_HEIGHT_M.get(label, DEFAULT_HEIGHT_M)
    if size_px <= 0:
        return None
    return round(real_m * focal_length_px(frame_width) / size_px, 2)


def estimate_direction(box, frame_width: int) -> str:
    centre = (box[0] + box[2]) / 2 / max(frame_width, 1)
    if centre < 1 / 3:
        return "left"
    if centre > 2 / 3:
        return "right"
    return "center"


def save_calibration(focal_px: float, frame_width: int) -> Path:
    path = Path(config.CAMERA_CALIBRATION_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"focal_px": round(focal_px, 2), "frame_width": int(frame_width)}, indent=2))
    return path
