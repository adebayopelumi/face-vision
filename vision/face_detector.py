"""Find faces with YOUR face detector (the YOLO model you train in train_detector.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config
from vision.device import pick_device, yolo_device


class FaceDetector:
    def __init__(self, path: Path | None = None, device: str | None = None, conf: float | None = None):
        from ultralytics import YOLO

        self.path = Path(path or config.FACE_DETECTOR_PATH)
        self.model = YOLO(str(self.path))
        self.device = yolo_device(pick_device(device))
        self.conf = config.FACE_CONF if conf is None else conf

    @classmethod
    def load_if_exists(cls, path: Path | None = None, device: str | None = None) -> "FaceDetector | None":
        path = Path(path or config.FACE_DETECTOR_PATH)
        return cls(path, device) if path.exists() else None

    def detect(self, img: np.ndarray, conf: float | None = None) -> list[tuple[int, int, int, int, float]]:
        """Return (x1, y1, x2, y2, confidence) for every face found."""
        result = self.model.predict(img, conf=self.conf if conf is None else conf,
                                    device=self.device, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        return [(int(a), int(b), int(c), int(d), float(s)) for (a, b, c, d), s in zip(xyxy, confs)]
