"""Everyday-object detection with a pre-trained YOLO model (80 COCO classes: car, cup, chair...)."""
from __future__ import annotations

import numpy as np

import config
from vision.device import pick_device, yolo_device


class ObjectDetector:
    def __init__(self, weights: str | None = None, device: str | None = None, conf: float | None = None):
        from ultralytics import YOLO

        self.weights = weights or config.OBJECT_WEIGHTS
        self.model = YOLO(self.weights)  # downloads the weights the first time if missing
        self.device = yolo_device(pick_device(device))
        self.conf = config.OBJECT_CONF if conf is None else conf

    def detect(self, img: np.ndarray) -> list[dict]:
        result = self.model.predict(img, conf=self.conf, device=self.device, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        names = result.names
        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        return [
            {"label": names.get(int(c), str(c)), "confidence": float(s),
             "box": [int(a), int(b), int(cc), int(d)]}
            for (a, b, cc, d), s, c in zip(xyxy, confs, classes)
        ]
