"""Everything together: objects + your face detector + your recognizer + auto-enrolment."""
from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

import config
from vision.device import pick_device
from vision.distance import estimate_direction, estimate_distance
from vision.enrollment import UnknownFaceManager
from vision.face_detector import FaceDetector
from vision.faces import box_area, crop_face
from vision.people import list_people
from vision.recognizer import UNKNOWN, FaceRecognizer
from vision.retrainer import Retrainer
from vision.tracker import FaceTracker

NO_DETECTOR = "No face detector yet: label photos with label_faces.py, then run train_detector.py."
NO_RECOGNIZER = ("No face recognizer yet: every face is Unknown until you enrol 2+ people and run "
                 "train_recognizer.py.")


class VisionPipeline:
    def __init__(self, device: str | None = None, load_objects: bool = True, auto_enroll: bool | None = None,
                 video_mode: bool = False, retrain_epochs: int | None = None,
                 log: Callable[[str], None] = print):
        self.device = pick_device(device)
        self.log = log
        self.auto_enroll = config.AUTO_ENROLL if auto_enroll is None else auto_enroll
        self._lock = threading.RLock()
        self.object_detector = None
        if load_objects:
            from vision.object_detector import ObjectDetector
            self.object_detector = ObjectDetector(device=self.device)
        self.face_detector: FaceDetector | None = None
        self.recognizer: FaceRecognizer | None = None
        self.tracker = FaceTracker() if video_mode else None
        self.unknowns = UnknownFaceManager(save_interval=config.UNKNOWN_SAVE_INTERVAL if video_mode else 0.0)
        self.retrainer = Retrainer(on_success=self.reload_recognizer, epochs=retrain_epochs,
                                   device=self.device, log=log)
        self.reload_models()

    # ------------------------------------------------------------ models
    def reload_models(self) -> None:
        self.reload_face_detector()
        self.reload_recognizer()

    def reload_face_detector(self) -> None:
        detector = FaceDetector.load_if_exists(device=self.device)
        with self._lock:
            self.face_detector = detector

    def reload_recognizer(self) -> None:
        try:
            recognizer = FaceRecognizer.load_if_exists(device=self.device)
        except Exception as exc:
            self.log(f"Could not load the face recognizer: {exc}")
            return
        with self._lock:
            self.recognizer = recognizer
            self.unknowns.refresh(recognizer)
        if recognizer:
            self.log(f"Face recognizer loaded: {', '.join(recognizer.people) or 'no people'}")

    def status(self) -> dict:
        with self._lock:
            rec = self.recognizer
            return {
                "device": self.device,
                "models": {
                    "object_detector": self.object_detector is not None,
                    "face_detector": self.face_detector is not None,
                    "face_recognizer": rec is not None,
                },
                "recognizer": None if rec is None else {
                    "people": rec.people,
                    "similarity_threshold": round(rec.sim_threshold, 3),
                    "min_probability": rec.min_prob,
                    "val_accuracy": rec.meta.get("val_accuracy"),
                    "trained_at": rec.meta.get("trained_at"),
                    "possible_duplicates": rec.meta.get("possible_duplicates", []),
                },
                "people": list_people(),
                "unknown_groups": self.unknowns.list_groups(),
                "auto_enroll": self.auto_enroll,
                "retraining": self.retrainer.status,
            }

    # ------------------------------------------------------------ inference
    def process(self, img: np.ndarray, objects: bool = True, faces: bool = True,
                auto_enroll: bool | None = None, tracker: FaceTracker | None = None,
                hint_prefix: str = "", now: float | None = None, min_interval: float | None = None) -> dict:
        """Detect everything in one image/frame.

        For videos, pass a FaceTracker (one per video), a hint_prefix unique to that video and the
        frame's time in seconds as `now`, so unknown faces are grouped per track and rate-limited.
        """
        started = time.perf_counter()
        h, w = img.shape[:2]
        enroll = self.auto_enroll if auto_enroll is None else auto_enroll
        result = {
            "image": {"width": w, "height": h},
            "objects": [],
            "faces": [],
            "enrollment": {"enabled": enroll, "unknown_faces_saved": 0, "new_people": [], "retraining": None},
            "warnings": [],
        }
        with self._lock:
            if objects:
                if self.object_detector is None:
                    result["warnings"].append("Object detection is turned off.")
                else:
                    for det in self.object_detector.detect(img):
                        det["confidence"] = round(det["confidence"], 3)
                        det["distance_m"] = estimate_distance(det["box"], w, det["label"], h)
                        det["direction"] = estimate_direction(det["box"], w)
                        result["objects"].append(det)
            if faces:
                self._faces(img, result, enroll, tracker or self.tracker, hint_prefix, now, min_interval)
        faces_found = result["faces"]
        result["counts"] = {
            "objects": len(result["objects"]),
            "faces": len(faces_found),
            "known_faces": sum(f["known"] for f in faces_found),
            "unknown_faces": sum(not f["known"] for f in faces_found),
        }
        result["time_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return result

    def embed_faces(self, crops: list[np.ndarray]) -> np.ndarray | None:
        """Unit-length recognizer embeddings for face crops (None if there is no recognizer yet)."""
        with self._lock:
            if self.recognizer is None or not crops:
                return None
            emb = self.recognizer.embed(crops)
        return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)

    def largest_face_crop(self, img: np.ndarray) -> np.ndarray | None:
        """Crop of the biggest face in a photo (used when enrolling someone from uploaded photos)."""
        with self._lock:
            if self.face_detector is None:
                return None
            faces = sorted(self.face_detector.detect(img), key=box_area, reverse=True)
        return crop_face(img, faces[0]) if faces else None

    def setup_warnings(self) -> list[str]:
        """What is still missing before faces can be found and named."""
        if self.face_detector is None:
            return [NO_DETECTOR]
        if self.recognizer is None:
            return [NO_RECOGNIZER]
        return []

    def _faces(self, img: np.ndarray, result: dict, enroll: bool, tracker: FaceTracker | None,
               hint_prefix: str, now: float | None, min_interval: float | None) -> None:
        result["warnings"].extend(self.setup_warnings())
        if self.face_detector is None:
            return
        h, w = img.shape[:2]
        detections = self.face_detector.detect(img)
        crops = [crop_face(img, d[:4]) for d in detections]
        recognitions = self.recognizer.predict(crops) if self.recognizer and crops else [None] * len(crops)
        track_ids = tracker.update([d[:4] for d in detections]) if tracker else [None] * len(detections)

        for det, crop, rec, tid in zip(detections, crops, recognitions, track_ids):
            box = list(det[:4])
            name = rec.name if rec else UNKNOWN
            if tid is not None:
                name = tracker.vote(tid, name)
            known = name != UNKNOWN
            if not known and det[4] < config.UNKNOWN_FACE_CONF:
                continue   # an unsure detection nobody recognises: most likely not a real face
            face = {
                "name": name,
                "known": known,
                "closest_match": rec.best_match if rec else None,
                "probability": round(rec.probability, 3) if rec else None,
                "similarity": round(rec.similarity, 3) if rec else None,
                "detector_confidence": round(det[4], 3),
                "box": box,
                "distance_m": estimate_distance(box, w, "face"),
                "direction": estimate_direction(box, w),
            }
            if tid is not None:
                face["track_id"] = tid
            if not known and enroll:
                added = self.unknowns.add(crop, rec.embedding if rec else None,
                                          hint=f"{hint_prefix}track-{tid}" if tid is not None else None,
                                          now=now, min_interval=min_interval)
                if added.saved:
                    result["enrollment"]["unknown_faces_saved"] += 1
                    face["pending_group"] = added.group_id
                if added.enrolled_name:
                    result["enrollment"]["new_people"].append(added.enrolled_name)
                    result["enrollment"]["retraining"] = self.retrainer.request(
                        f"new person {added.enrolled_name}")
                    self.log(f"New person saved as {added.enrolled_name}; retraining the recognizer.")
            result["faces"].append(face)
