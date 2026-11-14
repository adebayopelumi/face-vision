"""Use the trained face-recognition CNN to put a name on a face crop."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

import config
from vision.device import pick_device
from vision.recognizer_model import build_model, eval_transform, load_checkpoint, score_batch

UNKNOWN = "Unknown"


@dataclass
class Recognition:
    name: str              # the person's name, or "Unknown"
    known: bool
    best_match: str        # closest enrolled person, even when the face is Unknown
    probability: float     # softmax probability of best_match
    similarity: float      # cosine similarity to best_match's average embedding (-1 .. 1)
    embedding: np.ndarray = field(repr=False)


class FaceRecognizer:
    def __init__(self, path: Path | None = None, device: str | None = None):
        self.path = Path(path or config.FACE_RECOGNIZER_PATH)
        ckpt = load_checkpoint(self.path)
        self.classes: list[str] = list(ckpt["classes"])
        self.img_size = int(ckpt["img_size"])
        self.device = pick_device(device)
        self.model = build_model(ckpt).to(self.device).eval()
        self.centroids = ckpt["centroids"].numpy()  # average embedding of each person's photos
        self.sim_threshold = config.MIN_SIM or float(ckpt.get("sim_threshold", 0.8))
        self.min_prob = config.MIN_PROB
        self.meta = ckpt.get("meta", {})
        self.transform = eval_transform(self.img_size)

    @classmethod
    def load_if_exists(cls, path: Path | None = None, device: str | None = None) -> "FaceRecognizer | None":
        path = Path(path or config.FACE_RECOGNIZER_PATH)
        return cls(path, device) if path.exists() else None

    @property
    def people(self) -> list[str]:
        return [c for c in self.classes if c != config.OTHER_CLASS]

    def _batch(self, crops_bgr: list[np.ndarray]) -> torch.Tensor:
        tensors = [self.transform(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr]
        return torch.stack(tensors).to(self.device)

    def embed(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, self.model.classifier.weight.shape[1]), dtype=np.float32)
        emb, _, _ = score_batch(self.model, self._batch(crops_bgr))
        return emb.cpu().numpy()

    def predict(self, crops_bgr: list[np.ndarray]) -> list[Recognition]:
        if not crops_bgr:
            return []
        emb, _, probs = score_batch(self.model, self._batch(crops_bgr))
        emb, probs = emb.cpu().numpy(), probs.cpu().numpy()
        sims = emb @ self.centroids.T
        results = []
        for i in range(len(crops_bgr)):
            best = int(probs[i].argmax())
            name = self.classes[best]
            prob, sim = float(probs[i, best]), float(sims[i, best])
            known = name != config.OTHER_CLASS and prob >= self.min_prob and sim >= self.sim_threshold
            results.append(Recognition(
                name=name if known else UNKNOWN,
                known=known,
                best_match=name,
                probability=prob,
                similarity=sim,
                embedding=emb[i],
            ))
        return results
