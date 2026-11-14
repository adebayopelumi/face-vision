"""Automatic capture and enrolment of unknown faces.

How it works:
 1. Every face the recognizer can't name is saved into a "pending group"
    folder: data/unknown/<group id>/.
 2. Crops that look like the same person go into the same group: the same
    face track in a video, or (for uploaded photos) a CNN embedding close to
    the group's average embedding.
 3. When a group has ENROLL_MIN_IMAGES crops, it becomes a new known person
    (data/known_faces/Person_N/) and the recognizer is retrained in the
    background. Rename Person_N later with manage_people.py or the API.

Without a trained recognizer there are no embeddings, so uploaded photos go
into an "unsorted" group that is never enrolled automatically (enrol it by
hand). Video tracks still work, because the tracker groups the crops.
"""
from __future__ import annotations

import secrets
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import config
from vision.faces import is_good_crop, list_images, read_image, write_image
from vision.people import next_person_name, validate_name

UNSORTED = "unsorted"


@dataclass
class AddResult:
    saved: bool
    group_id: str | None = None
    enrolled_name: str | None = None
    reason: str = ""


@dataclass
class PendingGroup:
    id: str
    folder: Path
    count: int = 0
    centroid: np.ndarray | None = None
    n_embeddings: int = 0
    last_saved: float = 0.0
    created: float = field(default_factory=time.time)

    def add_embedding(self, emb: np.ndarray | None) -> None:
        if emb is None:
            return
        emb = emb.astype(np.float32)
        if self.centroid is None:
            self.centroid, self.n_embeddings = emb.copy(), 1
            return
        self.n_embeddings += 1
        self.centroid += (emb - self.centroid) / self.n_embeddings

    def unit_centroid(self) -> np.ndarray | None:
        if self.centroid is None:
            return None
        return self.centroid / (np.linalg.norm(self.centroid) + 1e-8)

    def similarity(self, emb: np.ndarray) -> float:
        c = self.unit_centroid()
        return -1.0 if c is None else float(np.dot(c, emb))


class UnknownFaceManager:
    def __init__(self, unknown_dir: Path | None = None, known_dir: Path | None = None,
                 min_images: int | None = None, group_sim: float | None = None,
                 save_interval: float = 0.0, max_groups: int | None = None):
        self.unknown_dir = Path(unknown_dir or config.UNKNOWN_DIR)
        self.known_dir = Path(known_dir or config.KNOWN_DIR)
        self.min_images = min_images or config.ENROLL_MIN_IMAGES
        self.group_sim = config.UNKNOWN_GROUP_SIM if group_sim is None else group_sim
        self.save_interval = save_interval
        self.max_groups = max_groups or config.MAX_PENDING_GROUPS
        self._lock = threading.RLock()
        self._groups: dict[str, PendingGroup] = {}
        self._hint_to_group: dict[str, str] = {}
        self._closed_hints: set[str] = set()       # tracks whose person was already enrolled
        self._recent: list[np.ndarray] = []        # enrolled people the model doesn't know yet
        self._last_save: dict[str, float] = {}     # cooldown clock per track / group
        self._load_from_disk()

    # ------------------------------------------------------------ state
    def _load_from_disk(self) -> None:
        self.unknown_dir.mkdir(parents=True, exist_ok=True)
        for folder in sorted(p for p in self.unknown_dir.iterdir() if p.is_dir()):
            mtime = folder.stat().st_mtime
            self._groups[folder.name] = PendingGroup(folder.name, folder, len(list_images(folder)),
                                                     last_saved=mtime, created=mtime)

    def refresh(self, recognizer) -> None:
        """Recompute each group's average embedding with the current recognizer (after retraining)."""
        with self._lock:
            self._recent.clear()
            for group in self._groups.values():
                group.centroid, group.n_embeddings = None, 0
                if recognizer is None or group.id == UNSORTED:
                    continue
                crops = [im for im in (read_image(p) for p in list_images(group.folder)[-30:]) if im is not None]
                for emb in recognizer.embed(crops):
                    group.add_embedding(emb)

    # ------------------------------------------------------------ capture
    def add(self, crop: np.ndarray, embedding: np.ndarray | None = None, hint: str | None = None,
            now: float | None = None, min_interval: float | None = None) -> AddResult:
        """Save one unknown face crop. If it completes a group, the group is enrolled.

        `now` is the clock used for the cooldown between crops: wall time by default, or the
        frame time when processing a video file. Cooldowns are kept per track (hint).
        """
        now = time.time() if now is None else now
        interval = self.save_interval if min_interval is None else min_interval
        if not is_good_crop(crop):
            return AddResult(False, reason="face too small or blurry")
        with self._lock:
            if hint is not None and hint in self._closed_hints:
                return AddResult(False, reason="already enrolled; waiting for retraining")
            if embedding is not None and any(float(np.dot(embedding, r)) >= self.group_sim for r in self._recent):
                return AddResult(False, reason="already enrolled; waiting for retraining")
            group = self._find_group(embedding, hint)
            if group is None:
                group = self._new_group(UNSORTED if embedding is None and hint is None else None)
            if hint is not None:
                self._hint_to_group[hint] = group.id
            clock_key = hint or group.id
            last = self._last_save.get(clock_key)
            if last is not None and 0 <= now - last < interval:
                return AddResult(False, group.id, reason="cooldown")
            write_image(group.folder / f"{datetime.now():%Y%m%d_%H%M%S_%f}.jpg", crop)
            self._last_save[clock_key] = now
            group.count += 1
            group.last_saved = time.time()
            group.add_embedding(embedding)
            if group.id != UNSORTED and group.count >= self.min_images:
                return AddResult(True, group.id, self._enroll(group, None))
            return AddResult(True, group.id)

    def _find_group(self, embedding, hint) -> PendingGroup | None:
        if hint is not None:
            gid = self._hint_to_group.get(hint)
            if gid in self._groups:
                return self._groups[gid]
        if embedding is None:
            return None
        best, best_sim = None, self.group_sim
        for group in self._groups.values():
            if group.id == UNSORTED:
                continue
            sim = group.similarity(embedding)
            if sim >= best_sim:
                best, best_sim = group, sim
        return best

    def _new_group(self, gid: str | None = None) -> PendingGroup:
        if gid is None:
            self._prune()
            gid = f"g{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"
        if gid in self._groups:
            return self._groups[gid]
        folder = self.unknown_dir / gid
        folder.mkdir(parents=True, exist_ok=True)
        group = PendingGroup(gid, folder)
        self._groups[gid] = group
        return group

    def _prune(self) -> None:
        """Keep the number of pending groups bounded by dropping the stalest ones."""
        groups = [g for g in self._groups.values() if g.id != UNSORTED]
        while len(groups) >= self.max_groups:
            oldest = min(groups, key=lambda g: g.last_saved)
            self._delete(oldest.id)
            groups.remove(oldest)

    def _enroll(self, group: PendingGroup, name: str | None) -> str:
        name = validate_name(name) if name else next_person_name(self.known_dir)
        dest = self.known_dir / name
        dest.mkdir(parents=True, exist_ok=True)
        for p in list_images(group.folder):
            shutil.move(str(p), str(dest / p.name))
        shutil.rmtree(group.folder, ignore_errors=True)
        del self._groups[group.id]
        centroid = group.unit_centroid()
        if centroid is not None:
            self._recent.append(centroid)
        for hint, gid in list(self._hint_to_group.items()):
            if gid == group.id:
                self._closed_hints.add(hint)
                del self._hint_to_group[hint]
        return name

    def _delete(self, group_id: str) -> None:
        group = self._groups.pop(group_id)
        shutil.rmtree(group.folder, ignore_errors=True)
        for hint, gid in list(self._hint_to_group.items()):
            if gid == group_id:
                del self._hint_to_group[hint]

    # ------------------------------------------------------------ manual control
    def enroll_group(self, group_id: str, name: str | None = None) -> str:
        """Turn a pending group into a person now (name it, or let it become Person_N).
        Using an existing person's name adds the photos to that person."""
        with self._lock:
            if group_id not in self._groups:
                raise KeyError(f"No pending group {group_id!r}")
            return self._enroll(self._groups[group_id], name)

    def delete_group(self, group_id: str) -> None:
        with self._lock:
            if group_id not in self._groups:
                raise KeyError(f"No pending group {group_id!r}")
            self._delete(group_id)

    def group_sample(self, group_id: str) -> Path | None:
        with self._lock:
            group = self._groups.get(group_id)
            images = list_images(group.folder) if group else []
            return images[len(images) // 2] if images else None

    def list_groups(self) -> list[dict]:
        with self._lock:
            return [
                {"id": g.id, "images": g.count, "needed": self.min_images,
                 "auto_enroll": g.id != UNSORTED,
                 "last_seen": datetime.fromtimestamp(g.last_saved).isoformat(timespec="seconds")}
                for g in sorted(self._groups.values(), key=lambda g: g.last_saved, reverse=True)
            ]
