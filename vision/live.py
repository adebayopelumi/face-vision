"""The live webcam engine, shared by the web page (app.py) and run_live.py.

One background thread reads the camera, runs the pipeline on every frame,
draws the boxes, and keeps:
  * the latest annotated frame as a JPEG for the browser (/live/stream),
  * the latest detections for /api/live.

Unknown faces are NOT captured on their own. Capture only starts when you ask
for it (the "Register new person?" button on the web page, or N in run_live.py):
  1. the biggest unknown face in view is followed, and a crop is kept every
     UNKNOWN_SAVE_INTERVAL seconds (in memory, nothing is written yet);
  2. after ENROLL_MIN_IMAGES crops, capture stops and waits for a name;
  3. the crops go to data/known_faces/<name>/ and the recognizer retrains in
     the background. The new model is loaded without a restart, so the name
     appears on the live feed as soon as training finishes.
Typing the name of someone already known adds the photos to that person
(useful when the model doesn't recognise them in new lighting).
"""
from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

import config
from vision.drawing import DARK, annotate, draw_box, text_scale
from vision.faces import box_area, crop_face, is_good_crop, write_image
from vision.people import list_people, validate_name
from vision.tracker import FaceTracker

REGISTER_COLOR = (34, 153, 210)  # amber #d29922 (BGR): the face being registered

FACE_FIELDS = ("name", "known", "closest_match", "probability", "similarity", "distance_m", "direction",
               "track_id", "registering")
OBJECT_FIELDS = ("label", "confidence", "distance_m", "direction")


class CameraError(RuntimeError):
    """The camera (or video) could not be opened, or the request doesn't fit the current state."""


@dataclass
class Registration:
    state: str = "idle"              # idle | capturing | naming
    crops: list = field(default_factory=list)
    track_id: int | None = None      # the face being followed
    last_saved: float = -1e9         # frame time of the last crop
    message: str = ""
    token: int = 0                   # new value per registration (so browsers don't reuse old previews)
    embeddings: list = field(default_factory=list)   # one per crop, to recognise the same person again


IN_DOCKER = Path("/.dockerenv").exists()


def camera_error_message(source) -> str:
    if isinstance(source, int) and IN_DOCKER:
        return ("Docker can't use your computer's webcam, so the live feed doesn't work in the container. "
                "Uploads work here. For the live camera, run python app.py (or Face Vision.command) on the "
                "Mac itself.")
    if isinstance(source, int):
        return (f"Could not open camera {source}. On a Mac, allow camera access for the app that started "
                "the server (Terminal) in System Settings > Privacy & Security > Camera, then restart it from "
                "a new Terminal window. If you have more than one camera, try camera 1. Docker containers "
                "can't use a Mac's webcam: run python app.py on the Mac itself.")
    return f"Could not open {source!r}."


class LiveSession:
    def __init__(self, pipeline, objects: bool = True, faces: bool = True, every: int = 1,
                 needed: int | None = None, interval: float | None = None, stream_width: int = 1280,
                 jpeg_quality: int = 80, show_status: bool = False, max_frames: int = 0,
                 mirror: bool | None = None,
                 on_frame: Callable[[int, float, np.ndarray, dict, bool], None] | None = None,
                 log: Callable[[str], None] = print):
        self.pipeline = pipeline
        self.objects, self.faces = objects, faces
        self.every = max(1, int(every))
        self.needed = needed or config.ENROLL_MIN_IMAGES
        self.interval = config.UNKNOWN_SAVE_INTERVAL if interval is None else interval
        self.stream_width, self.jpeg_quality = stream_width, jpeg_quality
        self.show_status = show_status
        self.max_frames = max_frames
        self.mirror = config.MIRROR_CAMERA if mirror is None else mirror   # webcams only, not video files
        self.on_frame = on_frame
        self.log = log
        self.paused = False
        self.source_fps = 30.0
        self.last_registered: dict | None = None
        self._lock = threading.RLock()
        self._new_frame = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._reg = Registration()
        self._clear_frame_state()

    def _clear_frame_state(self) -> None:
        self._source: str | None = None
        self._error: str | None = None
        self._jpeg: bytes | None = None
        self._view: np.ndarray | None = None
        self._result: dict | None = None
        self._frame_id = 0
        self._fps = 0.0
        self._size: list[int] | None = None
        self._started_at: str | None = None
        self.frame_no = 0

    # ------------------------------------------------------------ camera
    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive() and not self._stop.is_set()

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    def start(self, source: int | str = 0, loop: bool = False, realtime: bool = True,
              timeout: float = 20.0) -> None:
        """Open the camera (a number) or a video file / stream URL and start processing.

        loop: start a video file again when it ends. realtime: play video files at their own speed
        (webcams are always real time)."""
        with self._lock:
            if self.running:
                raise CameraError("The live feed is already running. Stop it first.")
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._stop.clear()
        opened, failure = threading.Event(), {}
        self._thread = threading.Thread(target=self._run, args=(source, loop, realtime, opened, failure),
                                        daemon=True, name="live-camera")
        self._thread.start()
        if not opened.wait(timeout):
            self._stop.set()
            raise CameraError(f"Timed out opening {source!r}.")
        if failure:
            raise CameraError(failure["error"])

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)
        with self._new_frame:
            if self._reg.state == "capturing":   # unfinished capture is dropped; named-or-not photos stay
                self._reg = Registration(token=self._reg.token)
            self._new_frame.notify_all()

    def set_options(self, objects: bool | None = None, faces: bool | None = None) -> None:
        with self._lock:
            if objects is not None:
                self.objects = bool(objects)
            if faces is not None:
                self.faces = bool(faces)

    def _run(self, source, loop: bool, realtime: bool, opened: threading.Event, failure: dict) -> None:
        is_camera = isinstance(source, int)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            failure["error"] = camera_error_message(source)
            opened.set()
            return
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # prefer the newest frame (not every backend supports it)
        except cv2.error:
            pass
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 0
        if not 1 <= fps_in <= 120:
            fps_in = 30.0
        self.source_fps = fps_in
        with self._new_frame:
            self._clear_frame_state()
            self._source = f"camera {source}" if is_camera else Path(str(source)).name
            self._started_at = datetime.now().isoformat(timespec="seconds")
        opened.set()

        tracker = FaceTracker()
        result, error = None, None
        started = last_tick = time.time()
        try:
            while not self._stop.is_set():
                if self.paused:
                    time.sleep(0.05)
                    continue
                ok, frame = cap.read()
                if not ok:
                    if not is_camera and loop and self.frame_no > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        tracker = FaceTracker()
                        continue
                    if is_camera:
                        error = "The camera stopped sending frames."
                    break
                if is_camera and self.mirror:
                    frame = cv2.flip(frame, 1)   # like a mirror; boxes, left/right and photos all follow
                self.frame_no += 1
                t = time.time() - started if is_camera else self.frame_no / fps_in
                analysed = result is None or self.frame_no % self.every == 0
                if analysed:
                    result = self.pipeline.process(frame, objects=self.objects, faces=self.faces,
                                                   auto_enroll=False, tracker=tracker, now=t)
                    self._capture(frame, result, t)
                now = time.time()
                fps = 0.9 * self._fps + 0.1 * (1 / max(now - last_tick, 1e-6)) if self._fps else 1 / max(now - last_tick, 1e-6)
                last_tick = now
                view = self._draw(frame, result, fps)
                if self.on_frame is not None:
                    self.on_frame(self.frame_no, t, view, result, analysed)
                jpeg = self._encode(view)
                with self._new_frame:
                    self._view, self._jpeg, self._result = view, jpeg, result
                    self._fps, self._size = fps, [frame.shape[1], frame.shape[0]]
                    self._frame_id += 1
                    self._new_frame.notify_all()
                if self.max_frames and self.frame_no >= self.max_frames:
                    break
                if realtime and not is_camera:
                    delay = started + self.frame_no / fps_in - time.time()
                    if delay > 0:
                        self._stop.wait(delay)
                    elif delay < -0.25:      # fell behind (e.g. while retraining): carry on, don't race to catch up
                        started -= delay
        except Exception as exc:  # keep the server alive, show the reason on the page
            error = f"The live feed stopped: {type(exc).__name__}: {exc}"
            self.log(f"[live] {error}\n{traceback.format_exc()}")
        finally:
            cap.release()
            self._stop.set()
            with self._new_frame:
                self._error = error
                if self._reg.state == "capturing":
                    self._reg = Registration(token=self._reg.token)
                self._new_frame.notify_all()

    # ------------------------------------------------------------ frames
    def _draw(self, frame: np.ndarray, result: dict, fps: float) -> np.ndarray:
        status = None
        if self.show_status:
            status = f"{fps:4.1f} FPS | faces {result['counts']['faces']} | objects {result['counts']['objects']}"
            with self._lock:
                reg = self._reg
                if reg.state == "capturing":
                    status += f" | registering {len(reg.crops)}/{self.needed}"
                elif reg.state == "naming":
                    status += " | photos taken: type the name"
            training = self.pipeline.retrainer.status
            if training["state"] == "training":
                status += f" | retraining {training['epoch'] or 0}/{training['epochs']}"
        view = annotate(frame, result, status)
        with self._lock:
            captured = len(self._reg.crops)
        for face in result.get("faces", []):
            if face.get("registering"):   # same label layout as annotate(), so it fully covers the old one
                parts = [f"Registering {captured}/{self.needed}"]
                if face.get("distance_m") is not None:
                    parts.append(f"{face['distance_m']:.1f}m")
                parts.append(face["direction"])
                draw_box(view, face["box"], " | ".join(parts), REGISTER_COLOR, text_scale(view), DARK)
        return view

    def _encode(self, view: np.ndarray) -> bytes:
        h, w = view.shape[:2]
        if self.stream_width and w > self.stream_width:
            view = cv2.resize(view, (self.stream_width, int(h * self.stream_width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        return buf.tobytes() if ok else b""

    def latest_view(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            return self._view, self._frame_id

    def mjpeg(self):
        """Endless multipart JPEG stream for an <img> tag. Ends when the feed stops."""
        last = -1
        while True:
            with self._new_frame:
                self._new_frame.wait_for(lambda: self._frame_id != last or not self.running, timeout=5)
                if self._frame_id == last or self._jpeg is None:
                    if not self.running:
                        return
                    continue
                jpeg, last = self._jpeg, self._frame_id
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode()
                   + b"\r\n\r\n" + jpeg + b"\r\n")

    # ------------------------------------------------------------ registering a new person
    def start_registration(self) -> None:
        with self._lock:
            if not self.running:
                raise CameraError("Start the camera first.")
            if self._reg.state == "naming":
                raise CameraError("Photos are waiting for a name: save or discard them first.")
            self._reg = Registration(state="capturing", token=self._reg.token + 1,
                                     message="Waiting for an unknown face. Look at the camera.")
        self.log("[live] Registering a new person: capturing photos.")

    def cancel_registration(self) -> None:
        with self._lock:
            self._reg = Registration(token=self._reg.token)

    def finish_registration(self, name: str) -> dict:
        """Save the captured photos as `name` and retrain the recognizer in the background."""
        name = validate_name(name)
        with self._lock:
            if self._reg.state != "naming":
                raise CameraError("There are no photos waiting for a name.")
            crops = list(self._reg.crops)
        existing = {p["name"].lower(): p["name"] for p in list_people()}
        added_to_existing = name.lower() in existing
        name = existing.get(name.lower(), name)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = config.KNOWN_DIR / name
        for i, crop in enumerate(crops):
            write_image(folder / f"live_{stamp}_{i:03d}.jpg", crop)
        retraining = self.pipeline.retrainer.request(f"registered {name}")
        with self._lock:
            self._reg = Registration(token=self._reg.token)
            self.last_registered = {"name": name, "photos": len(crops), "added_to_existing": added_to_existing,
                                    "at": datetime.now().isoformat(timespec="seconds")}
        self.log(f"[live] Saved {len(crops)} photos of {name}; retraining the recognizer ({retraining}).")
        return {"name": name, "photos": len(crops), "added_to_existing": added_to_existing,
                "retraining": retraining}

    def preview(self, index: int) -> bytes | None:
        with self._lock:
            crops = self._reg.crops
            crop = crops[index] if 0 <= index < len(crops) else None
        if crop is None:
            return None
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None

    def registration_state(self) -> str:
        with self._lock:
            return self._reg.state

    def _capture(self, frame: np.ndarray, result: dict, t: float) -> None:
        """While registering: follow one unknown face and keep a crop every `interval` seconds."""
        with self._lock:
            reg = self._reg
            if reg.state != "capturing":
                return
            faces = result.get("faces", [])
            target = None
            if reg.track_id is not None:
                target = next((f for f in faces if f.get("track_id") == reg.track_id), None)
            if target is None:
                unknown = sorted((f for f in faces if not f["known"]), key=lambda f: box_area(f["box"]),
                                 reverse=True)
                if not unknown:
                    reg.track_id = None
                    reg.message = ("Everyone in view is already recognised." if faces
                                   else "Waiting for a face. Look at the camera.")
                    return
                target = self._same_person(frame, unknown) if reg.crops else unknown[0]
                if target is None:
                    reg.track_id = None
                    reg.message = ("Lost the person being registered. They should look at the camera again "
                                   "(or cancel to start over).")
                    return
                reg.track_id = target.get("track_id")
            target["registering"] = True
            if 0 <= t - reg.last_saved < self.interval:
                return
            crop = crop_face(frame, target["box"])
            if not is_good_crop(crop):
                reg.message = "Too far away or blurry: come a little closer and hold still."
                return
            emb = self.pipeline.embed_faces([crop])
            if emb is not None and len(reg.embeddings) >= 3 and \
                    float(emb[0] @ self._centre()) < config.REGISTER_SAME_TRACK_SIM:
                # the tracker can jump to someone else who steps into the same spot: every photo is checked,
                # and one that clearly shows someone else is skipped (a low bar, so head turns still count)
                reg.track_id = None
                reg.message = ("Lost the person being registered. They should look at the camera again "
                               "(or cancel to start over).")
                return
            reg.crops.append(crop)
            if emb is not None:
                reg.embeddings.append(emb[0])
            reg.last_saved = t
            reg.message = "Keep looking at the camera and slowly turn your head left, right, up and down."
            if len(reg.crops) >= self.needed:
                reg.state, reg.track_id = "naming", None
                reg.message = "Photos taken. What is the new person's name?"
                self.log(f"[live] {len(reg.crops)} photos taken: waiting for a name.")

    def _same_person(self, frame: np.ndarray, candidates: list[dict]) -> dict | None:
        """After the followed face was lost: only continue with a face that looks like the photos
        taken so far, so a second person walking in can't end up in the same registration."""
        reg = self._reg
        if not reg.embeddings:          # no recognizer yet: nothing to compare with
            return candidates[0]
        embs = self.pipeline.embed_faces([crop_face(frame, f["box"]) for f in candidates])
        if embs is None:
            return candidates[0]
        sims = embs @ self._centre()
        best = int(np.argmax(sims))
        return candidates[best] if sims[best] >= config.REGISTER_SAME_PERSON_SIM else None

    def _centre(self) -> np.ndarray:
        centre = np.mean(self._reg.embeddings, axis=0)
        return centre / (np.linalg.norm(centre) + 1e-8)

    # ------------------------------------------------------------ status
    def status(self) -> dict:
        with self._lock:
            result, reg = self._result, self._reg
            faces = [{k: f.get(k) for k in FACE_FIELDS} for f in (result or {}).get("faces", [])]
            objects = [{k: o.get(k) for k in OBJECT_FIELDS} for o in (result or {}).get("objects", [])]
            return {
                "running": self.running,
                "paused": self.paused,
                "source": self._source,
                "started_at": self._started_at,
                "error": self._error,
                "fps": round(self._fps, 1),
                "frame_size": self._size,
                "frames": self.frame_no,
                "options": {"objects": self.objects, "faces": self.faces},
                "faces": faces,
                "objects": objects,
                "warnings": (result or {}).get("warnings", []),
                "registration": {"state": reg.state, "captured": len(reg.crops), "needed": self.needed,
                                 "interval": self.interval, "message": reg.message, "token": reg.token},
                "last_registered": self.last_registered,
            }
