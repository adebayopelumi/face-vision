"""All project settings in one place.

Any setting can be overridden with an environment variable called FV_<NAME>,
for example:  FV_DEVICE=cpu  or  FV_ENROLL_MIN_IMAGES=30
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _env(name: str, default, cast=str):
    raw = os.getenv(f"FV_{name}")
    if raw is None or raw.strip() == "":
        return default
    if cast is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return cast(raw)


def _path(name: str, default: Path) -> Path:
    return Path(_env(name, str(default))).expanduser().resolve()


# ---------------------------------------------------------------- folders
DATA_DIR = _path("DATA_DIR", ROOT / "data")
RAW_DIR = DATA_DIR / "raw"                # full photos you capture, one folder per person
KNOWN_DIR = DATA_DIR / "known_faces"      # face crops the recognizer CNN trains on
UNKNOWN_DIR = DATA_DIR / "unknown"        # auto-captured unknown faces waiting to be enrolled
OTHER_DIR = DATA_DIR / "other_faces"      # optional: faces that should always stay "Unknown"
DATASET_DIR = _path("DATASET_DIR", ROOT / "datasets" / "faces")  # YOLO dataset you label
MODELS_DIR = _path("MODELS_DIR", ROOT / "models")
RUNS_DIR = _path("RUNS_DIR", ROOT / "runs")
OUTPUTS_DIR = _path("OUTPUTS_DIR", ROOT / "outputs")

# ---------------------------------------------------------------- models
FACE_DETECTOR_PATH = MODELS_DIR / "face_detector.pt"      # trained by train_detector.py
FACE_RECOGNIZER_PATH = MODELS_DIR / "face_recognizer.pt"  # trained by train_recognizer.py
CAMERA_CALIBRATION_PATH = MODELS_DIR / "camera.json"      # written by calibrate_camera.py
# Pre-trained COCO model for everyday objects (cars, cups, chairs...). Downloaded on first use.
OBJECT_WEIGHTS = _env("OBJECT_WEIGHTS", str(MODELS_DIR / "yolov8n.pt"))
LOAD_OBJECTS = _env("LOAD_OBJECTS", True, bool)
DEVICE = _env("DEVICE", "auto")  # auto, cpu, mps (Apple GPU) or cuda

# ---------------------------------------------------------------- detection
FACE_CONF = _env("FACE_CONF", 0.5, float)      # minimum confidence for a face box
# an "Unknown" face is only shown when the detector is at least this sure it is a face (known people
# are still shown from FACE_CONF): low-confidence unknowns are usually posters, mannequins or blur
UNKNOWN_FACE_CONF = _env("UNKNOWN_FACE_CONF", 0.6, float)
OBJECT_CONF = _env("OBJECT_CONF", 0.7, float)  # objects below this confidence are not shown at all
FACE_MARGIN = 0.15                             # widen face boxes by 15% per side before cropping

# ---------------------------------------------------------------- recognition
RECOGNIZER_IMG_SIZE = 112           # face crops are resized to 112 x 112 for the CNN
MIN_PROB = _env("MIN_PROB", 0.75, float)  # below this probability a face is "Unknown"
MIN_SIM = _env("MIN_SIM", 0.0, float)     # 0 = use the similarity threshold learned in training
MIN_IMAGES_PER_PERSON = 5
OTHER_CLASS = "__other__"

# ---------------------------------------------------------------- auto-enrolment of unknown faces
AUTO_ENROLL = _env("AUTO_ENROLL", False, bool)  # uploads: save unknown faces on their own (off: register them on the live page)
ENROLL_MIN_IMAGES = _env("ENROLL_MIN_IMAGES", 120, int)  # photos taken when you register someone (~1 minute)
UNKNOWN_SAVE_INTERVAL = _env("UNKNOWN_SAVE_INTERVAL", 0.5, float)  # seconds between crops (video)
UNKNOWN_GROUP_SIM = _env("UNKNOWN_GROUP_SIM", 0.90, float)  # how alike two crops must be to group them
# live registration (cosine similarity of face embeddings to the photos taken so far):
# after losing the face, only continue with a face at least this alike ...
REGISTER_SAME_PERSON_SIM = _env("REGISTER_SAME_PERSON_SIM", 0.75, float)
# ... while following the same face, only skip a photo on clear evidence that someone else stepped in
REGISTER_SAME_TRACK_SIM = _env("REGISTER_SAME_TRACK_SIM", 0.3, float)
MIN_FACE_SIZE = 48        # ignore unknown faces smaller than this (pixels)
MIN_SHARPNESS = 20.0      # ignore blurry unknown faces (variance of the Laplacian)
MAX_PENDING_GROUPS = 40
AUTO_RETRAIN_EPOCHS = _env("AUTO_RETRAIN_EPOCHS", 30, int)

# ---------------------------------------------------------------- distance estimate
# show the webcam like a mirror (move left, the picture moves left), as video-call apps do
MIRROR_CAMERA = _env("MIRROR_CAMERA", True, bool)
CAMERA_HFOV_DEG = _env("CAMERA_HFOV_DEG", 60.0, float)  # typical laptop webcam field of view
FOCAL_LENGTH_PX = _env("FOCAL_LENGTH_PX", 0.0, float)   # 0 = work it out from the field of view
FACE_WIDTH_M = 0.15                                     # average adult face width

# ---------------------------------------------------------------- API
HOST = _env("HOST", "127.0.0.1")  # 0.0.0.0 lets other devices on your network use it
PORT = _env("PORT", 8000, int)
MAX_UPLOAD_MB = _env("MAX_UPLOAD_MB", 300, int)   # largest image/video upload
MAX_VIDEO_SECONDS = _env("MAX_VIDEO_SECONDS", 300.0, float)  # analyse at most this much of a video (0 = all)
KEEP_OUTPUTS = _env("KEEP_OUTPUTS", 300, int)     # newest result files kept in outputs/
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg", ".wmv"}
