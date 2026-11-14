"""Process a whole video file: annotated output video + text/CSV report."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

import config
from vision.drawing import annotate
from vision.report import VideoLog
from vision.tracker import FaceTracker


class VideoWriter:
    """Writes H.264 MP4 (plays in browsers, QuickTime, Windows and Postman downloads).
    Falls back to OpenCV's MPEG-4 writer if the bundled ffmpeg is unavailable."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ffmpeg = None
        self._cv = None
        try:
            import imageio_ffmpeg

            self._ffmpeg = imageio_ffmpeg.write_frames(
                str(self.path), size, fps=fps, codec="libx264", pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
                quality=7, macro_block_size=2, ffmpeg_log_level="error",
                output_params=["-movflags", "+faststart"])
            self._ffmpeg.send(None)  # start ffmpeg
        except Exception:
            self._ffmpeg = None
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame: np.ndarray) -> None:
        if self._ffmpeg is not None:
            self._ffmpeg.send(np.ascontiguousarray(frame))
        else:
            self._cv.write(frame)

    def close(self) -> None:
        if self._ffmpeg is not None:
            self._ffmpeg.close()
        elif self._cv is not None:
            self._cv.release()


def process_video(pipeline, src: Path, out_video: Path, source_name: str, every: int = 1,
                  objects: bool = True, faces: bool = True,
                  auto_enroll: bool | None = None, max_seconds: float | None = None,
                  run_id: str = "video") -> VideoLog:
    """Run the pipeline on every `every`-th frame (boxes are kept on the frames in between)."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError("Could not open that video (try MP4, MOV or AVI).")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    every = max(1, int(every))
    max_seconds = config.MAX_VIDEO_SECONDS if max_seconds is None else max_seconds

    log = VideoLog(source_name, width, height, fps, every)
    tracker = FaceTracker()  # one tracker per video: steady names and grouping of unknown faces
    writer = None
    result = None
    frame_no = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_no / fps
            if max_seconds and t >= max_seconds:
                log.warnings.append(f"Only the first {max_seconds:g} seconds were analysed "
                                    "(set max_seconds, or FV_MAX_VIDEO_SECONDS, to change this).")
                break
            if result is None or frame_no % every == 0:
                result = pipeline.process(frame, objects=objects, faces=faces,
                                          auto_enroll=auto_enroll, tracker=tracker,
                                          hint_prefix=f"{run_id}-", now=t,
                                          min_interval=config.UNKNOWN_SAVE_INTERVAL)
                log.add(frame_no, t, result)
            if writer is None:
                writer = VideoWriter(out_video, fps, (frame.shape[1], frame.shape[0]))
            writer.write(annotate(frame, result, status=f"{t:6.1f}s"))
            frame_no += 1
    finally:
        cap.release()
        if writer is not None:
            writer.close()
    if frame_no == 0:
        raise ValueError("The video has no readable frames.")
    log.frames_total = frame_no
    log.seconds_taken = round(time.perf_counter() - started, 1)
    return log
