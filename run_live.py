"""Live detection from your webcam in a desktop window.

The easiest way to run everything is the web page instead:
    python app.py                               # then open http://127.0.0.1:8000

This script shows the same live feed in an OpenCV window:
    python run_live.py                          # webcam: objects, faces, names, distance, live
    python run_live.py --api                    # window AND the web page, sharing camera and models
    python run_live.py --camera 1               # another camera (0 is usually the Mac's built-in one)
    python run_live.py --save outputs/session.mp4 --report outputs/session.txt   # record the session
    python run_live.py --source my_video.mp4    # a video file instead of the webcam

Shows objects (label, distance, direction) and faces (name or Unknown).
Unknown faces are NOT saved on their own. To add someone, press N while they
look at the camera: 120 photos are taken (about a minute), then you type their name in this
Terminal (with --api you can type it on the web page instead). The recognizer
retrains in the background and starts naming them without restarting.

Keys (click the video window first):
    Q = quit   N = register new person   R = retrain the recognizer now   P = pause
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2

import config
from vision.live import CameraError, LiveSession
from vision.pipeline import VisionPipeline
from vision.report import VideoLog
from vision.video import VideoWriter

WINDOW = "Face Vision (Q quit, N register new person, R retrain, P pause)"


def start_api(pipeline: VisionPipeline, session: LiveSession):
    """Serve the web page and upload API from a background thread, sharing this program's camera and models."""
    from werkzeug.serving import make_server

    from app import create_app

    try:
        server = make_server(config.HOST, config.PORT, create_app(pipeline, session), threaded=True)
    except OSError as exc:
        print(f"Could not start the web page on port {config.PORT} ({exc}). Is app.py already running? "
              "Stop it, or pick another port with FV_PORT=8001.")
        return None
    threading.Thread(target=server.serve_forever, name="api", daemon=True).start()
    print(f"Web page running: http://{config.HOST}:{config.PORT}  (live feed, uploads, Postman, curl)")
    return server


def ask_for_name(session: LiveSession) -> None:
    """Photos are taken: read the new person's name from the Terminal."""
    print("\nPhotos taken. Type the new person's name and press ENTER (just ENTER = discard the photos).")
    while session.registration_state() == "naming":
        try:
            name = input("Name: ").strip()
        except EOFError:
            name = ""
        if not name:
            session.cancel_registration()
            print("Discarded.")
            return
        try:
            saved = session.finish_registration(name)
        except (ValueError, CameraError) as exc:
            print(exc)
            continue
        extra = " (added to the existing person)" if saved["added_to_existing"] else ""
        print(f"Saved {saved['photos']} photos of {saved['name']}{extra}. Retraining in the background; "
              "the name appears when it finishes.")
        return


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="webcam number (0 = built-in, 1, 2... = others)")
    ap.add_argument("--source", default=None, help="a video file (or camera number) instead of --camera")
    ap.add_argument("--api", action="store_true", help=f"also serve the web page and uploads on port {config.PORT}")
    ap.add_argument("--device", default=None, help="auto, cpu, mps or cuda")
    ap.add_argument("--no-objects", action="store_true", help="skip everyday-object detection")
    ap.add_argument("--no-faces", action="store_true", help="skip face detection/recognition")
    ap.add_argument("--no-mirror", action="store_true", help="show the webcam as the camera sees it, not mirrored")
    ap.add_argument("--every", type=int, default=1, help="analyse every Nth frame (faster on slow machines)")
    ap.add_argument("--save", type=Path, help="write the annotated video to this .mp4 file")
    ap.add_argument("--report", type=Path, help="write a text report (and a .csv next to it) of what was seen")
    ap.add_argument("--headless", action="store_true", help="no window (use with --save, --report or --api)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = no limit)")
    args = ap.parse_args()

    source = args.camera if args.source is None else (int(args.source) if args.source.isdigit() else args.source)
    is_camera = isinstance(source, int)

    pipeline = VisionPipeline(device=args.device, load_objects=not args.no_objects, auto_enroll=False)
    for warning in pipeline.setup_warnings():
        print("Note:", warning)

    recording = {"writer": None, "log": None}

    def on_frame(frame_no: int, t: float, view, result: dict, analysed: bool) -> None:
        if args.save:
            if recording["writer"] is None:
                recording["writer"] = VideoWriter(args.save, session.source_fps, (view.shape[1], view.shape[0]))
            recording["writer"].write(view)
        if args.report and analysed:
            if recording["log"] is None:
                recording["log"] = VideoLog(f"camera {source}" if is_camera else str(source),
                                            view.shape[1], view.shape[0], session.source_fps, args.every)
            recording["log"].add(frame_no, t, result)

    session = LiveSession(pipeline, objects=not args.no_objects, faces=not args.no_faces, every=args.every,
                          show_status=True, max_frames=args.max_frames, on_frame=on_frame,
                          mirror=False if args.no_mirror else None)
    try:
        session.start(source, loop=False, realtime=False)
    except CameraError as exc:
        print(exc)
        return 1
    started = time.time()
    print(f"{'Camera ' + str(source) if is_camera else source} is running. "
          f"{'Click the window: Q quits, N registers a new person.' if not args.headless else 'Ctrl+C to stop.'}")

    server = start_api(pipeline, session) if args.api else None
    shown, told = -1, False
    try:
        while session.running:
            if args.headless:
                time.sleep(0.05)
                continue
            view, frame_id = session.latest_view()
            if view is not None and frame_id != shown:
                cv2.imshow(WINDOW, view)
                shown = frame_id
            key = cv2.waitKey(10) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                print("Retraining:", pipeline.retrainer.request("requested from keyboard"))
            if key == ord("p"):
                session.paused = not session.paused
            if key == ord("n"):
                try:
                    session.start_registration()
                    print("Registering: the new person should look at the camera and slowly turn their head.")
                except CameraError as exc:
                    print(exc)
            if session.registration_state() != "naming":
                told = False
            elif server is None:
                ask_for_name(session)
            elif not told:
                print("Photos taken: type the new person's name on the web page.")
                told = True
    except KeyboardInterrupt:
        pass
    finally:
        session.stop()
        if recording["writer"]:
            recording["writer"].close()
            print(f"Saved {args.save}")
        log = recording["log"]
        if log is not None:
            log.frames_total = session.frame_no
            if is_camera:
                log.fps = session.frame_no / max(time.time() - started, 1e-6)
            args.report.parent.mkdir(parents=True, exist_ok=True)
            log.write(args.report, args.report.with_suffix(".csv"))
            print(f"Saved {args.report} and {args.report.with_suffix('.csv')}")
        if not args.headless:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        if server is not None:
            server.shutdown()
    if session.error:
        print(session.error)

    if pipeline.retrainer.busy:
        print("Waiting for the background retraining to finish (Ctrl+C to stop it)...")
        try:
            pipeline.retrainer.wait()
        except KeyboardInterrupt:
            print("Stopped; the previous model is kept.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
