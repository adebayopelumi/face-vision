"""Step 6 - the web page and API at http://127.0.0.1:8000

    python app.py                       # on your computer (use this on a Mac)
    python run_live.py --api            # the desktop live window AND this page together (same camera)
    gunicorn -w 1 --threads 4 -b 0.0.0.0:8000 "app:create_app()"   # what Docker (Linux) runs

On macOS don't use gunicorn: its worker processes are created with fork(), and
Apple's GPU (Metal) and Objective-C runtime crash in forked processes.

The web app has two pages, switched from the sidebar:
  * Live feed: your webcam with faces, names, distance and objects, and the
    "Register new person?" button (GET /live/stream, /api/live/...).
  * Upload: upload a photo or video, get it back annotated with a report.
It can be installed as an app (manifest + service worker); see README.md.

Main endpoint (works the same from Postman, curl or the web page):
    POST /api/detect   form-data field "file" (or "image" / "video") = a photo or a video
    -> JSON with everything detected + links to the annotated image/video, a text report and a CSV

    curl -F file=@photo.jpg http://localhost:8000/api/detect
    curl -F file=@clip.mp4  "http://localhost:8000/api/detect?return=video" -o result.mp4

See README.md for every endpoint and how to set up the request in Postman.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file, send_from_directory, url_for
from werkzeug.exceptions import HTTPException

import config
from vision.drawing import annotate
from vision.faces import decode_image, write_image
from vision.live import CameraError, LiveSession
from vision.people import (
    add_face_images,
    delete_person,
    list_people,
    merge_people,
    rename_person,
    validate_name,
)
from vision.report import image_report, rows_for, write_csv

RETURN_TYPES = {"json", "image", "video", "report", "csv"}


def _flag(name: str, default: bool) -> bool:
    value = request.values.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _number(name: str, default, cast=float):
    value = request.values.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return cast(value)
    except ValueError:
        raise ValueError(f"{name} must be a number") from None


def _cleanup_outputs() -> None:
    files = sorted((p for p in config.OUTPUTS_DIR.iterdir() if p.is_file()), key=lambda p: p.stat().st_mtime)
    for old in files[:max(0, len(files) - config.KEEP_OUTPUTS)]:
        old.unlink(missing_ok=True)


def _is_video(upload) -> bool:
    return (upload.mimetype or "").startswith("video/") or Path(upload.filename or "").suffix.lower() in config.VIDEO_EXTS


def _body() -> dict:
    return request.get_json(silent=True) or request.values


def create_app(pipeline=None, live: LiveSession | None = None) -> Flask:
    if pipeline is None:
        from vision.pipeline import VisionPipeline
        pipeline = VisionPipeline(load_objects=config.LOAD_OBJECTS)
    if live is None:
        live = LiveSession(pipeline)  # the camera only opens when the page (or API) starts it

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
    app.extensions["pipeline"] = pipeline
    app.extensions["live"] = live
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    def error(message: str, status: int = 400):
        return jsonify({"error": message}), status

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException):
        if exc.code == 413:
            return error(f"File too large (limit {config.MAX_UPLOAD_MB} MB, change with FV_MAX_UPLOAD_MB).", 413)
        return error(exc.description or exc.name, exc.code or 500)

    def link(name: str) -> str:
        return url_for("output_file", name=name, _external=True)

    # ------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    # ------------------------------------------------------------ installable app (PWA)
    @app.get("/manifest.webmanifest")
    def manifest():
        """Lets Chrome ("Install") and Safari ("Add to Dock") install the page as an app."""
        icons = [
            {"src": "/static/icons/icon-192.png", "sizes": "192x192", "type": "image/png"},
            {"src": "/static/icons/icon-512.png", "sizes": "512x512", "type": "image/png"},
            {"src": "/static/icons/icon-maskable-512.png", "sizes": "512x512", "type": "image/png",
             "purpose": "maskable"},
        ]
        body = {
            "name": "Face Vision", "short_name": "Face Vision", "id": "/",
            "description": "Live face recognition, distance and object detection, plus photo and video uploads.",
            "start_url": "/#/live", "scope": "/", "display": "standalone",
            "background_color": "#101010", "theme_color": "#101010", "icons": icons,
            "shortcuts": [
                {"name": "Live feed", "url": "/#/live", "icons": icons[:1]},
                {"name": "Upload", "url": "/#/upload", "icons": icons[:1]},
            ],
        }
        return Response(json.dumps(body), mimetype="application/manifest+json")

    @app.get("/sw.js")
    def service_worker():
        """Served from the root so it covers the whole app (offline page when the server is down)."""
        res = send_from_directory(app.static_folder, "sw.js", mimetype="text/javascript")
        res.headers["Cache-Control"] = "no-cache"
        return res

    @app.get("/api/status")
    def status():
        return jsonify(pipeline.status())

    # ------------------------------------------------------------ live webcam
    def live_state():
        state = live.status()
        models = pipeline.status()["models"]
        state.update(models=models, setup_warnings=pipeline.setup_warnings(), people=list_people(),
                     training=pipeline.retrainer.status, device=pipeline.device)
        return jsonify(state)

    @app.get("/api/live")
    def live_status():
        return live_state()

    @app.get("/live/stream")
    def live_stream():
        """The annotated webcam feed as an MJPEG stream: <img src="/live/stream">."""
        if not live.running:
            return error("The live feed is not running: POST /api/live/start first.", 409)
        return Response(live.mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.post("/api/live/start")
    def live_start():
        """Body: {"camera": 0} (webcam number), or {"source": "clip.mp4" or "rtsp://..."}."""
        body = _body()
        source = (body.get("source") or "").strip()
        try:
            src = source if source else int(body.get("camera") or 0)
        except (TypeError, ValueError):
            return error("camera must be a whole number (0 is usually the built-in webcam)")
        try:
            live.start(src, loop=isinstance(src, str))
        except CameraError as exc:
            return error(str(exc), 409)
        return live_state()

    @app.post("/api/live/stop")
    def live_stop():
        live.stop()
        return live_state()

    @app.post("/api/live/options")
    def live_options():
        body = _body()
        flag = lambda name: None if body.get(name) is None else str(body.get(name)).lower() in {"1", "true", "yes", "on"}
        live.set_options(objects=flag("objects"), faces=flag("faces"))
        return live_state()

    @app.post("/api/live/register")
    def live_register():
        """Start capturing the unknown face in view (nothing is captured until this is called)."""
        try:
            live.start_registration()
        except CameraError as exc:
            return error(str(exc), 409)
        return live_state()

    @app.post("/api/live/register/name")
    def live_register_name():
        """Body: {"name": "Ada"}. Saves the captured photos and retrains in the background."""
        try:
            saved = live.finish_registration(_body().get("name", ""))
        except CameraError as exc:
            return error(str(exc), 409)
        except ValueError as exc:
            return error(str(exc))
        return jsonify(saved)

    @app.post("/api/live/register/cancel")
    def live_register_cancel():
        live.cancel_registration()
        return live_state()

    @app.get("/api/live/register/preview/<int:index>")
    def live_register_preview(index: int):
        jpeg = live.preview(index)
        if jpeg is None:
            return error("No such photo", 404)
        return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------ detection
    @app.post("/api/detect")
    def detect():
        """A photo or a video in form field "file" (or "image" / "video")."""
        upload = request.files.get("file") or request.files.get("image") or request.files.get("video")
        if upload is None or upload.filename == "":
            return error("Send a photo or video in the form-data field 'file' (type: File).")
        returned = (request.values.get("return") or "json").lower()
        if returned not in RETURN_TYPES:
            return error(f"return must be one of: {', '.join(sorted(RETURN_TYPES))}")
        options = dict(objects=_flag("objects", True), faces=_flag("faces", True),
                       auto_enroll=_flag("auto_enroll", pipeline.auto_enroll))
        run_id = uuid.uuid4().hex[:12]
        try:
            if _is_video(upload) or request.files.get("video") is upload:
                return detect_video(upload, run_id, returned, options)
            return detect_image(upload, run_id, returned, options)
        except ValueError as exc:
            return error(str(exc))
        finally:
            _cleanup_outputs()

    @app.post("/api/detect/video")
    def detect_video_route():
        return detect()

    def detect_image(upload, run_id: str, returned: str, options: dict):
        img = decode_image(upload.read())
        if img is None:
            raise ValueError("That file is not an image or video this server can read (try JPG, PNG, HEIC, MP4 or MOV).")
        result = pipeline.process(img, **options)
        out = config.OUTPUTS_DIR
        write_image(out / f"{run_id}.jpg", annotate(img, result))
        (out / f"{run_id}.txt").write_text(image_report(upload.filename, result))
        write_csv(out / f"{run_id}.csv", rows_for(result))
        if returned == "image":
            return send_file(out / f"{run_id}.jpg", mimetype="image/jpeg")
        if returned in ("report", "csv"):
            return _send_report(run_id, returned)
        if returned == "video":
            raise ValueError("return=video only works for video uploads")
        result.update(type="image", source=upload.filename, annotated_image_url=link(f"{run_id}.jpg"),
                      report_url=link(f"{run_id}.txt"), csv_url=link(f"{run_id}.csv"))
        return jsonify(result)

    def detect_video(upload, run_id: str, returned: str, options: dict):
        from vision.video import process_video

        suffix = Path(upload.filename or "").suffix.lower() or ".mp4"
        src = config.OUTPUTS_DIR / f"upload_{run_id}{suffix}"
        upload.save(src)
        try:
            log = process_video(pipeline, src, config.OUTPUTS_DIR / f"{run_id}.mp4", upload.filename,
                                every=_number("every", 1, int), max_seconds=_number("max_seconds", None),
                                run_id=run_id, **options)
        finally:
            src.unlink(missing_ok=True)
        log.write(config.OUTPUTS_DIR / f"{run_id}.txt", config.OUTPUTS_DIR / f"{run_id}.csv")
        if returned == "video":
            return send_file(config.OUTPUTS_DIR / f"{run_id}.mp4", mimetype="video/mp4",
                             download_name=f"{Path(upload.filename).stem}_annotated.mp4")
        if returned in ("report", "csv"):
            return _send_report(run_id, returned)
        if returned == "image":
            raise ValueError("return=image only works for image uploads; use return=video")
        return jsonify({
            "type": "video",
            "source": upload.filename,
            "video": {"width": log.width, "height": log.height, "fps": round(log.fps, 2),
                      "duration_s": round(log.duration, 2), "frames": log.frames_total,
                      "frames_analysed": log.frames_analysed},
            "summary": log.summary(),
            "warnings": log.warnings,
            "processing_s": log.seconds_taken,
            "annotated_video_url": link(f"{run_id}.mp4"),
            "report_url": link(f"{run_id}.txt"),
            "csv_url": link(f"{run_id}.csv"),
        })

    def _send_report(run_id: str, kind: str):
        if kind == "report":
            return send_file(config.OUTPUTS_DIR / f"{run_id}.txt", mimetype="text/plain")
        return send_file(config.OUTPUTS_DIR / f"{run_id}.csv", mimetype="text/csv",
                         download_name=f"detections_{run_id}.csv")

    @app.get("/outputs/<name>")
    def output_file(name: str):
        return send_from_directory(config.OUTPUTS_DIR, name)

    # ------------------------------------------------------------ people
    @app.get("/api/people")
    def people():
        return jsonify(list_people())

    @app.post("/api/people")
    def add_person():
        """Enrol someone by uploading photos: form fields 'name' and one or more 'images'."""
        try:
            name = validate_name(request.form.get("name", ""))
        except ValueError as exc:
            return error(str(exc))
        files = request.files.getlist("images")
        if not files:
            return error("Send one or more photos in the form field 'images'.")
        already_cropped = _flag("cropped", False)
        crops, skipped = [], []
        for f in files:
            img = decode_image(f.read())
            if img is None:
                skipped.append({"file": f.filename, "reason": "not an image"})
                continue
            if already_cropped:
                crops.append(img)
                continue
            if pipeline.face_detector is None:
                return error("No face detector trained yet. Train it, or send cropped=true with face crops.", 409)
            crop = pipeline.largest_face_crop(img)
            if crop is None:
                skipped.append({"file": f.filename, "reason": "no face found"})
                continue
            crops.append(crop)
        saved = add_face_images(name, crops)
        retraining = pipeline.retrainer.request(f"photos added for {name}") if saved and _flag("retrain", True) else None
        return jsonify({"name": name, "saved": saved, "skipped": skipped, "retraining": retraining})

    @app.post("/api/people/<name>/rename")
    def rename(name: str):
        body = request.get_json(silent=True) or request.form
        try:
            patched = rename_person(name, body.get("new_name", ""))
        except KeyError as exc:
            return error(exc.args[0], 404)
        except ValueError as exc:
            return error(str(exc))
        if patched:
            pipeline.reload_recognizer()
        return jsonify({"renamed": name, "to": body.get("new_name", "").strip(), "model_updated": patched})

    @app.post("/api/people/<name>/merge")
    def merge(name: str):
        """Same person enrolled twice: move <name>'s photos into another person, then retrain."""
        body = request.get_json(silent=True) or request.form
        try:
            moved = merge_people(name, body.get("into", ""))
        except KeyError as exc:
            return error(exc.args[0], 404)
        except ValueError as exc:
            return error(str(exc))
        return jsonify({"merged": name, "into": body.get("into", "").strip(), "photos_moved": moved,
                        "retraining": pipeline.retrainer.request(f"merged {name}")})

    @app.delete("/api/people/<name>")
    def delete(name: str):
        try:
            delete_person(name)
        except KeyError as exc:
            return error(exc.args[0], 404)
        except ValueError as exc:
            return error(str(exc))
        return jsonify({"deleted": name, "retraining": pipeline.retrainer.request(f"{name} deleted")})

    # ------------------------------------------------------------ unknown faces
    @app.get("/api/unknown")
    def unknown_groups():
        return jsonify(pipeline.unknowns.list_groups())

    @app.get("/api/unknown/<group_id>/image")
    def unknown_image(group_id: str):
        sample = pipeline.unknowns.group_sample(group_id)
        if sample is None:
            return error("No such group", 404)
        return send_file(sample, mimetype="image/jpeg")

    @app.post("/api/unknown/<group_id>/enroll")
    def enroll_unknown(group_id: str):
        body = request.get_json(silent=True) or request.form
        try:
            name = pipeline.unknowns.enroll_group(group_id, (body.get("name") or "").strip() or None)
        except KeyError as exc:
            return error(exc.args[0], 404)
        except ValueError as exc:
            return error(str(exc))
        return jsonify({"enrolled_as": name, "retraining": pipeline.retrainer.request(f"enrolled {name}")})

    @app.delete("/api/unknown/<group_id>")
    def discard_unknown(group_id: str):
        try:
            pipeline.unknowns.delete_group(group_id)
        except KeyError as exc:
            return error(exc.args[0], 404)
        return jsonify({"deleted": group_id})

    # ------------------------------------------------------------ models
    @app.post("/api/retrain")
    def retrain():
        body = request.get_json(silent=True) or request.form
        epochs = body.get("epochs")
        try:
            epochs = int(epochs) if epochs else None
        except (TypeError, ValueError):
            return error("epochs must be a whole number")
        return jsonify({"retraining": pipeline.retrainer.request("requested via API", epochs),
                        "status": pipeline.retrainer.status})

    @app.post("/api/reload")
    def reload():
        """Load models from disk again, e.g. after running train_detector.py."""
        pipeline.reload_models()
        return jsonify(pipeline.status()["models"])

    return app


if __name__ == "__main__":
    application = create_app()
    print(f"Open http://{config.HOST}:{config.PORT} in your browser (Ctrl+C to stop).")
    try:
        application.run(host=config.HOST, port=config.PORT, threaded=True)
    finally:
        application.extensions["live"].stop()   # release the webcam
