import time

import numpy as np
import pytest

import config
from app import create_app
from tests.helpers import noise_face
from tests.test_api import CentreFaceDetector, make_video


def wait_for(check, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if check():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def live_app(tmp_path):
    from vision.pipeline import VisionPipeline

    pipeline = VisionPipeline(device="cpu", load_objects=False, log=lambda message: None)
    pipeline.face_detector = CentreFaceDetector()
    app = create_app(pipeline)
    app.testing = True
    live = app.extensions["live"]
    live.needed, live.interval, live.log = 3, 0.0, (lambda message: None)
    video = tmp_path / "clip.mp4"
    make_video(video)
    yield app.test_client(), live, pipeline, video
    live.stop()
    pipeline.retrainer.wait(timeout=60)


def test_nothing_runs_or_is_captured_until_asked(live_app):
    client, live, _, _ = live_app
    state = client.get("/api/live").json
    assert state["running"] is False and state["registration"]["state"] == "idle"
    assert client.get("/live/stream").status_code == 409
    res = client.post("/api/live/register")
    assert res.status_code == 409 and "camera" in res.json["error"].lower()


def test_live_feed_streams_frames_and_finds_faces(live_app):
    client, live, _, video = live_app
    res = client.post("/api/live/start", json={"source": str(video)})
    assert res.status_code == 200 and res.json["running"] is True
    assert wait_for(lambda: client.get("/api/live").json["faces"])
    face = client.get("/api/live").json["faces"][0]
    assert face["name"] == "Unknown" and face["direction"]

    stream = client.get("/live/stream", buffered=False)
    first = next(iter(stream.response))
    stream.close()
    assert first.startswith(b"--frame") and b"image/jpeg" in first

    # faces are seen, but no photos are kept while nobody asked to register someone
    time.sleep(0.5)
    assert client.get("/api/live").json["registration"]["captured"] == 0
    assert client.post("/api/live/options", json={"objects": False}).json["options"]["objects"] is False
    assert client.post("/api/live/stop").json["running"] is False


def test_register_new_person_from_the_live_feed(live_app):
    client, live, pipeline, video = live_app
    client.post("/api/live/start", json={"source": str(video)})
    assert client.post("/api/live/register").status_code == 200
    assert wait_for(lambda: client.get("/api/live").json["registration"]["state"] == "naming")
    assert client.get("/api/live/register/preview/0").mimetype == "image/jpeg"
    assert client.get("/api/live/register/preview/99").status_code == 404
    assert client.post("/api/live/register").status_code == 409   # name or discard first

    assert client.post("/api/live/register/name", json={"name": "../bad"}).status_code == 400
    res = client.post("/api/live/register/name", json={"name": "Tester"})
    assert res.status_code == 200, res.json
    assert res.json["photos"] == 3 and res.json["added_to_existing"] is False
    assert res.json["retraining"] in ("started", "queued")
    assert len(list((config.KNOWN_DIR / "Tester").glob("live_*.jpg"))) == 3
    state = client.get("/api/live").json
    assert state["registration"]["state"] == "idle" and state["last_registered"]["name"] == "Tester"
    pipeline.retrainer.wait(timeout=60)


def test_existing_name_adds_photos_to_that_person(live_app):
    client, live, pipeline, video = live_app
    (config.KNOWN_DIR / "Ada").mkdir(parents=True)
    client.post("/api/live/start", json={"source": str(video)})
    client.post("/api/live/register")
    assert wait_for(lambda: live.registration_state() == "naming")
    res = client.post("/api/live/register/name", json={"name": "ada"})
    assert res.json["name"] == "Ada" and res.json["added_to_existing"] is True
    pipeline.retrainer.wait(timeout=60)


def test_cancel_discards_the_photos(live_app):
    client, live, _, video = live_app
    client.post("/api/live/start", json={"source": str(video)})
    client.post("/api/live/register")
    assert wait_for(lambda: live.registration_state() == "naming")
    assert client.post("/api/live/register/cancel").json["registration"]["state"] == "idle"
    assert client.post("/api/live/register/name", json={"name": "Nobody"}).status_code == 409
    assert not (config.KNOWN_DIR / "Nobody").exists()


def test_bad_camera_gives_a_clear_error(live_app):
    client, _, _, _ = live_app
    res = client.post("/api/live/start", json={"source": "/no/such/video.mp4"})
    assert res.status_code == 409 and "Could not open" in res.json["error"]
    assert client.post("/api/live/start", json={"camera": "abc"}).status_code == 400


class FakePipeline:
    """Embeddings: a face crop's 'identity' is its mean colour (red-ish vs blue-ish)."""

    class retrainer:
        status = {"state": "idle"}

    def embed_faces(self, crops):
        embs = np.array([[c[..., 2].mean() - c[..., 0].mean(), c[..., 0].mean() - c[..., 2].mean()]
                         for c in crops], dtype=np.float32)
        return embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)


def test_registration_does_not_switch_to_another_person():
    from vision.live import LiveSession, Registration

    session = LiveSession(FakePipeline(), needed=10, interval=0.0, log=lambda m: None)
    session._reg = Registration(state="capturing")
    frame = np.zeros((300, 600, 3), np.uint8)
    frame[50:250, 50:250] = noise_face(1, 200)
    frame[50:250, 50:250, 2] = 220                    # person A: red
    frame[50:250, 350:550] = noise_face(2, 200)
    frame[50:250, 350:550, 0] = 220                   # person B: blue
    face_a = lambda tid: {"name": "Unknown", "known": False, "box": [50, 50, 250, 250], "track_id": tid}
    face_b = lambda tid: {"name": "Unknown", "known": False, "box": [350, 50, 550, 250], "track_id": tid}

    for i in range(3):                                # follows A (track 1)
        session._capture(frame, {"faces": [face_a(1)]}, t=i)
    assert len(session._reg.crops) == 3
    session._capture(frame, {"faces": [face_b(2)]}, t=10)   # A gone, B appears: not taken
    assert len(session._reg.crops) == 3 and "Lost" in session._reg.message
    session._capture(frame, {"faces": [face_b(2), face_a(3)]}, t=11)  # A is back (new track): taken
    assert len(session._reg.crops) == 4 and session._reg.track_id == 3


def test_registration_checks_every_photo_even_on_the_same_track():
    from vision.live import LiveSession, Registration

    session = LiveSession(FakePipeline(), needed=10, interval=0.0, log=lambda m: None)
    session._reg = Registration(state="capturing")
    red, blue = np.zeros((300, 300, 3), np.uint8), np.zeros((300, 300, 3), np.uint8)
    red[50:250, 50:250] = noise_face(1, 200)
    red[50:250, 50:250, 2] = 220
    blue[50:250, 50:250] = noise_face(2, 200)
    blue[50:250, 50:250, 0] = 220
    face = {"name": "Unknown", "known": False, "box": [50, 50, 250, 250], "track_id": 7}
    for i in range(3):
        session._capture(red, {"faces": [dict(face)]}, t=i)
    session._capture(blue, {"faces": [dict(face)]}, t=5)   # someone else in the same spot, same track id
    assert len(session._reg.crops) == 3 and "Lost" in session._reg.message


class FakeWebcam:
    """A 'camera' whose left half is white and right half black."""

    def __init__(self, source):
        self.frame = np.zeros((240, 320, 3), np.uint8)
        self.frame[:, :160] = 255

    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0

    def set(self, prop, value):
        return True

    def read(self):
        time.sleep(0.01)
        return True, self.frame.copy()

    def release(self):
        pass


@pytest.mark.parametrize("mirror", [True, False])
def test_webcam_is_shown_like_a_mirror(live_app, monkeypatch, mirror):
    import vision.live

    client, live, _, _ = live_app
    monkeypatch.setattr(vision.live.cv2, "VideoCapture", FakeWebcam)
    live.mirror = mirror
    assert client.post("/api/live/start", json={"camera": 0}).status_code == 200
    assert wait_for(lambda: live.latest_view()[0] is not None)
    view = live.latest_view()[0]
    left, right = int(view[5, 5].mean()), int(view[5, -5].mean())
    assert (left, right) == ((0, 255) if mirror else (255, 0))   # mirrored: the white half is now on the right
    live.stop()


def test_video_files_are_not_mirrored(live_app, tmp_path):
    import cv2

    client, live, _, _ = live_app
    clip = tmp_path / "half_white.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(30):
        writer.write(FakeWebcam(0).frame)
    writer.release()
    live.mirror = True
    assert client.post("/api/live/start", json={"source": str(clip)}).status_code == 200
    assert wait_for(lambda: live.latest_view()[0] is not None)
    view = live.latest_view()[0]
    assert view[5, 5].mean() > 200 and view[5, -5].mean() < 50
