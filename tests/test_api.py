import io

import numpy as np
import pytest

from app import create_app
from tests.helpers import jpeg, noise_face


class CentreFaceDetector:
    """Stand-in for a trained YOLO face model: always 'finds' one face in the middle."""

    def detect(self, img, conf=None):
        h, w = img.shape[:2]
        return [(w // 4, h // 4, 3 * w // 4, 3 * h // 4, 0.99)]


@pytest.fixture
def setup():
    from vision.pipeline import VisionPipeline

    pipeline = VisionPipeline(device="cpu", load_objects=False, log=lambda message: None)
    app = create_app(pipeline)
    app.testing = True
    return app.test_client(), pipeline


def upload(client, img, query=""):
    return client.post(f"/api/detect{query}", data={"image": (io.BytesIO(jpeg(img)), "photo.jpg")},
                       content_type="multipart/form-data")


def test_health_and_page(setup):
    client, _ = setup
    assert client.get("/health").json == {"status": "ok"}
    assert b"Face Vision" in client.get("/").data
    status = client.get("/api/status").json
    assert status["models"] == {"object_detector": False, "face_detector": False, "face_recognizer": False}


def test_detect_without_trained_models_explains_what_is_missing(setup):
    client, _ = setup
    res = upload(client, noise_face(1, size=200))
    assert res.status_code == 200
    body = res.json
    assert body["faces"] == [] and any("No face detector" in w for w in body["warnings"])
    assert client.get(body["annotated_image_url"]).status_code == 200


def test_detect_rejects_bad_uploads(setup):
    client, _ = setup
    assert client.post("/api/detect").status_code == 400
    res = client.post("/api/detect", data={"image": (io.BytesIO(b"not an image"), "x.jpg")},
                      content_type="multipart/form-data")
    assert res.status_code == 400 and "error" in res.json


def test_return_image(setup):
    client, _ = setup
    res = upload(client, noise_face(1, size=200), "?return=image")
    assert res.status_code == 200 and res.mimetype == "image/jpeg"


def test_unknown_faces_are_saved_then_enrolled(setup):
    client, pipeline = setup
    pipeline.face_detector = CentreFaceDetector()
    body = upload(client, noise_face(0, size=240)).json   # off by default: nothing is saved
    assert body["faces"][0]["name"] == "Unknown" and body["enrollment"]["unknown_faces_saved"] == 0
    for seed in range(3):
        body = upload(client, noise_face(seed, size=240), "?auto_enroll=true").json
        assert body["faces"][0]["name"] == "Unknown"
        assert body["enrollment"]["unknown_faces_saved"] == 1
    groups = client.get("/api/unknown").json
    assert groups[0]["id"] == "unsorted" and groups[0]["images"] == 3
    assert client.get("/api/unknown/unsorted/image").status_code == 200

    res = client.post("/api/unknown/unsorted/enroll", json={"name": "Ada"})
    assert res.status_code == 200 and res.json["enrolled_as"] == "Ada"
    assert {"name": "Ada", "images": 3} in client.get("/api/people").json
    pipeline.retrainer.wait(timeout=60)
    assert "at least 2" in pipeline.retrainer.status["last_error"]  # one person is not enough to train


def test_add_rename_delete_person(setup):
    client, pipeline = setup
    files = [(io.BytesIO(jpeg(noise_face(i))), f"{i}.jpg") for i in range(3)]
    res = client.post("/api/people", data={"name": "Bob", "images": files, "cropped": "true", "retrain": "false"},
                      content_type="multipart/form-data")
    assert res.status_code == 200 and res.json["saved"] == 3

    assert client.post("/api/people/Bob/rename", json={"new_name": "Rob"}).status_code == 200
    assert client.post("/api/people/Nobody/rename", json={"new_name": "X"}).status_code == 404
    assert client.post("/api/people/Rob/rename", json={"new_name": "../evil"}).status_code == 400
    assert client.delete("/api/people/Rob").status_code == 200
    pipeline.retrainer.wait(timeout=60)
    assert client.get("/api/people").json == []


def test_merge_two_entries_for_the_same_person(setup):
    client, pipeline = setup
    for name, seeds in (("Ada", range(3)), ("Person_1", range(3, 5))):
        files = [(io.BytesIO(jpeg(noise_face(i))), f"{i}.jpg") for i in seeds]
        client.post("/api/people", data={"name": name, "images": files, "cropped": "true", "retrain": "false"},
                    content_type="multipart/form-data")
    res = client.post("/api/people/Person_1/merge", json={"into": "Ada"})
    assert res.status_code == 200 and res.json["photos_moved"] == 2
    assert client.get("/api/people").json == [{"name": "Ada", "images": 5}]
    assert client.post("/api/people/Ada/merge", json={"into": "Ada"}).status_code == 400
    pipeline.retrainer.wait(timeout=60)


def make_video(path, frames=20, size=(320, 240)):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for i in range(frames):
        img = np.full((size[1], size[0], 3), 80, np.uint8)
        img[60:180, 40 + i * 4:160 + i * 4] = noise_face(i % 3, size=120)  # a "face" moving right
        writer.write(img)
    writer.release()


def test_image_upload_gives_report_and_csv(setup):
    client, pipeline = setup
    pipeline.face_detector = CentreFaceDetector()
    body = upload(client, noise_face(1, size=240), "?auto_enroll=false").json
    assert body["type"] == "image"
    report = client.get(body["report_url"])
    assert report.status_code == 200 and b"FACE VISION - DETECTION REPORT" in report.data and b"Unknown" in report.data
    csv_lines = client.get(body["csv_url"]).data.decode().strip().splitlines()
    assert csv_lines[0].startswith("frame,time_s,kind,label") and ",face,Unknown," in csv_lines[1]
    as_text = upload(client, noise_face(1, size=240), "?return=report&auto_enroll=false")
    assert as_text.mimetype == "text/plain" and b"FACES (1)" in as_text.data


def test_video_upload_gives_annotated_video_report_and_csv(setup, tmp_path):
    client, pipeline = setup
    pipeline.face_detector = CentreFaceDetector()
    pipeline.unknowns.min_images = 3
    video = tmp_path / "clip.mp4"
    make_video(video)
    res = client.post("/api/detect", data={"file": (open(video, "rb"), "clip.mp4"), "every": "2", "auto_enroll": "true"},
                      content_type="multipart/form-data")
    assert res.status_code == 200, res.json
    body = res.json
    assert body["type"] == "video" and body["video"]["frames"] == 20 and body["video"]["frames_analysed"] == 10
    assert body["summary"]["faces"][0]["name"] in ("Unknown", "Person_1")
    out = client.get(body["annotated_video_url"])
    assert out.status_code == 200 and len(out.data) > 1000
    report = client.get(body["report_url"]).data.decode()
    assert "TIMELINE" in report and "clip.mp4" in report
    # one tracked unknown face, crops rate-limited by video time -> becomes a new person
    assert "Person_1" in body["summary"]["new_people"]
    pipeline.retrainer.wait(timeout=60)

    direct = client.post("/api/detect?return=video&auto_enroll=false",
                         data={"video": (open(video, "rb"), "clip.mp4")}, content_type="multipart/form-data")
    assert direct.status_code == 200 and direct.mimetype == "video/mp4"


def test_unreadable_video_is_rejected(setup):
    client, _ = setup
    res = client.post("/api/detect", data={"file": (io.BytesIO(b"not a video"), "x.mp4")},
                      content_type="multipart/form-data")
    assert res.status_code == 400 and "video" in res.json["error"]


def test_add_person_needs_a_face_detector_for_full_photos(setup):
    client, _ = setup
    res = client.post("/api/people", data={"name": "Bob", "images": [(io.BytesIO(jpeg(noise_face(1))), "a.jpg")]},
                      content_type="multipart/form-data")
    assert res.status_code == 409


def test_installable_app_files(setup):
    import json

    client, _ = setup
    res = client.get("/manifest.webmanifest")
    assert res.status_code == 200 and res.mimetype == "application/manifest+json"
    manifest = json.loads(res.data)
    assert manifest["display"] == "standalone" and manifest["start_url"].startswith("/")
    for icon in manifest["icons"]:
        icon_res = client.get(icon["src"])
        assert icon_res.status_code == 200 and icon_res.mimetype == "image/png"
        icon_res.close()
    sw = client.get("/sw.js")
    assert sw.status_code == 200 and "javascript" in sw.mimetype and b"addEventListener" in sw.data
    sw.close()
    offline = client.get("/static/offline.html")
    assert offline.status_code == 200 and b"python app.py" in offline.data
    offline.close()
    page = client.get("/").data
    assert b'rel="manifest"' in page and b"/sw.js" in page and b'href="#/upload"' in page


def test_iphone_heic_photos_can_be_uploaded(setup):
    pillow_heif = pytest.importorskip("pillow_heif")
    from PIL import Image

    from vision.faces import decode_image

    pillow_heif.register_heif_opener()
    buf = io.BytesIO()
    Image.fromarray(np.full((120, 160, 3), (200, 40, 10), np.uint8)).save(buf, format="HEIF")
    img = decode_image(buf.getvalue())
    assert img is not None and img.shape == (120, 160, 3)
    assert img[60, 80, 2] > 150 and img[60, 80, 0] < 60    # red stays red (BGR order)

    client, _ = setup
    res = client.post("/api/detect", data={"file": (io.BytesIO(buf.getvalue()), "IMG_0001.HEIC")},
                      content_type="multipart/form-data")
    assert res.status_code == 200 and res.json["type"] == "image"
