import numpy as np
import pytest

from vision.distance import estimate_direction, estimate_distance
from vision.faces import crop_face, square_box
from vision.people import validate_name
from vision.recognizer_model import FaceRecognitionCNN, count_parameters
from vision.tracker import FaceTracker


def test_distance_doubles_when_object_looks_half_as_big():
    near = estimate_distance((0, 0, 100, 400), 1280, "person")
    far = estimate_distance((0, 0, 50, 200), 1280, "person")
    assert far == pytest.approx(2 * near, rel=0.02)
    assert estimate_distance((0, 0, 0, 0), 1280, "person") is None


def test_person_cut_off_by_the_photo_edge_uses_width():
    # waist-up portrait: the box reaches the bottom edge, so its height is only part of the body
    full_height = estimate_distance((400, 100, 800, 1100), 1200, "person")
    cut_off = estimate_distance((400, 100, 800, 1600), 1200, "person", frame_height=1600)
    assert cut_off == estimate_distance((0, 0, 400, 10), 1200, "face") * 0.5 / 0.15
    assert cut_off != full_height


def test_close_up_person_is_as_near_as_their_face():
    # a real webcam frame: face 0.5 m away, the "person" box stops 9 px above the bottom edge
    face = estimate_distance((660, 301, 1203, 864), 1920, "face")
    person = estimate_distance((294, 102, 1756, 1071), 1920, "person", frame_height=1080)
    assert face == pytest.approx(0.5, abs=0.1)
    assert person == pytest.approx(face, abs=0.2)          # was 3.1 m before the fix
    # head and shoulders, even without knowing the frame size: too squat to be a whole body
    assert estimate_distance((294, 102, 1756, 1071), 1920, "person") == person


def test_whole_person_in_the_middle_of_the_frame_still_uses_height():
    # standing 3-4 m away, well inside a 1080p frame
    box = (900, 300, 1050, 800)
    expected = round(1.70 * 1662.77 / 500, 2)
    assert estimate_distance(box, 1920, "person", frame_height=1080) == pytest.approx(expected, abs=0.02)


def test_labels_scale_with_image_size():
    from vision.drawing import text_scale

    assert text_scale(np.zeros((480, 640, 3), np.uint8)) < 1
    assert text_scale(np.zeros((5712, 4284, 3), np.uint8)) > 4  # 24 MP iPhone photo


def test_direction():
    assert estimate_direction((0, 0, 100, 100), 900) == "left"
    assert estimate_direction((400, 0, 500, 100), 900) == "center"
    assert estimate_direction((800, 0, 900, 100), 900) == "right"


def test_square_box_adds_margin_and_stays_inside_image():
    x1, y1, x2, y2 = square_box((10, 10, 50, 90), 100, 100, margin=0.15)
    assert (x1, y1) == (0, 0) and x2 <= 100 and y2 <= 100
    crop = crop_face(np.zeros((100, 100, 3), np.uint8), (40, 40, 60, 60), margin=0.0)
    assert crop.shape[:2] == (20, 20)


def test_tracker_keeps_the_same_id_for_a_moving_face():
    tracker = FaceTracker()
    first = tracker.update([(0, 0, 100, 100), (300, 300, 400, 400)])
    second = tracker.update([(305, 305, 405, 405), (5, 5, 105, 105)])
    assert second == [first[1], first[0]]
    assert tracker.update([(700, 700, 800, 800)])[0] not in first


def test_tracker_vote_smooths_names():
    tracker = FaceTracker()
    tid = tracker.update([(0, 0, 10, 10)])[0]
    for name in ["Ada", "Ada", "Unknown"]:
        voted = tracker.vote(tid, name)
    assert voted == "Ada"


@pytest.mark.parametrize("name", ["Pelumi", "Person_1", "Mary-Jane O.", "a1"])
def test_valid_names(name):
    assert validate_name(f"  {name} ") == name


@pytest.mark.parametrize("name", ["", "../etc", "a/b", "__other__", ".hidden", "x" * 60, "a..b"])
def test_invalid_names(name):
    with pytest.raises(ValueError):
        validate_name(name)


def test_cnn_shapes():
    import torch

    model = FaceRecognitionCNN(num_classes=3).eval()
    logits, emb = model(torch.zeros(2, 3, 112, 112))
    assert logits.shape == (2, 3) and emb.shape == (2, 128)
    assert torch.allclose(emb.norm(dim=1), torch.ones(2), atol=1e-4)
    assert 1_000_000 < count_parameters(model) < 1_500_000


class TwoFaceDetector:
    """One unsure face (0.55) and one clear face (0.90)."""

    def detect(self, img, conf=None):
        return [(10, 10, 110, 110, 0.55), (130, 10, 230, 110, 0.90)]


class EveryoneIsAda:
    def predict(self, crops):
        from vision.recognizer import Recognition

        return [Recognition(name="Ada", known=True, best_match="Ada", probability=0.99, similarity=0.99,
                            embedding=np.zeros(128, np.float32)) for _ in crops]


def test_unsure_unknown_faces_are_hidden_but_known_people_are_not():
    import config
    from vision.pipeline import VisionPipeline

    assert config.UNKNOWN_FACE_CONF == 0.6
    pipeline = VisionPipeline(device="cpu", load_objects=False, auto_enroll=False, log=lambda m: None)
    pipeline.face_detector = TwoFaceDetector()
    frame = np.random.default_rng(0).integers(0, 256, (240, 240, 3), dtype=np.uint8)

    result = pipeline.process(frame)                      # no recognizer: both faces are Unknown
    assert [f["detector_confidence"] for f in result["faces"]] == [0.9]
    assert result["counts"] == {"objects": 0, "faces": 1, "known_faces": 0, "unknown_faces": 1}

    pipeline.recognizer = EveryoneIsAda()                 # recognised people show from FACE_CONF (0.5)
    result = pipeline.process(frame)
    assert [(f["name"], f["detector_confidence"]) for f in result["faces"]] == [("Ada", 0.55), ("Ada", 0.9)]


def test_registration_takes_120_photos():
    import config
    from vision.live import LiveSession

    assert config.ENROLL_MIN_IMAGES == 120
    assert LiveSession(pipeline=None).needed == 120
