import pytest

import config
from vision.faces import write_image
from vision.people import rename_person
from vision.recognizer import FaceRecognizer
from vision.recognizer_model import load_checkpoint
from vision.training import NotEnoughData, train_recognizer
from tests.helpers import pattern_face

QUIET = {"log": lambda message: None}


def make_people(names, n=24):
    for name in names:
        for i in range(n):
            write_image(config.KNOWN_DIR / name / f"{i:03d}.jpg", pattern_face(name, seed=i))


def test_needs_at_least_two_people():
    make_people(["Alpha"])
    with pytest.raises(NotEnoughData):
        train_recognizer(epochs=1, device="cpu", **QUIET)


def test_train_recognize_retrain_and_rename():
    make_people(["Alpha", "Beta", "Gamma"])
    summary = train_recognizer(epochs=15, batch_size=16, device="cpu", warm_start=False, **QUIET)
    assert summary["classes"] == ["Alpha", "Beta", "Gamma"]
    assert summary["val_accuracy"] >= 0.8
    assert (config.RUNS_DIR / "face_recognizer").exists()

    rec = FaceRecognizer(device="cpu")
    tests = [("Alpha", 900), ("Beta", 901), ("Gamma", 902), ("Alpha", 903), ("Beta", 904), ("Gamma", 905)]
    predictions = rec.predict([pattern_face(kind, seed) for kind, seed in tests])
    correct = sum(p.best_match == kind for p, (kind, _) in zip(predictions, tests))
    assert correct >= 5
    assert all(len(p.embedding) == 128 for p in predictions)

    # Retraining with a new person reuses the previous model (warm start).
    make_people(["Delta"], n=12)
    for i in range(12):  # Delta: a mix of red and green, still distinct from the others
        write_image(config.KNOWN_DIR / "Delta" / f"{i:03d}.jpg",
                    (pattern_face("Alpha", i) // 2 + pattern_face("Beta", i) // 2))
    summary = train_recognizer(epochs=3, batch_size=16, device="cpu", warm_start=True, **QUIET)
    assert summary["warm_start"] and "Delta" in summary["classes"]

    assert rename_person("Alpha", "Ada")
    assert load_checkpoint(config.FACE_RECOGNIZER_PATH)["classes"][0] == "Ada"
    assert (config.KNOWN_DIR / "Ada").is_dir()
