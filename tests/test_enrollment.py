import numpy as np

import config
from vision.enrollment import UNSORTED, UnknownFaceManager
from vision.faces import list_images
from tests.helpers import noise_face


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_video_track_becomes_a_person_after_enough_crops():
    m = UnknownFaceManager(min_images=3)
    assert m.add(noise_face(1), hint="track-1").saved
    assert m.add(noise_face(2), hint="track-1").enrolled_name is None
    result = m.add(noise_face(3), hint="track-1")
    assert result.enrolled_name == "Person_1"
    assert len(list_images(config.KNOWN_DIR / "Person_1")) == 3
    assert m.list_groups() == []
    # the same track is not captured again while the model retrains
    assert not m.add(noise_face(4), hint="track-1").saved


def test_similar_embeddings_share_a_group_and_different_ones_do_not():
    m = UnknownFaceManager(min_images=10, group_sim=0.8)
    a = m.add(noise_face(1), embedding=unit([1, 0, 0]))
    b = m.add(noise_face(2), embedding=unit([0.95, 0.1, 0]))
    c = m.add(noise_face(3), embedding=unit([0, 1, 0]))
    assert a.group_id == b.group_id != c.group_id


def test_enrolled_person_is_not_recaptured_until_retrained():
    m = UnknownFaceManager(min_images=2, group_sim=0.8)
    m.add(noise_face(1), embedding=unit([1, 0, 0]))
    assert m.add(noise_face(2), embedding=unit([1, 0.05, 0])).enrolled_name == "Person_1"
    assert not m.add(noise_face(3), embedding=unit([1, 0, 0.05])).saved
    m.refresh(None)  # what happens after retraining
    assert m.add(noise_face(4), embedding=unit([1, 0, 0.05])).saved


def test_photos_without_embedding_go_to_unsorted_and_wait_for_a_name():
    m = UnknownFaceManager(min_images=2)
    for seed in range(4):
        result = m.add(noise_face(seed))
        assert result.group_id == UNSORTED and result.enrolled_name is None
    assert m.enroll_group(UNSORTED, "Ada") == "Ada"
    assert len(list_images(config.KNOWN_DIR / "Ada")) == 4


def test_cooldown_between_saved_crops():
    m = UnknownFaceManager(min_images=10, save_interval=1.0)
    assert m.add(noise_face(1), hint="t", now=100.0).saved
    assert not m.add(noise_face(2), hint="t", now=100.5).saved
    assert m.add(noise_face(3), hint="t", now=101.5).saved


def test_tiny_or_blurry_faces_are_ignored():
    m = UnknownFaceManager()
    assert not m.add(noise_face(1, size=20), hint="t").saved
    assert not m.add(np.full((96, 96, 3), 128, np.uint8), hint="t").saved


def test_groups_survive_a_restart():
    UnknownFaceManager(min_images=10).add(noise_face(1), hint="t")
    groups = UnknownFaceManager(min_images=10).list_groups()
    assert len(groups) == 1 and groups[0]["images"] == 1
