"""Point every folder at a throw-away temp directory BEFORE config.py is imported."""
import os
import shutil
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="face_vision_tests_"))
_DIRS = {"DATA_DIR": "data", "DATASET_DIR": "datasets/faces", "MODELS_DIR": "models",
         "RUNS_DIR": "runs", "OUTPUTS_DIR": "outputs"}
for key, sub in _DIRS.items():
    os.environ[f"FV_{key}"] = str(_TMP / sub)
os.environ["FV_DEVICE"] = "cpu"
os.environ["FV_LOAD_OBJECTS"] = "false"
os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture(autouse=True)
def clean_dirs():
    """Every test starts with empty data/models folders."""
    for sub in _DIRS.values():
        shutil.rmtree(_TMP / sub, ignore_errors=True)
    yield


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TMP, ignore_errors=True)
