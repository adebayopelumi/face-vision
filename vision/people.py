"""Manage the people the recognizer knows (one folder of face crops per person)."""
from __future__ import annotations

import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

import config
from vision.faces import list_images, write_image

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.\-]{0,47}")


def validate_name(name: str) -> str:
    """Names become folder names, so only letters, numbers, spaces, '_', '-', '.' are allowed."""
    name = (name or "").strip()
    if not NAME_RE.fullmatch(name) or ".." in name:
        raise ValueError(
            f"Invalid name {name!r}: use 1-48 letters, numbers, spaces, '_', '-' or '.', starting with a letter or number"
        )
    return name


def _known_dir(known_dir: Path | None) -> Path:
    return Path(known_dir or config.KNOWN_DIR)


def list_people(known_dir: Path | None = None) -> list[dict]:
    root = _known_dir(known_dir)
    if not root.is_dir():
        return []
    return [
        {"name": d.name, "images": len(list_images(d))}
        for d in sorted(root.iterdir(), key=lambda p: p.name.lower())
        if d.is_dir() and not d.name.startswith(".")
    ]


def next_person_name(known_dir: Path | None = None) -> str:
    root = _known_dir(known_dir)
    n = 1
    while (root / f"Person_{n}").exists():
        n += 1
    return f"Person_{n}"


def add_face_images(name: str, crops: list[np.ndarray], known_dir: Path | None = None) -> int:
    folder = _known_dir(known_dir) / validate_name(name)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for i, crop in enumerate(crops):
        write_image(folder / f"upload_{stamp}_{i:03d}.jpg", crop)
    return len(crops)


def rename_person(old: str, new: str, known_dir: Path | None = None,
                  recognizer_path: Path | None = None) -> bool:
    """Rename a person. The trained model is updated too, so no retraining is needed."""
    old, new = validate_name(old), validate_name(new)
    root = _known_dir(known_dir)
    src, dst = root / old, root / new
    if not src.is_dir():
        raise KeyError(f"No person called {old!r}")
    if dst.exists() and not dst.samefile(src):
        raise ValueError(f"A person called {new!r} already exists")
    src.rename(dst)
    return _rename_in_checkpoint(old, new, Path(recognizer_path or config.FACE_RECOGNIZER_PATH))


def merge_people(source: str, into: str, known_dir: Path | None = None) -> int:
    """Move all of `source`'s photos into `into` (one person enrolled twice). Retrain afterwards."""
    source, into = validate_name(source), validate_name(into)
    root = _known_dir(known_dir)
    src, dst = root / source, root / into
    if not src.is_dir():
        raise KeyError(f"No person called {source!r}")
    if not dst.is_dir():
        raise KeyError(f"No person called {into!r}")
    if src.samefile(dst):
        raise ValueError("Cannot merge a person into themselves")
    moved = 0
    for p in list_images(src):
        target = dst / p.name
        if target.exists():
            target = dst / f"{source}_{p.name}"
        shutil.move(str(p), str(target))
        moved += 1
    shutil.rmtree(src)
    return moved


def delete_person(name: str, known_dir: Path | None = None) -> None:
    folder = _known_dir(known_dir) / validate_name(name)
    if not folder.is_dir():
        raise KeyError(f"No person called {name!r}")
    shutil.rmtree(folder)


def _rename_in_checkpoint(old: str, new: str, path: Path) -> bool:
    if not path.exists():
        return False
    from vision.recognizer_model import load_checkpoint, save_payload

    ckpt = load_checkpoint(path)
    if old not in ckpt["classes"]:
        return False
    ckpt["classes"] = [new if c == old else c for c in ckpt["classes"]]
    save_payload(path, ckpt)
    return True
