"""Step 2 - draw boxes around the faces in your photos (your own labelling tool).

    python label_faces.py                    # label every photo in data/raw/ not labelled yet
    python label_faces.py --person Pelumi    # only one person's photos
    python label_faces.py --assist           # pre-draw boxes with your current face detector
    python label_faces.py --relabel          # go through photos you already labelled again

Draw boxes around FACES only (forehead to chin, ear to ear), never around the
whole person: people's bodies are already found by the object detector.

For each photo you save:
  * the photo and a YOLO label file go into datasets/faces/  -> trains the face DETECTOR
  * the face in the FIRST box goes into data/known_faces/<person>/ -> trains the face RECOGNIZER
    (so if a photo has several people, draw the box around <person> first)

Mouse: click and drag to draw a box.
Keys:  ENTER or SPACE = save and next    U = undo last box    C = clear all boxes
       B = this photo has no face (saved as a background example)
       S = skip for now                  Q or ESC = quit (your progress is kept)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2

import config
from vision.drawing import draw_text_lines
from vision.faces import box_area, crop_face, list_images, read_image, write_image

MAX_W, MAX_H = 1280, 800
MANIFEST = config.DATASET_DIR / "labelled.json"
WINDOW = "Label faces"


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {}


def save_manifest(manifest: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, MANIFEST)


def choose_split(manifest: dict) -> str:
    """Every 5th labelled photo goes to the validation set (20%)."""
    return "val" if len(manifest) % 5 == 4 else "train"


def yolo_lines(boxes, w: int, h: int) -> list[str]:
    lines = []
    for x1, y1, x2, y2 in boxes:
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")  # class 0 = face
    return lines


def contains(outer, inner, frac: float = 0.9) -> bool:
    """True if (almost) all of `inner` lies inside `outer`."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return area > 0 and max(0, ix2 - ix1) * max(0, iy2 - iy1) / area >= frac


def outer_boxes(boxes) -> set[int]:
    """Indexes of boxes drawn around another box (e.g. around the whole person instead of the face)."""
    return {i for i, b in enumerate(boxes) for j, o in enumerate(boxes) if i != j and contains(b, o)}


def without_outer_boxes(boxes) -> list:
    outer = outer_boxes(boxes)
    keep = [b for i, b in enumerate(boxes) if i not in outer]
    return keep or [min(boxes, key=box_area)]  # the same box drawn twice: keep one


def fix_nested_labels(manifest: dict) -> int:
    """Photos saved with a box around the face box: keep only the face box."""
    fixed = 0
    for key, entry in list(manifest.items()):
        if not outer_boxes(entry["boxes"]):
            continue
        person, name = key.split("/", 1)
        path = config.RAW_DIR / person / name
        img = read_image(path)
        if img is None:
            continue
        save_example(person, path, img, without_outer_boxes(entry["boxes"]), manifest)
        fixed += 1
    return fixed


def save_example(person: str, path: Path, img, boxes: list, manifest: dict) -> None:
    key = f"{person}/{path.name}"
    stem = f"{person}__{path.stem}"
    old = manifest.get(key)
    split = old["split"] if old else choose_split(manifest)
    h, w = img.shape[:2]

    write_image(config.DATASET_DIR / "images" / split / f"{stem}.jpg", img)
    label_path = config.DATASET_DIR / "labels" / split / f"{stem}.txt"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(yolo_lines(boxes, w, h)) + ("\n" if boxes else ""))

    crop_path = config.KNOWN_DIR / person / f"{path.stem}.jpg"
    if boxes:
        write_image(crop_path, crop_face(img, boxes[0]))
    elif crop_path.exists():
        crop_path.unlink()

    manifest[key] = {"split": split, "boxes": [list(map(int, b)) for b in boxes]}
    save_manifest(manifest)


class BoxDrawer:
    def __init__(self, scale: float, img_w: int, img_h: int):
        self.scale, self.w, self.h = scale, img_w, img_h
        self.boxes: list[list[int]] = []
        self.start = None
        self.current = None

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = self.current = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.start:
            self.current = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.start:
            (sx, sy), self.start, self.current = self.start, None, None
            x1, x2 = sorted((sx, x))
            y1, y2 = sorted((sy, y))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                to_img = lambda v, lim: int(min(max(v / self.scale, 0), lim))  # noqa: E731
                self.boxes.append([to_img(x1, self.w), to_img(y1, self.h), to_img(x2, self.w), to_img(y2, self.h)])


def render(disp, drawer: BoxDrawer, person: str, header: str, message: str):
    frame = disp.copy()
    s = drawer.scale
    for i, (x1, y1, x2, y2) in enumerate(drawer.boxes):
        color = (0, 220, 255) if i == 0 else (255, 200, 0)
        p1, p2 = (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s))
        cv2.rectangle(frame, p1, p2, color, 2)
        cv2.putText(frame, f"{person}'s face" if i == 0 else "other face", (p1[0], max(15, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    if drawer.start and drawer.current:
        cv2.rectangle(frame, drawer.start, drawer.current, (0, 255, 0), 1)
    lines = [header,
             f"Box FACES only: forehead to chin, ear to ear. The first box is {person}'s face.",
             "drag = box | ENTER save | U undo | C clear | B no face | S skip | Q quit"]
    if message:
        lines.append(message)
    draw_text_lines(frame, lines, colors=[None, None, None, (0, 220, 255)])
    return frame


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", help="only label this person's photos")
    ap.add_argument("--relabel", action="store_true", help="also show photos that are already labelled")
    ap.add_argument("--assist", action="store_true", help="pre-draw boxes with models/face_detector.pt")
    args = ap.parse_args()

    if not config.RAW_DIR.is_dir():
        print(f"No photos yet. Run capture_faces.py first (looking in {config.RAW_DIR}).")
        return 1
    people = sorted(d for d in config.RAW_DIR.iterdir() if d.is_dir())
    if args.person:
        people = [d for d in people if d.name == args.person]
    manifest = load_manifest()
    fixed = fix_nested_labels(manifest)
    if fixed:
        print(f"Fixed {fixed} labelled photo(s) that had a box around the face box: only the face box is kept.")
    todo = [(d.name, p) for d in people for p in list_images(d)
            if args.relabel or f"{d.name}/{p.name}" not in manifest]
    if not todo:
        print("Nothing to label - every photo is done. Next: python train_detector.py")
        return 0

    detector = None
    if args.assist:
        from vision.face_detector import FaceDetector
        detector = FaceDetector.load_if_exists()
        if detector is None:
            print("No face detector trained yet, so --assist is off.")

    print(__doc__)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    done = 0
    for idx, (person, path) in enumerate(todo, start=1):
        img = read_image(path)
        if img is None:
            print(f"Could not read {path}, skipping.")
            continue
        h, w = img.shape[:2]
        scale = min(1.0, MAX_W / w, MAX_H / h)
        disp = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1 else img
        drawer = BoxDrawer(scale, w, h)
        previous = manifest.get(f"{person}/{path.name}")
        if previous:
            drawer.boxes = [list(b) for b in previous["boxes"]]
        elif detector:
            found = sorted(detector.detect(img), key=box_area, reverse=True)
            drawer.boxes = [list(b[:4]) for b in found]
        cv2.setMouseCallback(WINDOW, drawer.on_mouse)
        header = f"[{idx}/{len(todo)}] {person}/{path.name}"
        message = ""
        while True:
            cv2.imshow(WINDOW, render(disp, drawer, person, header, message))
            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                key = ord("q")
            if key in (13, 10, 32):
                if not drawer.boxes:
                    message = "Draw a box first, or press B if there is no face."
                    continue
                if outer_boxes(drawer.boxes):
                    message = "One box is around another box. Box only the FACE, not the whole person: U undo, C clear."
                    continue
                save_example(person, path, img, drawer.boxes, manifest)
                done += 1
                break
            if key == ord("b"):
                save_example(person, path, img, [], manifest)
                done += 1
                break
            if key == ord("u") and drawer.boxes:
                drawer.boxes.pop()
            elif key == ord("c"):
                drawer.boxes.clear()
            elif key == ord("s"):
                break
            elif key in (ord("q"), 27):
                cv2.destroyAllWindows()
                print(f"Saved {done} labels. Run label_faces.py again to continue.")
                return 0
    cv2.destroyAllWindows()
    print(f"Saved {done} labels. Next: python train_detector.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
