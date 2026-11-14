"""Step 1 - take photos of a person with your webcam.

    python capture_faces.py --name Pelumi
    python capture_faces.py --name Pelumi --from-folder ~/Pictures/me   # import photos instead

Photos are saved, unchanged, to data/raw/<name>/. Next, draw boxes around the
faces with label_faces.py.

Keys:  SPACE = take one photo   A = automatic photos on/off   Q = quit
Tip:   turn your head left/right/up/down, move closer and further away,
       and try different lighting. Variety makes the models much better.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

import config
from vision.drawing import draw_text_lines
from vision.faces import list_images, write_image
from vision.people import validate_name


def import_folder(src: Path, dest: Path) -> int:
    images = list_images(src, recursive=True)
    for p in images:
        shutil.copy2(p, dest / f"import_{p.stem}{p.suffix.lower()}")
    return len(images)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="person's name (becomes the folder name)")
    ap.add_argument("--count", type=int, default=150, help="how many photos to take this session")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--interval", type=float, default=0.4, help="seconds between automatic photos")
    ap.add_argument("--from-folder", type=Path, help="import existing photos instead of using the webcam")
    args = ap.parse_args()

    name = validate_name(args.name)
    out_dir = config.RAW_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_folder:
        n = import_folder(args.from_folder.expanduser(), out_dir)
        print(f"Imported {n} photos into {out_dir}")
        return 0

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Could not open the webcam. On a Mac, allow camera access for your Terminal app in "
              "System Settings > Privacy & Security > Camera.")
        return 1

    start_count = len(list_images(out_dir))
    saved, auto, last_shot, flash_until = 0, False, 0.0, 0.0
    window = f"Capture photos of {name}"
    print(__doc__)
    last_frame_at = time.time()
    try:
        while saved < args.count:
            ok, frame = cap.read()
            if not ok:
                # Cameras often return empty frames while starting up (or when an iPhone
                # Continuity Camera connects), so keep trying for a few seconds first.
                if time.time() - last_frame_at > 5:
                    print("Lost the camera feed. Close other apps using the camera (FaceTime, Zoom, "
                          "Photo Booth) or try another camera with --camera 1.")
                    break
                time.sleep(0.05)
                continue
            last_frame_at = time.time()
            now = time.time()
            take = auto and now - last_shot >= args.interval

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                auto = not auto
            if key == ord(" "):
                take = True

            if take:
                write_image(out_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg", frame)
                saved += 1
                last_shot = now
                flash_until = now + 0.08

            view = cv2.flip(frame, 1)  # mirror the preview so it feels natural (saved photo is not mirrored)
            lines = [
                f"{name}: {start_count + saved} photos ({saved}/{args.count} this session)",
                f"SPACE photo | A auto {'ON' if auto else 'off'} | Q quit",
                "Turn your head, change distance and lighting",
            ]
            draw_text_lines(view, lines, scale=0.7)
            if now < flash_until:
                cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (255, 255, 255), 12)
            cv2.imshow(window, view)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved} new photos to {out_dir} ({start_count + saved} in total).")
    print("Next: python label_faces.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
