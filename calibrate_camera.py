"""Optional - measure your webcam's focal length so distances are more accurate.

    python calibrate_camera.py --distance 1.0

Sit so your face is exactly --distance metres from the camera (measure it),
look at the camera and press C. Saves models/camera.json, which the distance
estimate uses from then on. Needs your trained face detector.
"""
from __future__ import annotations

import argparse
import statistics
import sys

import cv2

import config
from vision.distance import save_calibration
from vision.face_detector import FaceDetector
from vision.faces import box_area


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distance", type=float, default=1.0, help="your face's distance from the camera (m)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--face-width", type=float, default=config.FACE_WIDTH_M, help="your face width (m)")
    args = ap.parse_args()

    detector = FaceDetector.load_if_exists()
    if detector is None:
        print("Train the face detector first (train_detector.py).")
        return 1
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Could not open the webcam.")
        return 1

    widths: list[int] = []
    collecting = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            faces = sorted(detector.detect(frame), key=box_area, reverse=True)
            if faces:
                x1, y1, x2, y2, _ = faces[0]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                if collecting:
                    widths.append(x2 - x1)
            text = (f"Collecting {len(widths)}/30" if collecting
                    else f"Face {args.distance} m from the camera, then press C (Q quits)")
            cv2.putText(frame, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Calibrate distance", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 0
            if key == ord("c"):
                collecting, widths = True, []
            if collecting and len(widths) >= 30:
                focal = statistics.median(widths) * args.distance / args.face_width
                path = save_calibration(focal, frame.shape[1])
                print(f"Focal length {focal:.0f} px saved to {path}")
                return 0
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
