"""Step 4 - train your face-recognition CNN (who is this face?).

    python train_recognizer.py                 # 40 epochs
    python train_recognizer.py --epochs 80 --fresh

Learns from the face crops in data/known_faces/<person>/ (label_faces.py and the
automatic unknown-face capture put them there). Needs at least 2 people, or 1
person plus photos of other people in data/other_faces/.

Saves models/face_recognizer.pt, plus loss/accuracy curves and a confusion
matrix in runs/face_recognizer/<date>/.
"""
from __future__ import annotations

import argparse
import sys

from vision.training import NotEnoughData, train_recognizer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    ap.add_argument("--val-split", type=float, default=0.2, help="share of photos kept for validation")
    ap.add_argument("--patience", type=int, default=15, help="stop after this many epochs without improvement")
    ap.add_argument("--device", default=None, help="auto, cpu, mps or cuda")
    ap.add_argument("--fresh", action="store_true", help="start from random weights, ignore the previous model")
    args = ap.parse_args()
    try:
        train_recognizer(epochs=args.epochs, batch_size=args.batch, lr=args.lr, val_split=args.val_split,
                         patience=args.patience, device=args.device, warm_start=not args.fresh)
    except NotEnoughData as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
