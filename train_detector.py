"""Step 3 - train your own YOLO face DETECTOR (where are the faces?) on the boxes you drew.

    python train_detector.py                       # from scratch (random weights), 100 epochs
    python train_detector.py --epochs 200 --imgsz 640
    python train_detector.py --pretrained          # transfer learning, see below

From scratch (default): the YOLOv8n network starts with random weights and
learns faces only from your labelled photos. This is fully "your" model, but it
needs more photos (300+ is a good start) and more epochs.

--pretrained: starts from YOLOv8n's general COCO weights (which know edges and
shapes but have no "face" class) and fine-tunes on your boxes. It is still
trained on your data, just not from zero, and works with far fewer photos.

Saves models/face_detector.pt. Ultralytics also saves charts (results.png,
confusion matrix, precision-recall curves) in runs/face_detector/<date>/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import config
from vision.device import pick_device, yolo_device
from vision.faces import list_images


def dataset_summary() -> dict:
    out = {}
    for split in ("train", "val"):
        images = list_images(config.DATASET_DIR / "images" / split)
        boxes = 0
        for img in images:
            label = config.DATASET_DIR / "labels" / split / f"{img.stem}.txt"
            if label.exists():
                boxes += sum(1 for line in label.read_text().splitlines() if line.strip())
        out[split] = {"images": len(images), "faces": boxes}
    return out


def write_data_yaml() -> Path:
    path = config.DATASET_DIR / "faces.yaml"
    path.write_text(
        f"path: {config.DATASET_DIR}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: face\n"
    )
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640, help="training image size in pixels")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--arch", default="yolov8n", help="YOLO architecture: yolov8n, yolov8s, yolo11n ...")
    ap.add_argument("--pretrained", action="store_true", help="fine-tune from COCO weights instead of random")
    ap.add_argument("--patience", type=int, default=50, help="stop after this many epochs without improvement")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--device", default=None, help="auto, cpu, mps or cuda")
    args = ap.parse_args()

    counts = dataset_summary()
    print(f"Dataset: {counts['train']['images']} training photos ({counts['train']['faces']} faces), "
          f"{counts['val']['images']} validation photos ({counts['val']['faces']} faces)")
    if counts["train"]["faces"] < 10 or counts["val"]["images"] < 2:
        print("Not enough labelled photos yet. Label at least ~20 photos with label_faces.py "
              "(every 5th one goes to validation).")
        return 1

    from ultralytics import YOLO

    if args.pretrained:
        model = YOLO(str(config.MODELS_DIR / f"{args.arch}.pt"))  # downloads COCO weights if needed
        start = f"fine-tuned from COCO-pretrained {args.arch}"
    else:
        model = YOLO(f"{args.arch}.yaml")  # the network layout only; every weight starts random
        start = f"{args.arch} trained from scratch (random initial weights)"
    print(f"Model: {start}")

    device = pick_device(args.device)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model.train(
        data=str(write_data_yaml()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=yolo_device(device),
        workers=args.workers,
        patience=args.patience,
        pretrained=args.pretrained,
        project=str(config.RUNS_DIR / "face_detector"),
        name=stamp,
        seed=0,
        plots=True,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        best = save_dir / "weights" / "last.pt"
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = config.FACE_DETECTOR_PATH.with_name("face_detector.pt.tmp")
    shutil.copy2(best, tmp)
    os.replace(tmp, config.FACE_DETECTOR_PATH)

    metrics = {k: round(float(v), 4) for k, v in (model.trainer.metrics or {}).items()}
    summary = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "start": start,
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "device": device,
        "dataset": counts,
        "metrics": metrics,
        "run_dir": str(save_dir),
    }
    config.FACE_DETECTOR_PATH.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {config.FACE_DETECTOR_PATH}")
    for key in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
        if key in metrics:
            print(f"  {key.split('/')[1].replace('(B)', ''):10s} {metrics[key]:.3f}")
    print(f"Charts: {save_dir}")
    print("Next: python train_recognizer.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
