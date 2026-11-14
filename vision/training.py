"""Train the face-recognition CNN on the crops in data/known_faces/<person>/."""
from __future__ import annotations

import copy
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import config
from vision.device import pick_device
from vision.faces import list_images, read_image
from vision.recognizer_model import (
    FaceRecognitionCNN,
    count_parameters,
    eval_transform,
    load_checkpoint,
    save_checkpoint,
    score_batch,
    train_transform,
)


# Two "people" whose average embeddings are this similar may be one person enrolled twice.
# (Training pushes the two entries apart, so even a true duplicate rarely scores above ~0.8.)
DUPLICATE_SIM = 0.7


class NotEnoughData(RuntimeError):
    pass


class FaceCrops(Dataset):
    def __init__(self, images: list[np.ndarray], labels: list[int], transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def collect_classes(min_images: int) -> tuple[list[str], list[list[Path]], dict[str, int]]:
    """One class per folder in data/known_faces, plus an optional "__other__" class."""
    classes, items, skipped = [], [], {}
    if config.KNOWN_DIR.is_dir():
        for folder in sorted((d for d in config.KNOWN_DIR.iterdir() if d.is_dir()), key=lambda d: d.name.lower()):
            images = list_images(folder)
            if len(images) < min_images:
                skipped[folder.name] = len(images)
                continue
            classes.append(folder.name)
            items.append(images)
    others = list_images(config.OTHER_DIR, recursive=True)
    if len(others) >= min_images:
        classes.append(config.OTHER_CLASS)
        items.append(others)
    return classes, items, skipped


def _load(paths: list[Path], size: int) -> list[np.ndarray]:
    """Read crops once and keep them in memory as RGB, slightly larger than the CNN input."""
    cache = int(round(size * 1.15))
    out = []
    for p in paths:
        img = read_image(p)
        if img is None:
            continue
        img = cv2.resize(img, (cache, cache), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return out


def _warm_start(model: FaceRecognitionCNN, classes: list[str], log) -> bool:
    """Start from the previous model's weights so retraining is quick."""
    path = config.FACE_RECOGNIZER_PATH
    if not path.exists():
        return False
    try:
        ckpt = load_checkpoint(path)
    except Exception as exc:  # broken or old file: train from scratch instead
        log(f"Could not reuse the previous model ({exc}); starting from random weights.")
        return False
    own = model.state_dict()
    old = ckpt["state_dict"]
    copied = {k: v for k, v in old.items()
              if k in own and not k.startswith("classifier.") and v.shape == own[k].shape}
    weight = own["classifier.weight"].clone()
    kept = 0
    if old["classifier.weight"].shape[1] == weight.shape[1]:
        for i, name in enumerate(classes):
            if name in ckpt["classes"]:
                weight[i] = old["classifier.weight"][ckpt["classes"].index(name)]
                kept += 1
    own.update(copied)
    own["classifier.weight"] = weight
    model.load_state_dict(own)
    log(f"Warm start: reused the previous model's layers and {kept} people's class vectors.")
    return True


def _run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x, y if training else None)  # margin only while training
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += int((logits.argmax(1) == y).sum())
            seen += len(y)
    return total_loss / max(seen, 1), correct / max(seen, 1)


def _embed_all(model, images: list[np.ndarray], img_size: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    tf = eval_transform(img_size)
    embs, probs = [], []
    for i in range(0, len(images), 64):
        batch = torch.stack([tf(im) for im in images[i:i + 64]]).to(device)
        emb, _, prob = score_batch(model, batch)
        embs.append(emb.cpu().numpy())
        probs.append(prob.cpu().numpy())
    return np.concatenate(embs), np.concatenate(probs)


def _save_reports(report_dir: Path, history: list[dict], classes: list[str], confusion: np.ndarray) -> None:
    from matplotlib.figure import Figure  # object-oriented API: safe in background threads

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "history.json").write_text(json.dumps(history, indent=1))
    epochs = [h["epoch"] for h in history]
    fig = Figure(figsize=(11, 4))
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], label="validation")
    ax1.set(title="Loss", xlabel="epoch")
    ax1.legend()
    ax2.plot(epochs, [h["train_acc"] for h in history], label="train")
    ax2.plot(epochs, [h["val_acc"] for h in history], label="validation")
    ax2.set(title="Accuracy", xlabel="epoch", ylim=(0, 1.02))
    ax2.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "curves.png", dpi=110)

    n = len(classes)
    fig = Figure(figsize=(1.2 + 0.7 * n, 1.0 + 0.6 * n))
    ax = fig.subplots()
    ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(n), classes, rotation=45, ha="right")
    ax.set_yticks(range(n), classes)
    ax.set(xlabel="predicted", ylabel="true", title="Validation confusion matrix")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(confusion[i, j]), ha="center", va="center",
                    color="white" if confusion[i, j] > confusion.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrix.png", dpi=110)


def train_recognizer(
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    val_split: float = 0.2,
    img_size: int | None = None,
    device: str | None = None,
    warm_start: bool = True,
    patience: int = 15,
    seed: int = 0,
    min_images: int | None = None,
    log: Callable[[str], None] = print,
    progress: Callable[[int, int, dict], None] | None = None,
) -> dict:
    img_size = img_size or config.RECOGNIZER_IMG_SIZE
    min_images = min_images or config.MIN_IMAGES_PER_PERSON
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    classes, items, skipped = collect_classes(min_images)
    for name, n in skipped.items():
        log(f"Skipping {name}: only {n} images (need at least {min_images}).")
    if len(classes) < 2:
        raise NotEnoughData(
            "The recognizer needs at least 2 classes to learn from: enrol 2+ people "
            f"(each with {min_images}+ face crops in {config.KNOWN_DIR}), or 1 person plus "
            f"photos of other people in {config.OTHER_DIR}."
        )

    rng = random.Random(seed)
    train_paths, train_y, val_paths, val_y = [], [], [], []
    for ci, paths in enumerate(items):
        paths = list(paths)
        rng.shuffle(paths)
        n_val = max(1, int(round(len(paths) * val_split)))
        val_paths += paths[:n_val]
        val_y += [ci] * n_val
        train_paths += paths[n_val:]
        train_y += [ci] * (len(paths) - n_val)

    log(f"Loading {len(train_paths)} training and {len(val_paths)} validation face crops "
        f"for {len(classes)} classes: {', '.join(classes)}")
    train_imgs, val_imgs = _load(train_paths, img_size), _load(val_paths, img_size)
    if len(train_imgs) != len(train_paths) or len(val_imgs) != len(val_paths):
        raise NotEnoughData("Some face crops could not be read; remove broken image files and try again.")

    device = pick_device(device)
    model = FaceRecognitionCNN(len(classes))
    warm = warm_start and _warm_start(model, classes, log)
    model.to(device)
    log(f"CNN with {count_parameters(model):,} trainable weights on {device}.")

    bs = min(batch_size, len(train_imgs))
    train_loader = DataLoader(FaceCrops(train_imgs, train_y, train_transform(img_size)),
                              batch_size=bs, shuffle=True, drop_last=len(train_imgs) > bs)
    val_loader = DataLoader(FaceCrops(val_imgs, val_y, eval_transform(img_size)), batch_size=64)

    counts = np.bincount(train_y, minlength=len(classes)).astype(np.float32)
    class_weights = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    history: list[dict] = []
    best_state, best_acc, best_loss, best_epoch, waited = None, -1.0, float("inf"), 0, 0
    started = time.time()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        row = {"epoch": epoch, "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
               "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4), "lr": current_lr}
        history.append(row)
        if val_acc > best_acc + 1e-9 or (abs(val_acc - best_acc) <= 1e-9 and val_loss < best_loss):
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_acc, best_loss, best_epoch, waited = val_acc, val_loss, epoch, 0
            mark = " *"
        else:
            waited += 1
            mark = ""
        log(f"Epoch {epoch:3d}/{epochs}  train loss {train_loss:.3f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.3f} acc {val_acc:.3f}{mark}")
        if progress:
            progress(epoch, epochs, row)
        if waited >= patience:
            log(f"No improvement for {patience} epochs, stopping early.")
            break

    model.load_state_dict(best_state)
    model.eval()

    # Each person's "centroid" = the average embedding of their training photos.
    # A new face counts as that person only if its embedding is close enough to the centroid;
    # the threshold is learned from how close the (unseen) validation photos are.
    train_emb, _ = _embed_all(model, train_imgs, img_size, device)
    val_emb, val_probs = _embed_all(model, val_imgs, img_size, device)
    train_labels, truth = np.array(train_y), np.array(val_y)
    centroids = np.stack([train_emb[train_labels == c].mean(0) for c in range(len(classes))])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8
    val_sims = val_emb @ centroids.T
    preds = val_probs.argmax(1)
    people = [c for c, name in enumerate(classes) if name != config.OTHER_CLASS]
    genuine = [val_sims[i, t] for i, t in enumerate(truth) if t in people]
    impostor = [val_sims[i, c] for i, t in enumerate(truth) for c in people if c != t]
    sim_threshold = float(np.clip(np.percentile(genuine, 5) - 0.05, 0.5, 0.95)) if genuine else 0.8
    log(f"Validation similarity to own centroid: median {np.median(genuine):.3f}, lowest {min(genuine):.3f}; "
        f"to other people's centroids: highest {max(impostor):.3f}. Threshold set to {sim_threshold:.3f}.")
    # Auto-enrolment can split one person into two (e.g. a different day or lighting). Flag look-alikes.
    duplicates = [
        [classes[i], classes[j], round(float(centroids[i] @ centroids[j]), 3)]
        for i in people for j in people if i < j and float(centroids[i] @ centroids[j]) >= DUPLICATE_SIM
    ]
    for a, b, sim in duplicates:
        log(f"Warning: {a} and {b} look like the same person (similarity {sim:.2f}). If they are, merge them: "
            f"python manage_people.py merge {b} {a}")
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(truth, preds):
        confusion[t, p] += 1
    val_accuracy = float((preds == truth).mean())

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = config.RUNS_DIR / "face_recognizer" / stamp
    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "val_accuracy": round(val_accuracy, 4),
        "train_images": len(train_imgs),
        "val_images": len(val_imgs),
        "images_per_class": {c: len(p) for c, p in zip(classes, items)},
        "warm_start": bool(warm),
        "device": device,
        "seconds": round(time.time() - started, 1),
        "report_dir": str(report_dir),
        "confusion_matrix": confusion.tolist(),
        "possible_duplicates": duplicates,
    }
    save_checkpoint(config.FACE_RECOGNIZER_PATH, model, classes, img_size, torch.from_numpy(centroids),
                    sim_threshold, meta)
    summary = {"classes": classes, "sim_threshold": round(sim_threshold, 3), **meta}
    (config.FACE_RECOGNIZER_PATH.with_suffix(".json")).write_text(json.dumps(summary, indent=2))
    try:
        _save_reports(report_dir, history, classes, confusion)
    except Exception as exc:  # charts are nice to have, never a reason to fail training
        log(f"Could not draw training charts: {exc}")
    log(f"Saved {config.FACE_RECOGNIZER_PATH} (validation accuracy {val_accuracy:.1%}, "
        f"best epoch {best_epoch}, similarity threshold {sim_threshold:.2f}). Charts: {report_dir}")
    return summary
