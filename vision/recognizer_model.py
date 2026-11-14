"""The face-recognition CNN, written layer by layer, and its image transforms.

    Input: one face crop, 3 x 112 x 112 (RGB)

    ConvBlock   3 -> 32 channels    112 -> 56 pixels
    ConvBlock  32 -> 64              56 -> 28
    ConvBlock  64 -> 128             28 -> 14   (+ dropout)
    ConvBlock 128 -> 256             14 -> 7    (+ dropout)
    Global average pooling           256 x 7 x 7 -> 256
    Dropout + Linear + BatchNorm     256 -> 128  = the "face embedding"
    Cosine classifier                128 -> one score per person

Each ConvBlock is Conv3x3 -> BatchNorm -> ReLU -> Conv3x3 -> BatchNorm -> ReLU -> MaxPool2x2.
About 1.2 million weights, all learned from your own photos (random start, no pre-training).
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms import v2

CHECKPOINT_FORMAT = "face-recognizer/1"
EMBEDDING_DIM = 128
MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        ]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CosineClassifier(nn.Module):
    """score = scale * cosine(face embedding, person's class vector).

    While training, a margin is subtracted from the correct person's cosine
    (the "CosFace" idea). That pushes each person's photos tightly around
    their own class vector, so a stranger's face ends up far from all of them
    and can be reported as "Unknown".
    """

    def __init__(self, dim: int, num_classes: int, scale: float = 16.0, margin: float = 0.2):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def cosine(self, emb: torch.Tensor) -> torch.Tensor:
        return emb @ F.normalize(self.weight, dim=1).t()

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cos = self.cosine(emb)
        if labels is not None and self.margin > 0:
            cos = cos - self.margin * F.one_hot(labels, cos.size(1)).to(cos.dtype)
        return self.scale * cos


class FaceRecognitionCNN(nn.Module):
    def __init__(self, num_classes: int, embedding_dim: int = EMBEDDING_DIM,
                 scale: float = 16.0, margin: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128, dropout=0.1),
            ConvBlock(128, 256, dropout=0.1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.classifier = CosineClassifier(embedding_dim, num_classes, scale, margin)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """128 numbers that describe a face, scaled to length 1."""
        return F.normalize(self.embedding(self.pool(self.features(x))), dim=1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None):
        emb = self.embed(x)
        return self.classifier(emb, labels), emb


@torch.no_grad()
def score_batch(model: FaceRecognitionCNN, batch: torch.Tensor):
    """Embeddings, cosines and probabilities, averaged with the mirror image of each face."""
    emb = model.embed(batch) + model.embed(torch.flip(batch, dims=[3]))
    emb = F.normalize(emb, dim=1)
    cos = model.classifier.cosine(emb)
    probs = torch.softmax(model.classifier.scale * cos, dim=1)
    return emb, cos, probs


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- transforms
def train_transform(size: int):
    """Random changes so the CNN learns your face, not one exact photo."""
    return v2.Compose([
        v2.ToImage(),
        v2.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.3, 0.05)], p=0.8),
        v2.RandomRotation(12),
        v2.RandomGrayscale(p=0.1),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
        v2.RandomErasing(p=0.2, scale=(0.02, 0.12)),
    ])


def eval_transform(size: int):
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((size, size), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


# ---------------------------------------------------------------- checkpoints
def save_payload(path: Path, payload: dict) -> None:
    """Write atomically so a crash mid-save never leaves a broken model file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_checkpoint(path: Path, model: FaceRecognitionCNN, classes: list[str], img_size: int,
                    centroids: torch.Tensor, sim_threshold: float, meta: dict) -> None:
    """centroids: one average (unit-length) embedding per class, from the training photos."""
    save_payload(path, {
        "format": CHECKPOINT_FORMAT,
        "classes": list(classes),
        "img_size": int(img_size),
        "embedding_dim": int(model.classifier.weight.shape[1]),
        "scale": float(model.classifier.scale),
        "margin": float(model.classifier.margin),
        "centroids": centroids.detach().cpu().float(),
        "sim_threshold": float(sim_threshold),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta,
    })


def load_checkpoint(path: Path) -> dict:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a face-recognizer checkpoint")
    return ckpt


def build_model(ckpt: dict) -> FaceRecognitionCNN:
    model = FaceRecognitionCNN(len(ckpt["classes"]), ckpt["embedding_dim"], ckpt["scale"], ckpt["margin"])
    model.load_state_dict(ckpt["state_dict"])
    return model
