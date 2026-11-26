"""
scripts/train_digit_classifier.py

Trains src/reading/digit_classifier.py's DigitCNN on labeling/labels.csv
(723 real frames from weighing_video.mp4, hand-labeled after
PaddleOCR/EasyOCR/Tesseract all misread this display's glyph style
regardless of preprocessing -- see this project's own conversation
history / commit context for the comparison that motivated training a
display-specific model instead of using general-purpose OCR).

Train/val split is by CONSECUTIVE BLOCK, not by individual frame:
these are every-10th-frame samples of one continuous recording, so
adjacent frames are highly correlated (often literally the same
reading held for dozens of frames). A random per-frame split would let
near-duplicates leak between train and val and overstate validation
accuracy.

Usage:
    python -m scripts.train_digit_classifier
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.reading.digit_classifier import (
    INPUT_HEIGHT,
    INPUT_WIDTH,
    MAX_CELLS,
    DigitCNN,
    LabelEncodingError,
    decode_prediction,
    encode_label,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = REPO_ROOT / "labeling" / "labels.csv"
RAW_DIR = REPO_ROOT / "display_region_raw"
MODEL_OUT_DIR = REPO_ROOT / "models" / "reading" / "digit_classifier"
MODEL_OUT_PATH = MODEL_OUT_DIR / "best.pt"

BLOCK_SIZE = 20  # consecutive labeled examples per split-unit, see module docstring
VAL_FRACTION = 0.15
RANDOM_SEED = 42
BATCH_SIZE = 32
EPOCHS = 60
LEARNING_RATE = 1e-3


def load_examples() -> list[tuple[str, str]]:
    """Returns [(frame_filename, label_string), ...] for every usable
    (non-skipped, non-empty) row, in the CSV's original frame order --
    order matters here, it's what block-splitting groups by."""
    examples = []
    with open(LABELS_PATH, newline="") as f:
        for row in csv.DictReader(f):
            if row["skipped"] == "True" or not row["label"]:
                continue
            examples.append((row["name"], row["label"]))
    return examples


def block_split(examples: list[tuple[str, str]]) -> tuple[list, list]:
    blocks = [examples[i : i + BLOCK_SIZE] for i in range(0, len(examples), BLOCK_SIZE)]
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(blocks)

    n_val_blocks = max(1, round(len(blocks) * VAL_FRACTION))
    val_blocks, train_blocks = blocks[:n_val_blocks], blocks[n_val_blocks:]

    train = [ex for block in train_blocks for ex in block]
    val = [ex for block in val_blocks for ex in block]
    return train, val


class DisplayDataset(Dataset):
    def __init__(self, examples: list[tuple[str, str]], augment: bool):
        self.examples = examples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        name, label = self.examples[idx]
        crop = cv2.imread(str(RAW_DIR / name))
        if crop is None:
            raise FileNotFoundError(f"missing frame: {name}")

        if self.augment:
            crop = _augment(crop)

        resized = cv2.resize(crop, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = torch.from_numpy(rgb.transpose(2, 0, 1))

        target = torch.tensor(encode_label(label), dtype=torch.long)
        return image, target, label


def _augment(crop: np.ndarray) -> np.ndarray:
    """Cheap, real-footage-motivated augmentation: this project's own
    testing found brightness/exposure variation and slight camera tilt
    are the dominant real-world variation for this display (not, say,
    color-cast changes) -- so augmentation targets those specifically
    rather than generic image-augmentation defaults."""
    out = crop.astype(np.float32)

    brightness = random.uniform(0.7, 1.3)
    out = np.clip(out * brightness, 0, 255)

    if random.random() < 0.5:
        contrast = random.uniform(0.8, 1.2)
        mean = out.mean()
        out = np.clip((out - mean) * contrast + mean, 0, 255)

    if random.random() < 0.3:
        k = random.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)

    out = out.astype(np.uint8)

    if random.random() < 0.5:
        h, w = out.shape[:2]
        angle = random.uniform(-3, 3)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        out = cv2.warpAffine(out, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)

    return out


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, float]:
    """Returns (avg_loss, per_cell_accuracy, exact_match_accuracy). The
    LATTER is the number that actually matters for production -- a
    reading is only useful if every cell is right, not "mostly right"."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_cells = 0
    correct_cells = 0
    total_examples = 0
    exact_matches = 0

    with torch.no_grad():
        for images, targets, _labels in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)  # (batch, max_cells, num_classes)

            loss = sum(criterion(logits[:, i, :], targets[:, i]) for i in range(MAX_CELLS))
            total_loss += loss.item() * images.size(0)

            predictions = logits.argmax(dim=-1)  # (batch, max_cells)
            correct_cells += (predictions == targets).sum().item()
            total_cells += targets.numel()

            exact_matches += (predictions == targets).all(dim=1).sum().item()
            total_examples += images.size(0)

    return total_loss / total_examples, correct_cells / total_cells, exact_matches / total_examples


def main() -> None:
    examples = load_examples()
    print(f"Loaded {len(examples)} usable labeled examples from {LABELS_PATH}")

    valid_examples = []
    for name, label in examples:
        try:
            encode_label(label)
            valid_examples.append((name, label))
        except LabelEncodingError as exc:
            print(f"  SKIPPING unencodable label: {name} -> {label!r} ({exc})")

    train_examples, val_examples = block_split(valid_examples)
    print(f"Train: {len(train_examples)} examples, Val: {len(val_examples)} examples")

    train_loader = DataLoader(DisplayDataset(train_examples, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(DisplayDataset(val_examples, augment=False), batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    model = DigitCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_val_exact = -1.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for images, targets, _labels in train_loader:
            images, targets = images.to(device), targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = sum(criterion(logits[:, i, :], targets[:, i]) for i in range(MAX_CELLS))
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_examples)
        val_loss, val_cell_acc, val_exact_acc = evaluate(model, val_loader, device)

        marker = ""
        if val_exact_acc > best_val_exact:
            best_val_exact = val_exact_acc
            torch.save({"model_state": model.state_dict(), "val_exact_acc": val_exact_acc}, MODEL_OUT_PATH)
            marker = "  (saved best)"

        print(
            f"epoch {epoch:3d}/{EPOCHS}  train_loss={train_loss:.3f}  "
            f"val_loss={val_loss:.3f}  val_cell_acc={val_cell_acc:.3f}  "
            f"val_exact_acc={val_exact_acc:.3f}{marker}"
        )

    print(f"\nBest val exact-match accuracy: {best_val_exact:.3f}")
    print(f"Best checkpoint saved to {MODEL_OUT_PATH}")

    # Qualitative spot-check: show a handful of val predictions next to
    # ground truth from the best checkpoint.
    checkpoint = torch.load(MODEL_OUT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print("\nSample val predictions (first 15):")
    with torch.no_grad():
        for i, (name, label) in enumerate(val_examples[:15]):
            crop = cv2.imread(str(RAW_DIR / name))
            resized = cv2.resize(crop, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            image = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
            logits = model(image)
            prediction = decode_prediction(logits.argmax(dim=-1)[0].tolist())
            match = "OK " if prediction == label else "ERR"
            print(f"  [{match}] {name}: truth={label!r}  predicted={prediction!r}")


if __name__ == "__main__":
    main()
