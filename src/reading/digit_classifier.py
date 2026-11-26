"""
src/reading/digit_classifier.py

A small CNN trained specifically on this scale's display, as an
alternative to general-purpose OCR (PaddleOCR/EasyOCR/Tesseract) --
all three were tested against real footage this project collected and
all three misread this display's bold, blooming glyph style as
look-alike letters even when the underlying image was genuinely clean
(see labeling/ and scripts/train_digit_classifier.py's docstring for
the comparison that motivated this).

Modeling choice: NOT a segmentation-then-recognize pipeline (that's
exactly what fails under blooming -- there's often no clean boundary to
segment). Instead: a single CNN over the WHOLE calibrated display crop,
with one classification head per physical character cell. The camera
and display are rigidly mounted to each other (design proposal's own
premise), so cell positions are geometrically fixed in the crop -- the
network can learn to read each cell directly from image features,
without ever needing to find character boundaries itself.

Alphabet and cell count were derived directly from this project's own
hand-labeled ground truth (labeling/labels.csv, 723 real frames from
weighing_video.mp4), not guessed in advance:
  - Every numeric reading observed was 1-3 integer digits, optionally
    negative, with at most one fractional digit (matches the scale's
    documented "always exactly one decimal digit" behavior, plus a few
    genuine negative transients).
  - The one non-numeric status string observed was "UndFLo" (6 chars).
  - A handful of labels are a single bare digit -- the operator's hand
    occluding all but the last digit -- which the 6-cell/right-justify
    encoding below already covers as a 5-blank + 1-digit case.
Both the numeric worst case ("-XXX.X") and "UndFLo" are exactly 6
characters, which is where MAX_CELLS comes from. If a future display
value needs a 7th cell or a new letter, this alphabet/MAX_CELLS pair is
the only place that needs to grow.
"""
from __future__ import annotations

import re

import cv2
import numpy as np
import torch
import torch.nn as nn

# Index 0 is reserved for "this cell is blank" -- a real, learnable
# class (most numeric readings don't fill all 6 cells), not a padding
# hack to be masked out of the loss.
BLANK = "<blank>"
ALPHABET = [BLANK, "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "-", "U", "n", "d", "F", "L", "o"]
CHAR_TO_INDEX = {ch: i for i, ch in enumerate(ALPHABET)}
INDEX_TO_CHAR = {i: ch for i, ch in enumerate(ALPHABET)}
NUM_CLASSES = len(ALPHABET)
MAX_CELLS = 6

_NUMERIC_LABEL = re.compile(r"^-?\d{1,3}(\.\d)?$")
_STATUS_LABELS = {"UndFLo"}

# Fixed input size the CNN always sees, chosen to match the real
# calibrated crop's ~2.77:1 aspect ratio (91x252 native, see
# display_region_raw/) without being tied to any one calibration's
# exact pixel dimensions -- every crop gets resized to this regardless
# of source resolution.
INPUT_HEIGHT = 96
INPUT_WIDTH = 256


class LabelEncodingError(ValueError):
    """A label string doesn't match any known display format (numeric,
    within MAX_CELLS digits, or a known status string). Raised instead
    of silently guessing, since a bad encoding would corrupt training
    -- surfaced so a caller can look at the label by hand."""


def encode_label(label: str) -> list[int]:
    """Maps a ground-truth string to MAX_CELLS class indices.

    Numeric labels are right-justified (blank-padded on the LEFT) --
    matching how this scale's real display renders a short number like
    "9.5" using only its rightmost physical cells, per direct
    inspection of the labeled frames. "UndFLo" fills all 6 cells left
    to right with no padding, since it's exactly MAX_CELLS long."""
    if label in _STATUS_LABELS:
        return [CHAR_TO_INDEX[ch] for ch in label]

    if _NUMERIC_LABEL.match(label):
        if len(label) > MAX_CELLS:
            raise LabelEncodingError(f"numeric label {label!r} is longer than MAX_CELLS={MAX_CELLS}")
        padding = [CHAR_TO_INDEX[BLANK]] * (MAX_CELLS - len(label))
        return padding + [CHAR_TO_INDEX[ch] for ch in label]

    raise LabelEncodingError(f"label {label!r} doesn't match any known display format")


def decode_prediction(indices: list[int]) -> str:
    """Inverse of encode_label: strips blanks and joins the rest. Works
    uniformly for both numeric (blanks were left-padding) and status
    (no blanks present) cases without needing to know which kind it is
    ahead of time."""
    return "".join(INDEX_TO_CHAR[i] for i in indices if i != CHAR_TO_INDEX[BLANK])


def preprocess_crop(bgr_crop: np.ndarray) -> np.ndarray:
    """Resizes a raw BGR display-region crop to the fixed input size
    and normalizes to [0, 1] float32, RGB channel order. Shared between
    training and inference so the model always sees the same transform
    it was trained on."""
    resized = cv2.resize(bgr_crop, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)  # HWC -> CHW


class DigitCNN(nn.Module):
    """Small conv backbone + one linear head per character cell. Not a
    sequence model (no RNN/CTC) -- cell positions are fixed by the
    physical display, so a plain per-position classifier is both
    simpler and a better match to the hardware than a variable-length
    sequence decoder would be."""

    def __init__(self, num_classes: int = NUM_CLASSES, max_cells: int = MAX_CELLS):
        super().__init__()
        self.max_cells = max_cells

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 96x256 -> 48x128
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> 24x64
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> 12x32
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 8)),  # fixed-size feature map regardless of minor input variation
        )
        feature_dim = 128 * 4 * 8

        self.shared_fc = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.heads = nn.ModuleList([nn.Linear(256, num_classes) for _ in range(max_cells)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape (batch, max_cells, num_classes)."""
        features = self.backbone(x)
        features = features.flatten(1)
        shared = self.shared_fc(features)
        per_cell_logits = [head(shared) for head in self.heads]
        return torch.stack(per_cell_logits, dim=1)
