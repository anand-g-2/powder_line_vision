"""
src/reading/display_reader.py

Reads the scale's display value via a small CNN trained specifically on
this display's real footage (src/reading/digit_classifier.py), applied
to the calibrated display region only.

Replaces an earlier PaddleOCR-based implementation. PaddleOCR, EasyOCR,
and Tesseract were all tested against this project's own hand-labeled
ground truth (labeling/labels.csv, 723 real frames from
weighing_video.mp4) -- with and without several image-preprocessing
strategies (grayscale+upscale, green-channel isolation, gamma
correction, top-hat filtering, HSV desaturation-hole masking). Every
combination topped out around 50% exact-match accuracy on this
display's footage: none of these engines were trained on this
display's bold, blooming glyph style, and no amount of preprocessing
reliably compensated for that mismatch.

The custom CNN (src/reading/digit_classifier.py), trained on the same
693 hand-labeled real frames, reaches 92% exact-match accuracy (98%
per-character) on held-out validation -- see
scripts/train_digit_classifier.py for the training pipeline. It reads
the whole calibrated crop directly with one classification head per
physical display cell, so it never needs to segment individual
characters -- the exact step that fails under blooming (there's often
no clean boundary to segment).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import structlog
import torch

from src.calibration.station_calibration import Region
from src.pipeline.data_types import WeightReading
from src.reading.digit_classifier import DigitCNN, decode_prediction, preprocess_crop

log = structlog.get_logger(__name__)

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent / "models" / "reading" / "digit_classifier" / "best.pt"
)


class DisplayReader:
    def __init__(
        self,
        display_region: Region,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        device: str | None = None,
    ) -> None:
        """
        Args:
            display_region: Calibrated (x, y, w, h) crop of the scale's
                digital readout.
            model_path: Path to a checkpoint saved by
                scripts/train_digit_classifier.py (a dict with a
                "model_state" key). Defaults to this repo's own
                trained checkpoint.
            device: "cuda" or "cpu". Defaults to cuda if available --
                inference is cheap enough that this rarely matters, but
                training-adjacent code (tests) can force "cpu" for
                determinism/no-GPU-required.
        """
        self.display_region = display_region
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        log.info("display_reader.loading_model", model_path=str(model_path), device=str(self.device))
        self._model = DigitCNN().to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        self._model.load_state_dict(checkpoint["model_state"])
        self._model.eval()
        log.info("display_reader.model_loaded")

    def read(self, frame) -> WeightReading:
        """
        Crops the display region from `frame`, runs it through the
        trained CNN, and parses the resulting string into a
        WeightReading. `value` is None if the predicted text isn't a
        valid number (e.g. a status string like "UndFLo", or a
        low-confidence garbled prediction).
        """
        x, y, w, h = self.display_region
        crop = frame[y : y + h, x : x + w]
        text, confidence = self._predict(crop)

        value = self._parse_number(text)
        if value is None and text:
            log.warning("display_reader.unparseable_text", text=text)

        return WeightReading(
            value=value,
            raw_text=text or None,
            confidence=confidence,
            timestamp=datetime.now(timezone.utc),
        )

    def _predict(self, crop) -> tuple[str, float]:
        """Runs the model on one crop, returning (decoded_text,
        confidence). Confidence is the mean of each cell's own
        max-softmax-probability -- how much the model believes its own
        per-cell predictions, averaged across all MAX_CELLS heads (not
        just the non-blank ones), so a prediction that's confidently
        blank everywhere except one uncertain digit still shows reduced
        overall confidence."""
        processed = preprocess_crop(crop)
        with torch.no_grad():
            image = torch.from_numpy(processed).unsqueeze(0).to(self.device)
            logits = self._model(image)
            probs = torch.softmax(logits, dim=-1)
            max_probs, predicted_indices = probs.max(dim=-1)
            confidence = max_probs.mean().item()
            text = decode_prediction(predicted_indices[0].tolist())
        return text, confidence

    def _parse_number(self, text: str) -> float | None:
        """The model's alphabet only ever produces a clean numeric
        string (matching exactly what it was trained on) or a known
        status string like "UndFLo" -- no OCR-style noise ("kg",
        stray punctuation) to strip out, so a plain float() parse
        (falling back to None) is sufficient; no regex/decimal-recovery
        heuristics needed here anymore."""
        try:
            return float(text)
        except ValueError:
            return None
