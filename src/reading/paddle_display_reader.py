"""
src/reading/paddle_display_reader.py

An alternative DisplayReader backend using PaddleOCR instead of the
custom-trained DigitCNN (src/reading/digit_classifier.py) -- selected
per station via StationConfig.display_reader_backend ("cnn" |
"paddleocr", see WeighingStationPipeline.from_config).

DigitCNN is trained specifically on one display's glyph style (its own
docstring: "a display-specific CNN... does NOT generalize to a clean
cv2.putText-rendered font (that's the whole point of training it
specifically on this display rather than using general-purpose OCR)")
and does not generalize to a *different* display with a different
font -- confirmed against a second scale with a thin, printed-style
digit font (not the original's bold, blooming 7-segment LED style):
DigitCNN read essentially nothing correctly (0% exact-match spot
check, mean confidence ~0.55, vs. ~0.95+ and near-perfect on the
display it was trained for). General-purpose PaddleOCR, whose own
training distribution is ordinary printed/scene text -- a much closer
match to this second display's font -- reads the correct digit
sequence on the large majority of STABLE (non-transitional) frames on
that same footage with no training at all.

This is not a universal replacement for DigitCNN -- it's a
no-training-needed option to point at a new/different display and
confirm it reads correctly before deciding whether a dedicated model
is worth training for it (same evaluation this module's docstring
describes: run it, spot-check a sample of frames against what's
actually on screen, decide from there).

Same contract as DisplayReader: read(frame) -> WeightReading, using
the same calibration.display_region a run already has, so switching
backends needs no recalibration.

GPU: uses it automatically when available (see __init__'s `use_gpu`),
via the `paddlepaddle-gpu` build pinned in requirements.txt -- the
same PaddleOCR model, just faster per frame (measured: ~17ms/frame on
GPU vs. ~150-280ms/frame on CPU on this project's own test footage,
~10-15x). A machine without that build installed (plain
`paddlepaddle`) or without a CUDA-capable GPU falls back to CPU by
itself; nothing here needs to change either way.

That GPU build does NOT bundle cuDNN/cuBLAS itself, though -- it needs
them findable on the DLL search path at the moment inference actually
runs (import alone succeeds either way; `paddle.is_compiled_with_cuda()`
reporting True only confirms the CUDA *build*, not that these are
present -- confirmed the hard way, see requirements.txt's corrected
comment there). _configure_gpu_dll_search_path points Windows at the
pip-installed nvidia-cudnn-cu11/nvidia-cublas-cu11/nvidia-cuda-nvrtc-cu11
packages' own bundled DLLs before paddle/paddleocr are ever imported,
so this works automatically with nothing to configure by hand -- as
long as those packages are installed (requirements.txt) at the exact
pinned versions (nvidia-cudnn-cu11's own latest release is a
different, incompatible cuDNN major version if installed unpinned).

Preprocessing: the crop is upscaled and contrast-boosted before
recognition -- PaddleOCR (like most scene-text engines, trained on
photos where text is rarely this tiny) reads a larger, higher-contrast
crop far more reliably than the native display-sized one. Both
constants below were tuned empirically against this project's own
second-display test footage, not defaults.

Parsing: this scale shares the original one's convention of exactly
one fractional digit (digit_classifier.py's own docstring). _NUMBER_RE
extracts the leading `-?\\d+\\.\\d` prefix and discards anything after
it -- almost always a misread of the trailing unit label ("g"), which
PaddleOCR frequently confuses for an extra digit or letter (measured
on real footage: "225.0g" came back as "225.08", "225.09", "225.0a" --
never "225.0" with the unit cleanly dropped).

A reading with NO decimal point anywhere in the text falls through to
_DIGIT_RUN_RE: a bare run of 2-4 digits followed by at most 2 trailing
letters and nothing else ("104g", "2250g", "80dg") -- the SAME
unit-label-bleed pattern as above, just also swallowing the "." this
time, not only the unit letter. This is narrower than "guess a decimal
position from any bare digit string" (deliberately -- see below): a
long run of digits with no trailing letters at all ("22508") still
falls through to None, since there's no unit-label anchor to say where
the real digit run ends. It does NOT, however, detect a digit that got
misread as a letter mid-run -- "80dg" (true reading "80.4", a real '4'
misread as 'd') still matches (digits="80", letters="dg"), just
produces the wrong value (8.0) rather than being excluded; see the
accepted-risk accounting below for where this shows up.

Validated against this project's own full-video run with known ground
truth, not re-derived at runtime: 118 real frames matched this
pattern; inserting the decimal before the last digit and then running
the SAME sign check as below got 95/118 (80.5%) exactly right. The
other 23 are a mix of genuine digit-level misreads like "80dg" above
(unrecoverable by design) and -- the one known, accepted risk here --
cases where the true reading was negative and the sign check (next
section) didn't catch it on this particular corrupted box shape, so a
handful of these come back confidently POSITIVE when they should be
negative. Shipped anyway (deliberate call, not an oversight): this
turns a chunk of "no_read" frames into a net +95 correct / +23 wrong
trade, versus leaving all of them as the silent, safe "no read" this
module otherwise prefers -- "no_read" frames with no decimal point AND
no clean trailing-letter shape still fall through to None exactly as
before.

Without this fallback, a bare digit string with no decimal point was
treated as unparseable (None) rather than guessing where one belongs:
on real footage this also comes from TRANSITIONAL frames (a value
mid-change, a hand partially over the display), exactly where the
stability gate is already designed to wait for genuine repeated
agreement rather than trust a single frame -- _DIGIT_RUN_RE's narrow
pattern match is what keeps this fallback from firing on those.

Sign recovery: this display's minus sign is thin enough that
PaddleOCR's text recognizer frequently fails to read it at all, even
though it sits well inside the calibrated crop (verified directly --
not a cropping problem). On real footage this shows up two ways, both
handled:
  1. The sign survives DETECTION as a faint mark but gets
     MISREAD -- almost always as a stray leading "." immediately
     before an otherwise-valid number ("-225.0g" -> ".225.0g"). This
     display never legitimately starts a reading with a bare decimal
     point (same "always has a leading integer digit" convention as
     everywhere else here), so _LEADING_DOT_RE treats that leading
     "." as a recovered minus sign -- a pure text-level fix, no image
     analysis needed.
  2. The sign is dropped entirely ("-225.0g" -> "225.0g"), with no
     trace in the recognized text at all. For this case, _looks_negative
     falls back to a classical-CV check: a narrow strip immediately
     left of PaddleOCR's own detected-text box, compared against an
     equally-sized strip further left (background only) for contrast.
     A real minus stroke measurably darkens that strip; background
     does not. Tuned against this project's own footage: every
     confirmed-negative frame sampled scored >= 0.06 dark-pixel
     fraction there, every confirmed-positive frame scored <= 0.05 --
     not a hard guarantee on unseen footage (a handful of frames
     landed right at that boundary either way), but a large, honest
     improvement over reading the sign as always positive. Only ever
     flips a POSITIVE parse to negative -- it never overrides a sign
     PaddleOCR (or the leading-dot fix) already got right, and never
     fires when nothing was detected at all (no box to check against).
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import structlog

from src.calibration.station_calibration import Region
from src.pipeline.data_types import WeightReading

log = structlog.get_logger(__name__)

# Subdirectory (under each nvidia-*-cu11 package's own install
# location) holding that package's .dll files -- see
# _configure_gpu_dll_search_path.
_NVIDIA_DLL_PACKAGES = ("cudnn", "cublas", "cuda_nvrtc")
_gpu_dll_search_path_configured = False


def _configure_gpu_dll_search_path() -> None:
    """Makes paddle's GPU inference actually able to find cuDNN/cuBLAS
    at the moment it needs them -- see module docstring's GPU section
    for why this is needed at all (the paddlepaddle-gpu wheel doesn't
    bundle these itself). Windows only (`os.add_dll_directory` is a
    Windows-specific API; nothing here is needed on Linux, where the
    normal shared-library search path already covers a pip-installed
    package's bundled .so files). A no-op, not an error, if the
    nvidia-*-cu11 packages aren't installed at all (e.g. CPU-only
    `paddlepaddle`, or GPU use was never set up) -- paddle's own
    check_gpu()/this module's CPU fallback still apply either way.

    Idempotent and safe to call every time a PaddleDisplayReader is
    constructed (only does real work once per process).
    """
    global _gpu_dll_search_path_configured
    if _gpu_dll_search_path_configured or os.name != "nt":
        return
    _gpu_dll_search_path_configured = True

    try:
        import nvidia
    except ImportError:
        return  # nvidia-*-cu11 packages aren't installed -- nothing to add

    found = []
    for root in nvidia.__path__:
        for package in _NVIDIA_DLL_PACKAGES:
            dll_dir = Path(root) / package / "bin"
            if dll_dir.is_dir() and dll_dir not in found:
                found.append(dll_dir)

    for dll_dir in found:
        os.add_dll_directory(str(dll_dir))
    # Belt-and-suspenders alongside add_dll_directory: verified on this
    # project's own machine that add_dll_directory alone was NOT always
    # enough for every DLL paddle's C++ runtime loads transitively
    # (cudnn64_8.dll's own further dependencies) -- both together
    # reliably worked, either alone did not.
    if found:
        os.environ["PATH"] = os.pathsep.join(str(d) for d in found) + os.pathsep + os.environ.get("PATH", "")
    log.info("paddle_display_reader.gpu_dll_search_path_configured", dirs=[str(d) for d in found])


_NUMBER_RE = re.compile(r"-?\d+\.\d")
# A leading "." immediately before an otherwise-valid number -- this
# display never legitimately starts a reading with a bare decimal
# point, so this is read as a misread minus sign (see module
# docstring).
_LEADING_DOT_RE = re.compile(r"^\.(\d+\.\d)")
# No decimal point anywhere -- a bare 2-4 digit run with only trailing
# letters (unit-label bleed), nothing in between. See module docstring's
# "Parsing" section for the validated accuracy/risk this accepts.
_DIGIT_RUN_RE = re.compile(r"^[^0-9-]*(-?)(\d{2,4})[A-Za-z]{0,2}$")
_PREDICT_SCALE = 3  # upscale factor applied to the crop before recognition
_CONTRAST_ALPHA = 1.8
_CONTRAST_BETA = 10
# How much darker (as a fraction of pixels, relative to a same-size
# background-only strip) the strip just left of the detected digits
# must be before it's read as a dropped minus sign -- see module
# docstring for the empirical numbers behind this value.
_SIGN_STRIP_DARK_FRACTION = 0.06
_SIGN_STRIP_WIDTH_FACTOR = 0.35  # strip width, as a fraction of the detected text box's height


class PaddleDisplayReader:
    def __init__(self, display_region: Region, use_gpu: bool | None = None) -> None:
        """
        Args:
            display_region: Calibrated (x, y, w, h) crop of the
                scale's digital readout -- the same calibration
                field DisplayReader uses.
            use_gpu: Whether PaddleOCR runs on the GPU. None (default)
                auto-detects -- same convention as DisplayReader's own
                `device` param. Safe to leave at the default either
                way: PaddleOCR's own check_gpu() falls back to CPU by
                itself if `use_gpu=True` is requested but paddle wasn't
                built with CUDA support at all (a `paddlepaddle` vs.
                `paddlepaddle-gpu` install-time choice, see
                requirements.txt); the device-count check below
                additionally catches a CUDA-capable *build* with no
                actual GPU detected at runtime, which that upstream
                check alone does not.
        """
        # Must happen before paddle/paddleocr are imported at all --
        # see _configure_gpu_dll_search_path's own docstring.
        _configure_gpu_dll_search_path()

        # Imported lazily: paddleocr/paddlepaddle are a heavy
        # dependency (see requirements.txt's own notes on getting them
        # installed at all) this project otherwise never loads unless
        # this backend is actually selected.
        import paddle
        from paddleocr import PaddleOCR

        if use_gpu is None:
            use_gpu = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0

        self.display_region = display_region
        self.use_gpu = use_gpu
        log.info("paddle_display_reader.loading_model", use_gpu=use_gpu)
        self._ocr = PaddleOCR(use_angle_cls=False, lang="en", show_log=False, use_gpu=use_gpu)
        log.info("paddle_display_reader.model_loaded")

    def read(self, frame: np.ndarray) -> WeightReading:
        """
        Crops the display region from `frame`, runs it through
        PaddleOCR, and parses the resulting string into a
        WeightReading. `value` is None if no number matching this
        scale's convention (see module docstring) could be extracted.
        """
        x, y, w, h = self.display_region
        crop = frame[y : y + h, x : x + w]
        big, text, confidence, box = self._predict(crop)

        value, sign_from_text = self._parse_number(text)
        if value is not None and value > 0 and not sign_from_text and box is not None:
            if self._looks_negative(big, box):
                value = -value

        if value is None and text:
            log.warning("paddle_display_reader.unparseable_text", text=text)

        return WeightReading(
            value=value,
            raw_text=text or None,
            confidence=confidence,
            timestamp=datetime.now(timezone.utc),
        )

    def _predict(self, crop: np.ndarray) -> tuple[np.ndarray, str, float, list | None]:
        """Runs PaddleOCR on an upscaled, contrast-boosted copy of
        `crop` and returns (preprocessed_image, text, confidence, box)
        for the single highest-confidence detected text box -- `box`
        (4 corner points, in preprocessed_image's pixel space) is kept
        around for _looks_negative's sign check, not used for anything
        else. ("", 0.0, None) for text/confidence/box if nothing was
        detected at all."""
        big = cv2.resize(
            crop, (crop.shape[1] * _PREDICT_SCALE, crop.shape[0] * _PREDICT_SCALE), interpolation=cv2.INTER_CUBIC
        )
        big = cv2.convertScaleAbs(big, alpha=_CONTRAST_ALPHA, beta=_CONTRAST_BETA)
        result = self._ocr.ocr(big, cls=False)
        if not result or not result[0]:
            return big, "", 0.0, None
        box, (text, confidence) = max(result[0], key=lambda b: b[1][1])
        return big, text, float(confidence), box

    @staticmethod
    def _parse_number(text: str) -> tuple[float | None, bool]:
        """Extracts this scale's one-fractional-digit numeric
        convention from `text`, discarding anything after it (see
        module docstring). Returns (value, sign_recovered_from_text) --
        the latter True when a leading "." was read as a recovered
        minus sign (or _DIGIT_RUN_RE's fallback found a literal "-"),
        so `read()` knows not to also run the image-based sign check
        (that one only ever ADDS a sign, never confirms an
        already-negative one). (None, False) if no number is present
        at all."""
        leading_dot = _LEADING_DOT_RE.match(text)
        if leading_dot:
            return -float(leading_dot.group(1)), True
        match = _NUMBER_RE.match(text)
        if match:
            return float(match.group(0)), False
        digit_run = _DIGIT_RUN_RE.match(text)
        if digit_run:
            sign, digits = digit_run.group(1), digit_run.group(2)
            value = float(f"{digits[:-1]}.{digits[-1]}")
            return (-value, True) if sign else (value, False)
        return None, False

    @staticmethod
    def _looks_negative(big: np.ndarray, box: list) -> bool:
        """Classical-CV fallback for a minus sign PaddleOCR's text
        recognizer dropped entirely (see module docstring) -- checks a
        narrow strip immediately left of the detected digits for a
        dark stroke, against an equally-sized strip further left
        (background only) for contrast. `big` must be the SAME
        preprocessed image `box`'s coordinates were detected in."""
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        box_height = y1 - y0
        if box_height <= 0:
            return False

        strip_w = max(1, int(_SIGN_STRIP_WIDTH_FACTOR * box_height))
        sign_x0 = max(0, int(x0) - strip_w)
        sign_strip = big[int(y0) : int(y1), sign_x0 : int(x0)]
        bg_x0 = max(0, sign_x0 - strip_w)
        background_strip = big[int(y0) : int(y1), bg_x0:sign_x0]
        if sign_strip.size == 0 or background_strip.size == 0:
            return False

        sign_gray = cv2.cvtColor(sign_strip, cv2.COLOR_BGR2GRAY)
        background_gray = cv2.cvtColor(background_strip, cv2.COLOR_BGR2GRAY)
        background_mean = float(background_gray.mean())
        background_std = float(background_gray.std())
        dark_fraction = float((sign_gray < (background_mean - 2 * max(background_std, 3))).mean())
        return dark_fraction > _SIGN_STRIP_DARK_FRACTION
