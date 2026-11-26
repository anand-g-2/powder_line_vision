# powder_line_vision

> **Deploying on the Raspberry Pi** (boot-time service, operator workflow,
> troubleshooting): see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Authentication (local dashboard)

For complete setup, architecture, API details, developer guidance, manual test
steps, and troubleshooting, see [the authentication guide](docs/AUTHENTICATION.md).

The browser dashboard, APIs, live streams, and calibration previews now require
login. Every active user can use all existing station features; administrators
also manage accounts. Authentication is separate from the vision pipelines and
the analytics database.

### First-time setup

Use the project's Conda environment. The environment created for this checkout
is `.conda/`:

```bash
conda activate "$PWD/.conda"
python -m webapp.auth_cli create-admin admin
```

The command privately prompts for a password and confirmation. Passwords must
have 12–1024 characters. Usernames are case-insensitive and have 3–64 letters,
numbers, dots, underscores, or hyphens. The first-admin command only works before
any account exists; subsequent accounts are created through **User accounts**.

### Start the application

From the activated Conda environment, generate a machine credential in the
environment, then start the webapp using its existing entry point:

```bash
export POWDER_AUTH_STATION_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m webapp.app
```

Open **http://localhost:5000**, then sign in. Stations started from the dashboard
inherit the credential automatically. Manually started station processes using
`--webapp-url` must receive the **same** `POWDER_AUTH_STATION_TOKEN`. The credential
is sent in an HTTP header, never a URL or command-line argument. Without a valid
credential, ingestion and automatic handoff requests are rejected. Generating a
new credential is fine when restarting the webapp and its station processes
together; any separately running publishers need that new value too.

### Accounts and sessions

- Admins can create user/admin accounts, disable or re-enable accounts, and reset
  passwords from **User accounts** in the dashboard header.
- Logins last **12 hours**, including across browser restarts, or until **Sign
  out**. They are not extended by activity.
- Disabling an account or resetting its password revokes all of its logins.
  Active camera streams recheck access while delivering frames.
- Signing out or session expiry does not stop a running station or its handoff.
- Passwords use salted scrypt hashes; opaque login tokens are stored as hashes.
  Browser actions require a session-specific CSRF token, and failed logins are
  temporarily rate-limited.
- Accounts and sessions live in `webapp/auth.db`, a gitignored, per-install file
  separate from `webapp/analytics.db`. Keep this database private and preserve it
  across application restarts. `POWDER_AUTH_DB` can select a different database
  path whose parent directory already exists.
- The local HTTP setup uses an HttpOnly, SameSite=Strict cookie. If an installation
  uses HTTPS, set `POWDER_AUTH_COOKIE_SECURE=1` before starting the webapp.

If the administrator forgets their password, run locally:

```bash
python -m webapp.auth_cli reset-password admin
```

This privately prompts for a replacement password and revokes existing logins.
There is no public registration or email-recovery dependency.

### Authentication checks

```bash
python -m pytest tests/unit/test_auth_store.py tests/unit/test_auth_cli.py \
  tests/unit/test_auth_routes.py tests/unit/test_auth_roundtrip.py \
  tests/unit/test_station_auth_transport.py -q
node --test tests/unit/test_auth_browser.cjs
```

The real HTTP round-trip test uses temporary databases and a mocked station
launcher; it does not open cameras or load vision models. The original station
runner suite includes a test requiring a `.venv` specifically, which does not
apply to this Conda checkout. The existing interpreter-selection code is unchanged.

---

Implements `powder-line-vision-design-proposal.md`'s two vision stations:
**Station 1** (§04, Weighing Verification) confirms the correct powder weight
was dispensed by watching a scale's digital display; **Station 2** (§05, Pour
Sequence Verification) confirms plates are poured in the correct colour order
by watching for the plate colour AND a genuine pour event at the machine's
inlet. §1-8 below cover Station 1; §9-13 cover Station 2.

## Station 1 (Weighing Verification)

Implements §04 of `powder-line-vision-design-proposal.md`: confirms the correct
powder weight was dispensed by watching a scale's digital display.

**Flow:** a calibrated *display region* is cropped every frame and read via a
custom-trained CNN (see §3); a stability gate requires several consecutive
matching reads before trusting a value. Segmentation (plate present vs. removed)
is a separate, faster signal: a run of consecutive reads that are either the
display's `UndFLo` status text OR a real number below `removal_weight_threshold`
confirms the plate has been removed — `UndFLo` isn't reliably shown on every
swap, so a low numeric reading counts on its own, not just as a fallback. There's
no colored-plate detection and no image-diff presence gate — this line has plain
steel trays, and plate swaps happen too fast for a frame-count-debounced gate to
reliably segment, so segmentation is driven entirely by the display's own reading.
Each stable numeric reading within a target's wider *weighing band* is checked
against that target's tighter PASS tolerance — recipe targets each have their own
tolerance band and required count (e.g. two readings near 10.0, two near 69.0, in
any order); a match logs a `PASS` immediately, a plate removed without ever
matching logs a `FAIL`, and the `PASS` that fills every target's count is
flagged `batch_complete` — the "N readings in sequence" success signal. Every
`PASS` saves the full frame to disk as audit evidence.

The same pipeline runs against either a live camera (production) or a recorded
video file (testing/development) — only the frame source differs.

---

## 1. Project setup

Everything below assumes you're inside `powder_line_vision/`, and uses an isolated
virtual environment — don't install these into your system/global Python.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt -r requirements-dev.txt
```

**About the PaddleOCR pin:** `requirements.txt` pins `paddleocr==2.7.3` and
`paddlepaddle==2.6.2` deliberately — newer `paddleocr` (2.9+) pulls in a
`stringzilla` dependency that fails to compile on some MSVC toolchains. This
combination was verified end-to-end (live OCR read of a synthetic display crop).
`display_reader.py` is written against 2.7.3's `.ocr()` API specifically, not the
newer `.predict()` API — don't upgrade paddleocr without re-checking that.

Verify the install:

```bash
python -m pytest tests/unit
```

This should pass without a camera, video file, or network access — PaddleOCR
itself is mocked in the unit tests.

---

## 2. Repository layout

```
config/
  station1_config.yaml       # every decision/control parameter, with a comment for each
src/
  config.py                  # StationConfig: loads + validates the YAML above
  calibration/
    station_calibration.py   # StationCalibration: weighing_region + display_region, JSON load/save
    calibrate_station.py     # interactive calibration tool (image / camera / video)
  presence/
    region_change_gate.py    # RegionChangeGate: fixed-reference frame-diff gate (not used by Station 1's
                              # pipeline -- plate swaps are too fast for it; kept for Station 2/future reuse)
  reading/
    display_reader.py        # DisplayReader: PaddleOCR over the display region
    stability_gate.py        # StabilityGate: K consecutive matching reads required
  pipeline/
    data_types.py            # WeightReading, WeighingEvent, Decision
    weighing_station.py      # WeighingStationPipeline: orchestrates the full flow
    frame_sources.py         # iter_camera_frames() / iter_video_frames() / probe_video_fps()
    run_weighing_station.py  # CLI: drives the pipeline off --camera or --video
  utils/
    snapshot.py               # FrameSnapshotWriter: saves the frame on PASS
    annotator.py               # FrameAnnotator: draws regions/state/decision overlay on a frame
    annotated_output.py        # AnnotatedOutputSink: sends annotated frames to a video file and/or a live window
tests/
  unit/          # fast, mocked (PaddleOCR, cv2.selectROI, etc.)
  integration/   # real components — frame differencing, real PaddleOCR
```

---

## 3. Configuration

Every decision/control parameter — what counts as a pass, how sensitive the
presence gate is, how many stable reads are required, where snapshots go — lives
in **`config/station1_config.yaml`**, one file, each parameter with a comment
explaining what it does and why it's set the way it is. This is what an
operator/technician tunes; nothing about station behavior needs a code change.

Open that file to see the full list. Summary:

| Parameter | Meaning |
|---|---|
| `targets` | List of `{value, count}` — each target weight and how many readings within `tolerance` of it are required to complete a batch, e.g. two readings near `10.0` and two near `69.0`, in any order. No two targets may be within `2 * weighing_band_tolerance` of each other (ambiguous match) — the config fails to load if they are. |
| `tolerance` | Allowed deviation from a target's `value` that counts as a PASS. The SAME tolerance applies to every target. |
| `weighing_band_tolerance` | Wider allowed deviation from a target's `value` that counts as "this plate is plausibly being weighed toward it" at all (must be greater than `tolerance`) — gates whether a FAIL-on-removal is logged against that target. |
| `required_matches` / `window_size` | How many of the last `window_size` OCR reads must agree (within `tolerance`) before a reading is trusted — frames, not seconds. |
| `removal_weight_threshold` | Below this absolute weight, the scale is considered empty. A plate is confirmed removed once `removal_frames_required` consecutive reads are either this low or the display's "UndFLo" status text — either counts, since a fast swap doesn't always show "UndFLo". Must stay below every target's weighing band — the config fails to load otherwise. |
| `removal_frames_required` | How many consecutive removal-signal reads (either kind above) confirm the plate is gone — also what turns an unresolved episode into a FAIL. |
| `display_reader_backend` | Which OCR engine reads the display: `cnn` (default) — a model trained specifically on one display's glyph style, most accurate but needs retraining per display — or `paddleocr` — general-purpose text recognition, no training needed, but verify it actually reads *your* display correctly first (see `src/reading/paddle_display_reader.py`). |
| `snapshot_dir` | Where PASS snapshots are saved (blank disables saving). |
| `snapshot_prefix` | Filename prefix for saved snapshots. |
| `event_log_backend` | Which structured event log to write PASS **and** FAIL decisions to: `none` (default), `mongo`, or `sql`. A single switch — exactly one backend is active. |
| `mongo_uri` / `mongo_database` / `mongo_collection` | MongoDB connection settings, used when `event_log_backend: mongo`. |
| `sql_uri` / `sql_table` | SQLAlchemy connection URI (any engine) and table name, used when `event_log_backend: sql`. |

`run_weighing_station.py` loads this file by default. `tolerance`,
`required_matches`, `window_size`, `removal_frames_required`, and
`snapshot_dir` can still be overridden for a single run without editing the
file, via a matching `--flag` (§5); `targets` is config-only.

### Audit trail: snapshots and the structured event log

Two independent, optional audit mechanisms — either, both, or neither can be
configured, and configuring one has no effect on the other:

- **Snapshots** (`snapshot_dir`) — the full camera frame is saved to disk as a
  JPEG, but only on a **PASS**. Photographic evidence.
- **Structured event log** (`event_log_backend: mongo` or `sql`) — **every**
  PASS and FAIL is written as a document/row, with the same facts the live
  annotated overlay shows: detected weight, its OCR confidence, the matched
  (or nearest, for a FAIL) target weight and tolerance used, the decision,
  `batch_complete`, and the timestamp. Structured/queryable evidence,
  independent of whether snapshots are also enabled.

While a plate sits on the scale out of tolerance, nothing is logged yet — the
operator may still be adjusting/pouring. A **PASS** is logged the instant a
stable reading lands within tolerance of a target. A **FAIL** is logged only
once the plate is confirmed removed (the display goes non-numeric/near-zero)
without ever having landed in tolerance — so the audit trail reflects one
outcome per plate placement, not every in-progress adjustment along the way.

`event_log_backend` picks exactly one destination — `none` (default), `mongo`,
or `sql` — it is a single switch, not independent toggles: leaving stale
`mongo_uri`/`sql_uri` values in the config has no effect unless
`event_log_backend` selects them. The SQL backend goes through SQLAlchemy, so
`sql_uri` is a normal SQLAlchemy connection URL and works with whatever SQL
server is actually available (Postgres, MySQL, SQL Server, or a local SQLite
file for a no-server setup) — install the matching driver package for
anything other than SQLite, which needs none. The event table is created
automatically if it doesn't already exist.

A write failure (e.g. the database is unreachable) is logged as a warning and
never raises — an audit-log outage must not be able to disrupt the actual
weighing decision, which is the safety-critical path.

### Episode segmentation is OCR-driven, not image-diff

There is no presence gate watching for pixel changes in a weighing region —
plate swaps on this line happen fast enough (the tray is lifted off in 1-2
frames) that a frame-count-debounced image-diff gate can't reliably segment
them. Instead, a dedicated, faster removal check (separate from the
`StabilityGate` window used for trusting a numeric reading) confirms a plate
has been removed once `removal_frames_required` consecutive reads are either
the display's `UndFLo` status text OR a real number below
`removal_weight_threshold` — driven by the scale's own load cell via its
display, not by camera frame timing.

One episode is one plate's placement-to-removal lifecycle. Once a weighing
**PASSes**, further stable readings on the same plate are ignored — there's
nothing left to decide while it just sits there. A **FAIL** does **not**
resolve the episode: an operator may still be adjusting the powder, and a
later corrected reading should still be caught, right up until the plate is
confirmed removed (at which point the FAIL is logged using the last reading
seen). Everything resets once the plate is confirmed removed, ready for the
next placement.

---

## 4. Calibration

Calibration is a **one-time step per camera install**: you interactively mark two
rectangles on a reference frame, and they're saved to a JSON file the pipeline
loads on every run. This is separate from `station1_config.yaml` — calibration is
*where the camera sees things*, the config file is *how the station decides*.

- **Weighing region** — the area of frame where a plate lands on the scale. Not
  used to decide when to read the display (see §3's OCR-driven segmentation) —
  only drawn as the overlay box in `--annotated-output`/`--show` (§6), so it's
  still worth marking accurately for a readable review video.
- **Display region** — a tight crop around just the scale's digital readout.
  Cropped and handed to OCR every frame.

### Calibrating from a still image

This is the recommended way to calibrate: grab one clean reference photo of the
station (plate off the scale, display visible) and use it directly — no camera
or video file needed at calibration time.

```bash
python -m src.calibration.calibrate_station --image station_reference.jpg --out calibration.json
```

Two windows open in sequence:

1. **"Select WEIGHING region"** — drag a rectangle over the area of the scale
   platform where a plate is placed. Press **Enter** (or Space) to confirm, or
   **Esc** to cancel (gives a zero-sized region — re-run if this happens).
2. **"Select DISPLAY region"** — drag a rectangle tightly around the scale's
   digital readout. Tighter is better: less background for OCR to wade through.

The result is written to `calibration.json`:

```json
{
  "weighing_region": [120, 300, 200, 180],
  "display_region": [420, 90, 140, 50]
}
```

### Other calibration sources

The same tool also accepts a live camera or a specific frame from a video, in
case a still image isn't available:

```bash
# From a live camera (grabs one frame, then runs the same two-region flow)
python -m src.calibration.calibrate_station --camera 0 --out calibration.json

# From a specific frame of a recorded video
python -m src.calibration.calibrate_station --video sample.mp4 --frame-index 0 --out calibration.json
```

`--camera`, `--image`, and `--video` are mutually exclusive — pick one per run.

---

## 5. Running the station

`run_weighing_station.py` loads a saved calibration (§4) and the central config
(§3), then drives the pipeline off either a recorded video (testing) or a live
camera (production) — same pipeline code either way; only the frame source
changes.

### Testing against a recorded video

This is the workflow for development and repeatable testing: calibrate once from
a still image (§4), then replay footage against that calibration as many times as
needed — a video always produces the same result on every run, unlike a live feed.

```bash
python -m src.pipeline.run_weighing_station \
    --video station_footage.mp4 \
    --calibration calibration.json
```

`targets`, `tolerance`, and every other decision parameter come from
`config/station1_config.yaml` unless overridden — nothing else is required on the
command line. The video is read start to finish; every `PASS`/`FAIL` event is
logged to stdout as it's produced (structured, via `structlog`) — real output
from a test run:

```
2026-08-19 08:28:51 [info     ] weighing_station.event  decision=PASS reason=None snapshot_path=snapshots\weighing_pass_20260819_025851_702713.jpg target=25.0 tolerance=0.5 value=25.0
```

The stability gate is driven by frame **count/order**, not elapsed time —
replaying the same video file always produces the same frame sequence, so a run
is fully deterministic regardless of playback speed. (Frame timestamps are still
computed as `frame_index / fps`, not container metadata, since some
codecs/containers report that unreliably — but nothing in the decision pipeline
currently depends on the timestamp value itself.)

### Running against a live camera (production)

Identical command, `--camera <index>` instead of `--video`:

```bash
python -m src.pipeline.run_weighing_station \
    --camera 0 \
    --calibration calibration.json
```

This runs indefinitely, processing frames as the camera produces them, until the
camera stops, the process is interrupted (Ctrl+C), or (with `--show`) the operator
presses `q` or Esc in the preview window (§6).

On `--camera`, the first `--camera-warmup-frames` (30 by default) frames are read
and discarded before processing starts — most webcams are still ramping
auto-exposure/white-balance for a moment after opening, and without this that
ramp could be read as noisy OCR output for a moment. Not applied to `--video`,
which has no such ramp-up.

### Overriding the config for a single run

Any of the flags below overrides just that one value from `station1_config.yaml`
for this run only — the file itself is untouched.

```bash
python -m src.pipeline.run_weighing_station \
    --video station_footage.mp4 \
    --calibration calibration.json \
    --tolerance 1.0
```

### CLI options

| Flag | Required | Meaning |
|---|---|---|
| `--video PATH` | one of `--video` / `--camera` | Recorded video file to replay. |
| `--camera N` | one of `--video` / `--camera` | Camera index for a live feed. |
| `--calibration PATH` | yes | Calibration JSON from §4. |
| `--config PATH` | no (default `config/station1_config.yaml`) | Path to the station config YAML (§3). |
| `--tolerance FLOAT` | no (overrides `tolerance`) | Allowed deviation from every target for this run only. |
| `--required-matches N` | no (overrides `required_matches`) | Consecutive matching OCR reads required, for this run only. |
| `--snapshot-dir PATH` | no (overrides `snapshot_dir`) | Where to save PASS snapshots for this run only. |
| `--annotated-output PATH` | no (default: no annotated output) | Write an annotated copy of the frames to this video file (§6). |
| `--show` | no (default: off) | Show a live annotated preview window (§6). |
| `--annotated-fps FLOAT` | no (default `20.0`) | Frame rate for `--annotated-output` when using `--camera`. Ignored for `--video`, which uses the source's own fps automatically. |
| `--camera-warmup-frames N` | no (default `30`) | Frames to discard right after opening `--camera`, before the gate's reference frame is captured, so auto-exposure/white-balance settle first. Ignored for `--video`. |

---

## 6. Visualizing a run

Add `--annotated-output` and/or `--show` to either command from §5 to see what the
station is actually doing, frame by frame — the calibrated regions, live
episode/OCR/stability/batch state, and a PASS/FAIL banner that stays on screen for
a bit after firing rather than flashing for one frame. This never affects the
decision pipeline itself — it only observes the same pipeline object `run()` is
already driving.

```bash
# Save an annotated copy of a recorded-video run.
python -m src.pipeline.run_weighing_station \
    --video station_footage.mp4 \
    --calibration calibration.json \
    --annotated-output annotated.avi

# Watch a live camera feed as it runs.
python -m src.pipeline.run_weighing_station \
    --camera 0 \
    --calibration calibration.json \
    --show
```

What's drawn, verified against a real run:

- **Weighing region** — green outline while the gate is open, gray while closed.
- **Display region** — always outlined in blue.
- **Status lines** — current gate state, the latest OCR reading (or `--` if none),
  and the stability streak as `n/required_matches`.
- **Decision banner** — a full-width green (`PASS`) or red (`FAIL`) bar across the
  bottom, showing the value/target/tolerance, visible for `event_persist_frames`
  frames (30 by default) after the event fires so it's actually visible when
  scrubbing the output, not a one-frame flash.

`--annotated-output` writes one output frame per input frame — confirmed by
reading the written file back and counting frames against the source. For
`--video`, the output plays back at the source's own fps
(`frame_sources.probe_video_fps`); for `--camera`, at `--annotated-fps`
(wall-clock camera timing isn't exactly reproducible in a fixed-fps file either
way).

### Stopping a `--show` run

With `--show`, click the preview window and press `q` or Esc to end the run
cleanly — same effect as Ctrl+C (the video writer, if any, still gets flushed and
closed), just without switching back to the terminal. Without `--show` (e.g. a
headless `--annotated-output`-only run), there's no window to press a key in, so
Ctrl+C is still how you stop it.

### Why there's a pause before anything appears

Building the pipeline loads the PaddleOCR model (`DisplayReader`) before the
camera/video is opened or the `--show` window appears — a few seconds even when
the model is already cached locally, and silent by default (PaddleOCR's own
`show_log=False`). Look for the `display_reader.loading_ocr_model` /
`display_reader.ocr_model_loaded` log lines bracketing it; that pause is expected
and one-time per run, not a stuck camera or frozen window.

---

## 7. Tests

```bash
python -m pytest tests/unit           # fast, mocked — no camera/video/network needed
python -m pytest tests/integration    # real components — downloads the DigitCNN checkpoint on first run
python -m pytest                      # both (pyproject.toml's testpaths covers all of tests/)
python -m pytest -m "not integration" # unit-equivalent, by marker instead of path
```

**`paddlepaddle-gpu` tests run in their own process automatically.**
`test_paddle_display_reader.py` (marked `paddle_gpu`) can't share a `pytest`
process with the torch-dependent tests (see below), so `tests/conftest.py`
leaves it out of the main collection and `tests/unit/test_paddle_gpu_isolated.py`
runs it in a fresh `pytest` process instead — a plain `python -m pytest` covers
everything. To run just those tests, name the file directly (it's still
collected when targeted explicitly):

```bash
python -m pytest tests/unit/test_paddle_display_reader.py
```

The split has to happen at collection time, not by `-m paddle_gpu` /
`-m "not paddle_gpu"` — pytest imports every test file under `testpaths`
before marker filtering applies, so a marker-only split still imports both
`torch` and `paddle` into one process and crashes anyway. The same constraint
applies to the stations themselves: Station 1 (PaddleOCR) must never import
Station 2's torch-based code, which `tests/unit/test_process_isolation.py`
checks (see `src/utils/webapp_publisher.py`).

`torch` (used by DigitCNN/ultralytics) and `paddlepaddle-gpu` cannot both be
imported in the same process on this machine — both bundle their own CUDA
pybind11 bindings and the second one to load crashes with `generic_type: type
'_gpuDeviceProperties' is already registered!`. Production code is structured
to avoid this (`WeighingStationPipeline.from_config` only ever imports
whichever backend `display_reader_backend` actually selects, never both), but
a single `pytest` run naturally collects every test file — including ones
that need real `torch` and the one that needs real `paddle` — into one
process. A plain CPU `paddlepaddle` install doesn't hit this; the split is
only needed with the GPU build.

`tests/unit/test_config.py` loads the real shipped `config/station1_config.yaml`
as one of its tests — a syntax or validation mistake in that file fails the test
suite, not surfaces on the line.

`tests/integration/test_run_from_recorded_video.py` is the test that most directly
mirrors this README's §5 workflow: it writes a real `.avi`, replays it through
`iter_video_frames()` + `run()` against real (non-mocked) components, and asserts
a `PASS` event with a saved snapshot comes out — the same code path
`run_weighing_station.py --video` uses.

`tests/integration/test_annotated_video_output.py` does the same for §6: real
pipeline, real `AnnotatedOutputSink`, and asserts the written video has exactly
one output frame per input frame and that an early (gate-closed) frame looks
visibly different from a late (PASS-banner) frame.

---

## 8. Worked example: calibrate from an image, test against a video

Putting §4 and §5 together end to end:

```bash
# 1. One-time calibration from a still reference photo.
python -m src.calibration.calibrate_station --image station_reference.jpg --out calibration.json

# 2. Replay recorded footage against that calibration, using
#    config/station1_config.yaml's targets/tolerance as-is.
python -m src.pipeline.run_weighing_station \
    --video station_footage.mp4 \
    --calibration calibration.json
```

`calibration.json` and anything under `snapshot_dir` (`snapshots/` by default) are
per-install/per-run artifacts, not shared code — don't commit them. `.gitignore`
already excludes `calibration.json` by name and every snapshot file by extension
(`*.jpg`). `config/station1_config.yaml` itself IS committed — it's the shared,
documented default every operator starts from.

---

## Station 2 (Pour Sequence Verification)

Implements §05 of `powder-line-vision-design-proposal.md`, refined against how
this line actually runs: **a pour always involves TWO plates poured together,
one per hand.** So confirming a pour means confirming, for a matched pair:
which **colour** both plates are, that they're the **same** colour as each
other, and that they've actually been **tilted** to pour (not just placed in
the zone).

**Flow:** the plate-colour detector (`src/detection/plate_detector.py`) runs
`detect_all()` on the **full, uncropped frame every frame** — the operator
can't be constrained to one detection zone, so there's no presence gate
deciding *when* to look, and it needs to
see both plates at once, not just the best-scoring one. Box-to-track
association and lifecycle (`src/detection/plate_tracker.py`) are delegated to
`boxmot`'s **ByteTrack** — a real Kalman-filter multi-object tracker, not a
hand-rolled IoU match: an occluded track's position keeps advancing from its
estimated velocity instead of freezing at its last seen box (critical mid-pour,
when a plate is both occluded *and* still moving), and a `min_hits`
confirmation scheme means a one-off false detection never gets reported as a
track at all. `PlateTracker` layers its own logic on top of whatever track ID
ByteTrack assigns: colour is settled by **majority vote** over each track's
last few MATCHED detections so one misclassified frame can't flip the outcome.
Each track also watches its own bounding-box SHAPE for a genuine tilting
motion: a round plate/cap viewed face-on has one aspect ratio (height/width);
rotated ~90° to pour, the box collapses toward a narrow rectangle — a very
different ratio, regardless of where in frame it happens to be. The track's
first-seen ratio becomes its baseline; the plate is confirmed **tilted** once
the current ratio has changed from it by `tilt_aspect_ratio_factor`-fold
(either narrower or wider — symmetric). An earlier version instead watched the
box's *centre* move, on the theory that a tip swings it through an arc — real
pour footage showed that's the wrong proxy for these plates specifically:
they're rotated roughly about their own centre (a wrist twist), so the box
barely translates even while visibly, dramatically rotating. Shape collapse
doesn't care where the rotation pivot is.

A calibrated **pour zone** near the machine's inlet
(`src/presence/pour_zone_gate.py`) confirms exactly two tracks dwelled there
**together** long enough to count as a candidate pour-pair — filtering out a
plate just passing through on its way to a bench. Once that pair is confirmed,
the pipeline (`src/pipeline/pour_sequence_station.py`) checks it: if the two
plates disagree on colour, that's an immediate FAIL (a mismatched pair is
already wrong, it doesn't need to wait for tilt); if they agree but haven't
both tilted yet, it keeps waiting on that same pair; once they agree **and**
both have tilted, the shared colour is fed to a
`WaitFirst → WaitSecond → Pass/Fail` state machine
(`src/pipeline/sequence_gate.py`): the only PASS path is the configured first
colour-pair followed by the second; any other order (reversed, or the same
colour pair twice) is a FAIL, and a `WaitSecond` that never sees a second pour
within a configurable timeout silently resets — no incident logged, since
nothing wrong was actually observed.

Unlike Station 1 (snapshot on PASS only), **§6.4 calls for image evidence on
every PASS *and* FAIL** from Station 2, so a snapshot is saved on both.

### 9. Repository layout (Station 2 additions)

```
config/
  station2_config.yaml         # every decision/control parameter, mirrors station1_config.yaml's pattern
src/
  pour_sequence_config.py      # PourSequenceConfig: loads + validates the YAML above
  calibration/
    pour_zone_calibration.py   # PourZoneCalibration: the one pour_zone region, JSON load/save
    calibrate_pour_zone.py     # interactive calibration tool (reuses calibrate_station.py's ROI selector)
  detection/
    plate_detector.py          # PlateColorDetector (shared with Station 1) -- detect_all() returns every box, with bbox
    plate_tracker.py           # PlateTracker/PlateTrack: boxmot ByteTrack association, majority-vote colour, tilt detection
  presence/
    pour_zone_gate.py          # PourZoneGate: confirms a PAIR of tracks dwelling together, keyed by track_id pair
  pipeline/
    pour_sequence_types.py     # PourEvent, SequenceEvent (Decision is shared with Station 1)
    sequence_gate.py           # PourSequenceGate: the WaitFirst/WaitSecond state machine (Fig. 03)
    pour_sequence_station.py   # PourSequenceStationPipeline: orchestrates the full flow
    run_pour_sequence_station.py  # CLI: drives the pipeline off --camera or --video (frame_sources.py is shared)
  utils/
    pour_sequence_annotator.py         # PourSequenceAnnotator: draws pour-zone/track/sequence overlay
    pour_sequence_annotated_output.py  # PourSequenceAnnotatedOutputSink: sends annotated frames to a video file and/or a live window
```

### 10. Configuration

Same one-file-per-station pattern as Station 1: every decision/control
parameter lives in **`config/station2_config.yaml`**, each with a comment.
Summary:

| Parameter | Meaning |
|---|---|
| `plate_detector_weights` | Path to the trained plate-colour detector. |
| `plate_detector_confidence` | Minimum detection confidence before a frame's classification contributes to a track's vote. |
| `pour_sequence` | `[first_colour, second_colour]` — the only order that PASSes. |
| `sequence_timeout_seconds` | How long `WaitSecond` waits for a second pour-pair before silently resetting. |
| `vote_window` | Number of recent MATCHED detections a track's colour vote is taken over. |
| `frame_rate` | Actual fps of the video/camera feed — scales ByteTrack's occlusion-tolerance buffer (`track_buffer`). |
| `track_thresh` | Minimum confidence ByteTrack itself requires for its high-confidence association pass. |
| `match_thresh` | Association distance threshold (1 − IoU) — higher tolerates more drift when re-matching after occlusion. |
| `track_buffer` | Frames (scaled by `frame_rate`) a track survives with no matching detection — bridges hand occlusion. |
| `min_hits` | Consecutive matches required before a new track is reported at all — suppresses one-off false detections. |
| `min_dwell_seconds` | How long exactly two plates must dwell in the pour zone **together** to be a candidate pour-pair. |
| `tilt_aspect_ratio_factor` | How many-fold a plate's box aspect ratio must change from its first-seen shape before it's confirmed tilted (default 1.5). |
| `snapshot_dir` / `snapshot_prefix` | Where PASS **and** FAIL snapshots are saved (blank disables saving). |
| `mongo_uri` / `mongo_database` / `mongo_collection` | Same MongoDB event-log pattern as Station 1; blank disables it. |

### 11. Calibration

Station 2 calibrates a single region — the **pour zone** near the machine's
inlet (detection itself always runs full-frame, so there's nothing else to
mark):

```bash
python -m src.calibration.calibrate_pour_zone --image station2_reference.jpg --out pour_zone.json
```

Produces:

```json
{ "pour_zone": [400, 250, 120, 100] }
```

`--camera 0` and `--video sample.mp4 --frame-index 0` work the same way as
Station 1's calibration tool (§4) — mutually exclusive with `--image`.

### 12. Running the station

```bash
python -m src.pipeline.run_pour_sequence_station \
    --video station2_footage.mp4 \
    --calibration pour_zone.json

python -m src.pipeline.run_pour_sequence_station \
    --camera 0 \
    --calibration pour_zone.json
```

Every decision parameter comes from `config/station2_config.yaml` unless a
different `--config PATH` is given. Each resolved PASS/FAIL cycle is logged to
stdout as it's produced, e.g.:

```
2026-08-19 09:12:04 [info     ] pour_sequence_station.event  decision=PASS first_pour=blue_plate second_pour=bare_plate reason='blue_plate then bare_plate -- correct order' snapshot_path=snapshots\sequence_event_20260819_...jpg
```

Add `--annotated-output` and/or `--show`, same as Station 1 (§6), to visualize
the run: the pour-zone box (green once a pair of plates is confirmed dwelling
together, gray otherwise), every current detection box in yellow (detection
runs full-frame, so these can appear anywhere, not just inside the zone), a
status line per tracked plate showing its colour and whether it's tilted yet,
live sequence-state text, and a PASS/FAIL banner that persists for a bit after
firing. This never affects the decision pipeline — it only observes the same
pipeline object `run()` is already driving.

```bash
python -m src.pipeline.run_pour_sequence_station \
    --video station2_footage.mp4 \
    --calibration pour_zone.json \
    --annotated-output annotated.avi

python -m src.pipeline.run_pour_sequence_station \
    --camera 0 \
    --calibration pour_zone.json \
    --show
```

### 13. Tests

```bash
python -m pytest tests/unit -k "plate_tracker or pour_zone or sequence_gate or pour_sequence"
```

(this also covers the annotator/output-sink tests, since they're named
`test_pour_sequence_annotator*.py`.)

`tests/unit/test_pour_sequence_station.py` exercises the full pipeline with
the real tracker, pour-zone gate, and sequence gate (only the detector's
underlying model is faked) — including the reversed-order, same-colour-twice,
and timeout-then-fresh-cycle scenarios from §5.3's pass/fail table.

---

## Web demo UI (both stations, one browser page)

`webapp/app.py` is a local Flask app that puts both stations behind a single
browser page, for demoing the pipelines without a terminal: upload a recorded
video for either station and watch it processed **live**, frame by frame,
through the real detection pipeline — not a "process fully, then play the
result" flow. It reuses each station's pipeline/calibration/config exactly as
the CLIs (§5, §12) do; it's a different frame source and a different way to
watch the output, not a different decision path.

### 14. Running it

Both stations must already be calibrated (§4, §11) — `calibration.json` and
`pour_zone.json` are expected at the repo root, same files/paths the CLIs use:

```bash
python -m webapp.app
```

Then open **http://localhost:5000**. `MAX_CONTENT_LENGTH` is set generously
(1 GB) for demo-sized video uploads; there's no separate `--video`/`--camera`
flag here — everything is driven from the browser.

Streaming is plain MJPEG (`multipart/x-mixed-replace`) over a long-lived GET
response — the browser's `<img>` tag renders each JPEG chunk as it arrives
natively, no video codec/container involved. `import torch` is forced to
happen before PaddleOCR's own import chain (Station 1's `display_reader.py`)
in `webapp/app.py`, regardless of which station a demo user runs first — see
that module's docstring for the Windows DLL load-order conflict this avoids.

### 15. The three pages

- **Overview** — today's batch counts (batches, successful weighing,
  successful mixing) and hour-by-hour PASS/FAIL bar charts for each station.
- **Live Monitoring** — the upload-and-watch flow described above: one video
  canvas per station, each showing that station's own annotated stream while
  it's running (§6/§12's overlay, live instead of written to a file).
- **Analytics** — the same PASS/FAIL breakdown as Overview, filtered by a
  chosen period: a single day (hourly), a week or month (day-wise, or
  averaged hour-wise across the period), or a custom from/to date range.

### 16. Where the numbers come from

Every decision either pipeline returns while streaming through Live
Monitoring — **PASS and FAIL both** — is recorded to a local SQLite database,
`webapp/analytics.db` (created automatically on first run; gitignored,
per-install runtime data, same as `calibration.json`). This is intentionally
separate from each pipeline's own `event_repository` audit trail (§3, §10),
which `webapp/app.py` always disables (`event_log_backend="none"` /
`mongo_uri=None`) — that audit trail is PASS-only by design (Station 1) or
needs a running MongoDB (Station 2), and the dashboards need failures too.

A **batch** is two matched plates (one of each detected colour) moving
through a station together — not tracked as a single unit anywhere upstream,
so `webapp/store.py` reconstructs it per station:

- **Mixing (Station 2):** one `SequenceEvent` from the pipeline already IS
  one batch — `sequence_gate.py` (§5.3/Fig. 03) already requires the first
  configured colour followed by the second before it resolves PASS/FAIL.
- **Weighing (Station 1):** no such pairing exists upstream — every stable
  reading is its own independent `WeighingEvent`. A batch here is two
  consecutive plates of *different* detected colours (order-agnostic, unlike
  Station 2); several retries of the same plate (an operator adjusting powder
  after a FAIL) collapse into that plate's single, final outcome first, so a
  retried plate never counts as more than one plate.

See `webapp/store.py`'s module docstring for the full reasoning, and
`GET /api/overview` / `GET /api/analytics` (query params `range`
`day|week|month|custom`, `date`, `mode` `daily|hourly_avg`, `from`/`to`) for
the JSON these pages are built from.
