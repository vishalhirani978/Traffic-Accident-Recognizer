# Project Report — Traffic Accident Recognizer (Ultralytics YOLO26)

**Date:** December 12, 2026  
**Specification Reference:** `Pasted text(20261210-141755).txt` (v1.0)  
**Environment Verified:** Python `3.14.7`, `ultralytics==8.4.232`, `opencv-python==5.1.0.95`, `numpy==2.5.5`, CPU execution (`torch.cuda.is_available() == False`)

---

## 1. Executive Summary

Starting from the existing Phase 1 prototype (`config.py`, `main.py`, `tracking.py`, `regions.py`, `events.py`, `outputs.py`, `define_regions.py`, `test_events.py`), all remaining Phase 1 specification gaps and detection bugs were resolved, and the optional **Phase 2** pipeline (rule-triggered confirmation model, YOLO dataset validator/trainer, and Telegram snapshot alerts) was implemented and integrated.

### Key Architectural Checks
- **Ultralytics `RegionCounter` vs. Direct Tracking (Spec Sections 3–4):** Verified in `ultralytics==8.4.232` that `RegionCounter.process()` returns `SolutionResults(plot_im, total_tracks, region_counts)` without exposing per-track boxes or track IDs. The direct `YOLO.track(..., persist=True)` architecture in `tracking.py` combined with OpenCV `pointPolygonTest` in `regions.py` remains the right design.
- **Model Class Verification (Spec Section 6):** Verified `yolo26n.pt` COCO vehicle indices at startup: `{2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}`.

---

## 2. Baseline Diagnostics & Bugs Found

Running diagnostics on the six videos in `vidoes/` uncovered four root issues in the initial prototype:

1. **Tracker Dropping All Vehicles on Distant/Shaky CCTV (`vidoes/single (3).mp4`):**
   - Default BoT-SORT (`botsort.yaml`) returned **0 tracked frames** on `single (3).mp4`, even though raw `YOLO.predict` detected cars at `0.30–0.62` confidence.
   - Switching to ByteTrack (`bytetrack.yaml`) tracked `209/288` frames on `single (3).mp4` and improved CPU inference speed from ~7 FPS to **9.4–10.9 FPS** (no `sparseOptFlow` overhead).
2. **`calculate_heading` Threshold Bug (`events.py`):**
   - `calculate_heading` previously checked `distance < MIN_MOVING_SPEED * DIRECTION_WINDOW` on a half-window (`DIRECTION_WINDOW / 2`), unintentionally requiring **2× `MIN_MOVING_SPEED` (80 px/s)** instead of `40 px/s`.
   - Furthermore, newly entered tracks (`tf=11`, only 2 points in the first half-window) caused false heading-change alerts on normal traffic.
3. **Missing Phase 1 Requirements:**
   - `detect_stalled_vehicles` did **not** check whether the vehicle was inside a lane region (`REGIONS`) or whether other vehicles in the same region were still moving (meaning traffic jams could trigger false stalled-vehicle alarms).
   - `PRE_EVENT_WINDOW` and `POST_EVENT_WINDOW` existed in `config.py` but were unused in `events.py`.
   - `SAVE_FULL_VIDEO` existed in `config.py` but was not implemented in `outputs.py` / `main.py`.
   - Red alert bounding boxes only flashed for a single frame instead of staying on screen for a few seconds (`ALERT_DISPLAY_SECONDS`).
   - Live stream reconnection (`RECONNECT_ATTEMPTS`) and model-load error handling were missing.
   - `requirements.txt` was empty and `README.md` only contained a title line.
4. **Duplicate Class Boxes on Normal Traffic:**
   - On `BackVehcilesTraffic1080p.mp4` and `video1.mp4`, the same physical vehicle sometimes produced overlapping `car` + `truck` boxes (`IoU = 0.94–0.98`). Enabling `agnostic_nms=True` eliminates duplicate cross-class detections on the same vehicle.

---

## 3. Complete Summary of Changes Made

### Modified Files (Phase 1 Completion + Phase 2 Hooks)

| File | Changes Made |
| --- | --- |
| `config.py` | Added `DEVICE = "auto"`, `IMGSZ = 640`, `TRACKER = "bytetrack.yaml"`, `CONF = 0.25`, `RECONNECT_ATTEMPTS = 5`, `RECONNECT_DELAY = 2.0`, `ALERT_DISPLAY_SECONDS = 3.0`, camera-tuning comments, and Phase 2 flags (`ENABLE_CONFIRMATION_MODEL`, `CONFIRMATION_MODEL_PATH`, `CONFIRM_CONF`, `CONFIRM_IMGSZ`, `CONFIRM_CLASSES`, `CONFIRM_MIN_HITS`, `CONFIRM_FRAME_STRIDE`, `REQUIRE_MODEL_CONFIRMATION`, `ENABLE_TELEGRAM_ALERTS`, `TELEGRAM_TOKEN_ENV`, `TELEGRAM_CHAT_ID_ENV`, `ALERT_ONLY_CONFIRMED`). |
| `tracking.py` | Added `resolve_device()` for `"auto"` GPU/CPU selection, `try/except` model loading error handling, `imgsz=IMGSZ`, `tracker=TRACKER`, `agnostic_nms=True`, and refactored smoothed motion calculation (`_compute_smoothed_motion`). |
| `regions.py` | Extracted shared `get_vehicle_regions()` helper with `len(points) >= 3` validation for reuse across counting, stalled-vehicle rules, and logging. |
| `events.py` | Fixed `calculate_heading` speed check (`distance / elapsed >= MIN_MOVING_SPEED`) using smoothed endpoints (`_smoothed_endpoints`); added `>= 3` sample guard per half-window in `detect_abnormal_movement`; updated `detect_collisions` to track candidates across `PRE_EVENT_WINDOW` and `POST_EVENT_WINDOW` using `COLLISION_IOU` and `STOP_SPEED`; updated `detect_stalled_vehicles` to require region membership and moving traffic (`avg_other_speed >= MIN_MOVING_SPEED`) in the same lane. |
| `outputs.py` | Implemented `SAVE_FULL_VIDEO` writer (`outputs/full_<timestamp>.mp4`), collision-safe clip filenames (`_unique_clip_path`), `[HH:MM:SS]` console log format, Phase 2 `AccidentConfirmer` execution on buffered event frames, and asynchronous `TelegramAlertSender` dispatch. Preserved the exact 8-column `events.csv` schema (`timestamp, frame_index, event_type, track_ids, classes, region, score, clip_file`). |
| `main.py` | Added persistent on-screen red alert boxes for `ALERT_DISPLAY_SECONDS` (`draw_active_alerts`), live stream reconnection loop, `NaN`/invalid FPS guard, `cv2.WINDOW_NORMAL` windowing, optional CLI flags (`--source`, `--no-display`, `--save-full`, `--confirm`, `--telegram`), and Phase 2 wiring. |
| `define_regions.py` | Added `--source` CLI override, `cv2.WINDOW_NORMAL`, and `C` key to clear unsaved points. |
| `test_events.py` | Expanded unit tests to 8 checks covering collision overlap, static-overlap negative case, sudden stop, gradual-queue negative case, abnormal movement, stalled vehicle with moving lane traffic, traffic-jam negative case, and region counting. |
| `requirements.txt` | Pinned tested dependencies (`ultralytics==8.4.232`, `opencv-python==5.1.0.95`, `numpy==2.5.5`). |
| `README.md` | Wrote complete documentation: installation, region definition, run commands, camera threshold tuning guide, known limitations, Phase 1 acceptance checklist, and Phase 2 dataset/training/Telegram setup instructions. |

### New Files Created (Phase 2)

| File | Purpose |
| --- | --- |
| `confirm.py` | `AccidentConfirmer` — loads the fine-tuned accident model and runs inference **only on sampled frames around a flagged rule-based event** (`frames[::CONFIRM_FRAME_STRIDE]`) to confirm or dismiss events without slowing down every frame. |
| `train_accident_model.py` | CLI tool to validate YOLO-format datasets (`--check-only`, verifying `data.yaml`, `images/`, `labels/`, normalized `class_id cx cy w h` boxes, and class ranges) and fine-tune `yolo26n.pt` via Ultralytics. |
| `alerts.py` | `TelegramAlertSender` — reads `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` strictly from environment variables and sends an annotated JPEG snapshot + event details (`sendPhoto`) asynchronously on a daemon thread using Python's standard library (`urllib.request`). |
| `test_phase2.py` | Mocked/synthetic unit and integration tests for `AccidentConfirmer`, `validate_yolo_dataset`, `TelegramAlertSender`, and `EventOutputManager` with Phase 2 enabled. |

---

## 4. Verification Results Observed

All tests below were executed after the final code edits:

1. **Phase 1 Unit Tests (`.\.venv\Scripts\python.exe test_events.py`):**
   - **8/8 checks passed** (collision positive & static negative, sudden stop positive & gradual-queue negative, abnormal movement, stalled vehicle positive & traffic-jam negative, region counting).
2. **Phase 2 Unit & Integration Tests (`.\.venv\Scripts\python.exe test_phase2.py`):**
   - **4/4 test suites passed** using a mock confirmation model, temporary synthetic YOLO datasets (valid + corrupted label), mocked `urlopen` for Telegram `sendPhoto`, and `EventOutputManager` integration. *(Live Ultralytics training and live Telegram delivery were not run because no labeled dataset or bot token exists in the workspace.)*
3. **End-to-End Crash Video (`main.py --source "vidoes/rearend (3).mp4" --no-display`):**
   - Processed 140 frames cleanly; detected `abnormal_movement` on track `68` (`score 0.33`), saved MP4 clip `outputs\clips\20261212_124021_abnormal_movement_68.mp4`, and appended row to `outputs/logs/events.csv`.
4. **End-to-End Single-Car Crash Video (`main.py --source "vidoes/single (3).mp4" --no-display`):**
   - Processed all 288 frames cleanly with ByteTrack (`0` events fired under default `CONF=0.25`, `STOP_SPEED=5` because the vehicle decelerated to ~7.7 px/s before flipping upside down into smoke where pre-trained COCO weights stop recognizing it).
5. **Normal Traffic Baseline (300 frames each, `VehicleTracker` + `EventDetector`):**
   - `TwoWayTraffic1080p.mp4`: `10.4 FPS`, `0` false alarms across all 4 rules.
   - `FrontVehcilesTraffic720p.mp4`: `10.9 FPS`, `0` collision/sudden-stop/stalled-vehicle alarms, `1` `abnormal_movement`.
   - `BackVehcilesTraffic1080p.mp4`: `9.4 FPS`, `0` collision/sudden-stop/stalled-vehicle alarms, `5` `abnormal_movement` (from curving/panning road perspective at `score 0.35–0.53`).
6. **Trainer CLI (`train_accident_model.py --help`):**
   - Verified CLI flags and usage output.

---

## 5. What You Need to Do Next

### Step A — Define Lane Regions & Tune Phase 1 per Camera
1. For each camera/video you want to monitor, draw its exact lane polygons:
   ```powershell
   .\.venv\Scripts\python.exe define_regions.py --source "vidoes/BackVehcilesTraffic1080p.mp4"
   ```
   Copy the printed `REGIONS = { ... }` dictionary into `config.py`.
2. Tune pixel thresholds in `config.py` for each camera's resolution and distance:
   - For **distant highway CCTV** (like `vidoes/single (3).mp4`): try `CONF = 0.20`, `MIN_MOVING_SPEED = 30`, `STOP_SPEED = 10`.
   - For **curving/panning roads** (like `vidoes/BackVehcilesTraffic1080p.mp4`): raise `DIRECTION_CHANGE_DEG` (e.g., `75–90`) if normal lane curvature triggers `abnormal_movement`.
3. Test your **full normal-traffic videos**, **heavy-queue videos**, **crash videos**, and a **stalled-vehicle video** end-to-end with `SHOW_WINDOW = True` to visually verify lane counts, 3-second red alert boxes, and saved clips in `outputs/clips/`.

### Step B — Prepare Data & Train the Phase 2 Confirmation Model
1. **Collect/Download an Accident Dataset:**
   - Search **Roboflow Universe** for `"car accident detection"`, `"traffic accident"`, `"road crash"`, or `"vehicle collision"` and export in **YOLO** bounding-box format (`data.yaml` + `images/` + `labels/`).
   - Optionally inspect academic datasets such as **CCD (Car Crash Dataset)** or **DoTA (Detection of Traffic Anomaly)**.
2. **Collect Local Pakistani Road Vehicles (Optional but Recommended):**
   - Gather footage containing **rickshaws**, **Qingqis**, and **motorcycles**, label them in YOLO format, and fine-tune `yolo26n.pt` so `VehicleTracker` detects local vehicles reliably (then update `MODEL` and `VEHICLE_CLASSES` in `config.py`).
3. **Validate Your Dataset Before Training:**
   ```powershell
   .\.venv\Scripts\python.exe train_accident_model.py --data path\to\data.yaml --check-only
   ```
4. **Train the Confirmation Model:**
   ```powershell
   .\.venv\Scripts\python.exe train_accident_model.py --data path\to\data.yaml --epochs 50 --imgsz 640
   ```
   *(If you have access to a GPU machine or Google Colab, train there with `--device 0` for much faster training, then copy `best.pt` back to `models/accident_best.pt`.)*
5. **Activate Confirmation in `config.py`:**
   - Set `CONFIRMATION_MODEL_PATH = "models/accident_best.pt"`.
   - Match `CONFIRM_CLASSES` to the accident class names in your dataset's `data.yaml`.
   - Set `ENABLE_CONFIRMATION_MODEL = True` (and `REQUIRE_MODEL_CONFIRMATION = True` once verified so unconfirmed rule alerts are filtered out).

### Step C — Enable Live Telegram Alerts
1. Create a bot via Telegram `@BotFather` to get your bot token, and get your target `chat_id`.
2. Set both as environment variables (never store them in code):
   ```powershell
   $env:TELEGRAM_BOT_TOKEN = "your-bot-token"
   $env:TELEGRAM_CHAT_ID = "your-chat-id"
   ```
3. Set `ENABLE_TELEGRAM_ALERTS = True` (and optionally `ALERT_ONLY_CONFIRMED = True`) in `config.py`, or run:
   ```powershell
   .\.venv\Scripts\python.exe main.py --confirm --telegram
   ```

---

## 6. Known Limitations

- **2D Camera Perspective:** Bounding boxes can overlap in 2D without an actual collision on low/side-angle cameras; elevated/overhead views work best.
- **Environmental & Wreck Visibility:** Smoke, night lighting, rain, heavy occlusion, and overturned/deformed vehicles (as seen in `single (3).mp4`) reduce pre-trained COCO detector accuracy—this is why Phase 2 fine-tuning is recommended.
- **Track ID Switches:** Crossing or occluded vehicles can swap track IDs in `bytetrack.yaml`, interrupting speed/heading history.
- **Human Verification:** Rule-based events (and even Phase 2 confirmation scores) are triage alerts for human operators, not legal proof of an accident.
