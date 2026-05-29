# People Tracker — Zone-Based Occupancy Analytics

This repository implements a people-tracking and zone-based occupancy analytics pipeline (YOLOv8 + DeepSORT-style tracking fallback). It processes an input video and produces an annotated output video, a per-zone analytics summary, and a frame-by-frame occupancy log.

## What this does
- Detects people and tracks them with persistent IDs.
- Defines 4 zones on the frame and counts occupancy per zone.
- Produces per-zone metrics: live occupancy, unique visitors, average dwell time, peak occupancy and timestamp.
- Outputs an annotated video and analytics files in `outputs/`.

## Files
- `main.py` — main processing script (detection, tracking, zones, analytics)
- `analytics.py` — analytics engine for per-zone stats
- `zones.py` — polygon zone definitions and drawing helpers
- `simple_tracker.py` — lightweight IOU-based tracker used if DeepSORT is unavailable
- `vidp.mp4` — input video (place your input here)
- `outputs/` — generated `output.mp4`, `summary.json`, `frame_log.csv`

## Requirements
- Python 3.10 or 3.11
- Recommended virtualenv created in the repository root (`venv`)
- Key packages (install with pip):
  - `torch`, `torchvision`, `torchaudio` (CPU or GPU build depending on your machine)
  - `deep_sort_realtime`, `ultralytics`, `opencv-python`, `numpy`, `scipy`

# Project: Real-Time People Tracking & Zone-Based Occupancy Analytics

This project implements a people detection, multi-object tracking, and zone-based analytics pipeline designed to process a single input video and produce an annotated output video plus structured analytics.

Goals
- Implement YOLOv8-capable detection with DeepSORT-style tracking (falls back to a simple IOU tracker if DeepSORT / PyTorch is unavailable).
- Define meaningful zones on the frame and compute per-zone metrics: live occupancy, unique visitors, average dwell time, and peak occupancy with timestamp.
- Produce deliverables suitable for evaluation: annotated video, per-zone summary JSON, and frame-by-frame occupancy CSV.

Repository layout
- `main.py` — processing pipeline (detection, tracking, zone assignment, analytics, rendering).
- `zones.py` — zone polygons, colors, `get_zone()` and `draw_zones()` helpers.
- `analytics.py` — `AnalyticsEngine` for counting, dwell accumulation, peak detection, and ID switch logging.
- `simple_tracker.py` — fallback IOU-based tracker used when DeepSORT / torch is not available.
- `vidp.mp4` — expected input video (drop the provided video into repository root).
- `outputs/` — generated artifacts: `output.mp4`, `summary.json`, `frame_log.csv`.

How the solution meets the task
- Phase 1 (Detection & Tracking): Supports YOLOv8 via `ultralytics` when available; otherwise uses HOG + `simple_tracker`. When `torch` and `deep_sort_realtime` are installed, DeepSORT is used with an image-embedder for more robust ID persistence.
- Phase 2 (Zone Definition): Four polygonal zones are defined in `zones.py` with descriptive names. A tracked person's zone is computed from their foot-point (bottom-center of the bounding box).
- Phase 3 (Analytics): `AnalyticsEngine` maintains per-zone `current_ids`, `unique_visitors`, `dwell` (seconds), `peak` and `peak_ts`. It also logs frame-level occupancy snapshots in `frame_log.csv`.
- Phase 4 (Output): The pipeline writes `outputs/output.mp4` (annotated), `outputs/summary.json` (final per-zone metrics) and `outputs/frame_log.csv` (frame-by-frame counts).

Important implementation notes
- Zone assignment rule: uses `cv2.pointPolygonTest(poly, point) >= 0`. This deterministically assigns boundary points to the polygon (no ambiguous floating-edge ties).
- ID switches: `AnalyticsEngine` increments an `id_switches` counter when the main script detects large instantaneous position jumps for the same track ID. Tracking parameters (e.g. `max_age`, `n_init`) were tuned for stability; see `main.py` for exact values.
- Detection/tracking tradeoff: the script performs detection every 2 frames (configurable) to reduce compute while using tracking to bridge frames. This reduces CPU/GPU load with a small risk of increased ID drift.

Quick run (summary)
1. Create and activate virtualenv (PowerShell):
```powershell
(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; & "venv\Scripts\Activate.ps1"
```
2. Install requirements (if `requirements.txt` is empty, install packages below):
```powershell
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --prefer-binary deep_sort_realtime ultralytics opencv-python numpy scipy
```
3. Ensure input video is `vidp.mp4` in repo root and run:
```powershell
python main.py
```
4. Results: check `outputs/output.mp4`, `outputs/summary.json`, `outputs/frame_log.csv`.



