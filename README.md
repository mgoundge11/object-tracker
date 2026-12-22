# Object Tracker (YOLO26 + FastAPI)

Video object detection and multi-object tracking web application built with Ultralytics YOLO26, ByteTrack/BoT-SORT, FastAPI, and `uv`.

## Phase 1 & 2 Quickstart

```powershell
# Sync environment (installs Ultralytics YOLO26, PyAV, OpenCV, pytest, ruff)
uv sync

# List all 80 supported COCO object classes
uv run object-tracker classes

# Run tracking on a local video file
uv run object-tracker track path\to\video.mp4 --classes person car --tracker bytetrack -o outputs\tracked.mp4

# Run unit tests and linter
uv run pytest
uv run ruff check .
```
