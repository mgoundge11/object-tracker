# Object Tracker (YOLO26 + FastAPI)

Video object detection and multi-object tracking web application built with Ultralytics YOLO26, ByteTrack/BoT-SORT, FastAPI, and `uv`.

## Quickstart

```powershell
# Sync environment (installs Ultralytics YOLO26, FastAPI, Uvicorn, PyAV, pytest, ruff)
uv sync

# Start the FastAPI backend (Swagger docs at http://127.0.0.1:8000/docs)
uv run object-tracker serve --reload

# List all 80 supported COCO object classes
uv run object-tracker classes

# Run tracking on a local video file
uv run object-tracker track path\to\video.mp4 --classes person car --tracker bytetrack -o outputs\tracked.mp4

# Run live webcam tracking
uv run object-tracker camera --classes person "cell phone" --tracker bytetrack

# Run unit & API tests and linter
uv run pytest
uv run ruff check .
```
