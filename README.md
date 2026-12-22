# Object Tracker (YOLO26 + FastAPI)

Video object detection and multi-object tracking web application built with Ultralytics YOLO26, ByteTrack/BoT-SORT, FastAPI, and `uv`.

## Phase 1 Quickstart

```powershell
# Create .venv, install package in editable mode, and install dev tools
uv sync

# Run the packaged CLI entry point
uv run object-tracker

# Run tests and linter
uv run pytest
uv run ruff check .
```
