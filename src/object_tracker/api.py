"""FastAPI application for YOLO26 multi-object video tracking."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, cast

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from object_tracker import __version__
from object_tracker.coco_classes import list_coco_classes
from object_tracker.jobs import TrackingJobManager
from object_tracker.schemas import (
    ClassesResponse,
    CocoClassItem,
    HealthResponse,
    JobResponse,
)
from object_tracker.tracker import SUPPORTED_TRACKERS, TrackerName


def _parse_class_selection(raw_classes: list[str] | None) -> list[str]:
    """Normalize form values whether sent as repeated fields or comma-separated."""
    if not raw_classes:
        return []
    parsed: list[str] = []
    for entry in raw_classes:
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned:
                parsed.append(cleaned)
    return parsed


def create_app(job_manager: TrackingJobManager | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    manager = job_manager or TrackingJobManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        manager.shutdown()

    app = FastAPI(
        title="YOLO26 Object Tracker API",
        description="Upload videos, select object classes, and track them with ByteTrack/BoT-SORT.",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.job_manager = manager

    @app.get("/", tags=["system"])
    def root() -> dict[str, str]:
        return {
            "message": "YOLO26 Object Tracker API is running.",
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            model_name=manager.tracker_service.config.model_name,
        )

    @app.get("/api/classes", response_model=ClassesResponse, tags=["metadata"])
    def get_classes() -> ClassesResponse:
        items = [CocoClassItem(id=int(c["id"]), name=str(c["name"])) for c in list_coco_classes()]
        return ClassesResponse(classes=items, trackers=list(SUPPORTED_TRACKERS))

    @app.post(
        "/api/jobs",
        response_model=JobResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["jobs"],
    )
    async def create_tracking_job(
        file: Annotated[
            UploadFile,
            File(description="Video file to track (.mp4, .mov, .avi, .mkv, .webm)"),
        ],
        classes: Annotated[
            list[str] | None,
            Form(description="COCO class names or IDs (comma-separated or repeated)"),
        ] = None,
        tracker: Annotated[
            str,
            Form(description="Tracking algorithm: bytetrack or botsort"),
        ] = "bytetrack",
        confidence: Annotated[float, Form(ge=0.05, le=1.0)] = 0.25,
    ) -> JobResponse:
        payload = await file.read()
        selected = _parse_class_selection(classes)
        tracker_clean = tracker.strip().lower()
        if tracker_clean not in SUPPORTED_TRACKERS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported tracker '{tracker}'. Choose from {SUPPORTED_TRACKERS}.",
            )
        try:
            return manager.submit_job(
                filename=file.filename or "upload.mp4",
                payload=payload,
                selected_classes=selected,
                tracker_type=cast(TrackerName, tracker_clean),
                confidence=confidence,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.get("/api/jobs", response_model=list[JobResponse], tags=["jobs"])
    def list_jobs() -> list[JobResponse]:
        return manager.list_jobs()

    @app.get("/api/jobs/{job_id}", response_model=JobResponse, tags=["jobs"])
    def get_job(job_id: str) -> JobResponse:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        return job

    @app.get("/api/jobs/{job_id}/video", tags=["jobs"])
    def download_tracked_video(job_id: str) -> FileResponse:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        if job.status != "completed":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Video is not ready (current status: {job.status}).",
            )
        video_path = manager.get_output_video_path(job_id)
        if video_path is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Tracked video file is missing.",
            )
        return FileResponse(
            path=video_path,
            media_type="video/mp4",
            filename=f"tracked_{job.filename.rsplit('.', 1)[0]}.mp4",
        )

    return app


app = create_app()
