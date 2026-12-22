"""Pydantic schemas for the FastAPI object-tracking API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

JobStatus = Literal["queued", "processing", "completed", "failed"]


class HealthResponse(BaseModel):
    """Service health metadata."""

    status: str = "ok"
    version: str
    model_name: str


class CocoClassItem(BaseModel):
    """Single selectable object class."""

    id: int
    name: str


class ClassesResponse(BaseModel):
    """Available object classes and tracking algorithms."""

    classes: list[CocoClassItem]
    trackers: list[str]


class JobSummary(BaseModel):
    """Tracking metrics produced when a video job finishes."""

    unique_track_count: int
    counts_by_class: dict[str, int]
    total_frames: int
    processed_frames: int
    fps: float
    duration_seconds: float
    selected_classes: list[str]
    tracker_type: str


class JobResponse(BaseModel):
    """State and result metadata for a video tracking job."""

    job_id: str
    status: JobStatus
    progress: int = Field(ge=0, le=100)
    filename: str
    tracker_type: str
    selected_classes: list[str]
    created_at: datetime
    error: str | None = None
    video_url: str | None = None
    summary: JobSummary | None = None
