"""Background job queue and storage manager for video tracking tasks."""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from object_tracker.coco_classes import COCO_CLASSES, resolve_class_ids
from object_tracker.schemas import JobResponse, JobStatus, JobSummary
from object_tracker.tracker import (
    SUPPORTED_TRACKERS,
    ObjectTrackerService,
    TrackerConfig,
    TrackerName,
)

ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
DEFAULT_MAX_UPLOAD_MB = 100


@dataclass
class _JobRecord:
    job_id: str
    filename: str
    input_path: Path
    output_path: Path
    tracker_type: TrackerName
    selected_classes: list[str]
    confidence: float
    created_at: datetime
    status: JobStatus = "queued"
    progress: int = 0
    error: str | None = None
    summary: JobSummary | None = None
    class_filter_input: list[str] = field(default_factory=list)

    def to_response(self) -> JobResponse:
        video_url = f"/api/jobs/{self.job_id}/video" if self.status == "completed" else None
        return JobResponse(
            job_id=self.job_id,
            status=self.status,
            progress=self.progress,
            filename=self.filename,
            tracker_type=self.tracker_type,
            selected_classes=self.selected_classes,
            created_at=self.created_at,
            error=self.error,
            video_url=video_url,
            summary=self.summary,
        )


class TrackingJobManager:
    """Manages asynchronous video tracking jobs backed by a single-worker executor."""

    def __init__(
        self,
        workspace_dir: Path | None = None,
        tracker_service: ObjectTrackerService | None = None,
        max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB,
    ) -> None:
        default_dir = Path(os.environ.get("OBJECT_TRACKER_DATA_DIR", "data/jobs"))
        self.workspace_dir = Path(workspace_dir or default_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.tracker_service = tracker_service or ObjectTrackerService()
        self.max_upload_bytes = max_upload_mb * 1024 * 1024

        self._lock = threading.Lock()
        self._jobs: dict[str, _JobRecord] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tracker-worker")

    def submit_job(
        self,
        filename: str,
        payload: bytes,
        selected_classes: Sequence[str] | None = None,
        tracker_type: TrackerName = "bytetrack",
        confidence: float = 0.25,
    ) -> JobResponse:
        """Validate upload and queue a background tracking job."""
        safe_name = Path(filename or "upload.mp4").name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in ALLOWED_VIDEO_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            raise ValueError(f"Unsupported video format '{suffix}'. Allowed: {allowed}.")
        if not payload:
            raise ValueError("Uploaded video file is empty.")
        if len(payload) > self.max_upload_bytes:
            max_mb = self.max_upload_bytes // (1024 * 1024)
            raise ValueError(f"File exceeds maximum allowed size of {max_mb} MB.")
        if tracker_type not in SUPPORTED_TRACKERS:
            raise ValueError(
                f"Unsupported tracker '{tracker_type}'. Choose from {SUPPORTED_TRACKERS}."
            )
        if not 0.0 < confidence <= 1.0:
            raise ValueError("confidence must be in (0.0, 1.0].")

        class_ids = resolve_class_ids(selected_classes)
        resolved_names = [COCO_CLASSES[cid] for cid in class_ids] if class_ids else ["all"]

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.workspace_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        input_path = job_dir / f"input{suffix}"
        output_path = job_dir / "tracked.mp4"
        input_path.write_bytes(payload)

        record = _JobRecord(
            job_id=job_id,
            filename=safe_name,
            input_path=input_path,
            output_path=output_path,
            tracker_type=tracker_type,
            selected_classes=resolved_names,
            confidence=confidence,
            created_at=datetime.now(timezone.utc),
            class_filter_input=[str(c) for c in (selected_classes or [])],
        )

        with self._lock:
            self._jobs[job_id] = record

        self._executor.submit(self._run_job, job_id)
        return record.to_response()

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            record = self._jobs[job_id]
            record.status = "processing"
            record.progress = 1

        def on_progress(done: int, total: int) -> None:
            pct = int(min(99, max(1, (done / max(total, 1)) * 100)))
            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id].progress = pct

        try:
            # Reuse cached model loader while applying per-job confidence/tracker settings
            service = ObjectTrackerService(
                config=TrackerConfig(
                    model_name=self.tracker_service.config.model_name,
                    tracker_type=record.tracker_type,
                    confidence=record.confidence,
                    iou=self.tracker_service.config.iou,
                    imgsz=self.tracker_service.config.imgsz,
                    frame_stride=self.tracker_service.config.frame_stride,
                    draw_trails=self.tracker_service.config.draw_trails,
                ),
                model_loader=lambda _: self.tracker_service.get_model(),
            )
            result = service.track_video(
                input_path=record.input_path,
                output_path=record.output_path,
                selected_classes=record.class_filter_input or None,
                tracker_type=record.tracker_type,
                progress_callback=on_progress,
            )
            summary = JobSummary(
                unique_track_count=result.unique_track_count,
                counts_by_class=result.counts_by_class,
                total_frames=result.total_frames,
                processed_frames=result.processed_frames,
                fps=result.fps,
                duration_seconds=result.duration_seconds,
                selected_classes=result.selected_classes,
                tracker_type=result.tracker_type,
            )
            with self._lock:
                record.status = "completed"
                record.progress = 100
                record.summary = summary
        except Exception as exc:
            with self._lock:
                record.status = "failed"
                record.error = str(exc)

    def get_job(self, job_id: str) -> JobResponse | None:
        """Return the current state of a job, or None if not found."""
        with self._lock:
            record = self._jobs.get(job_id)
            return record.to_response() if record is not None else None

    def list_jobs(self) -> list[JobResponse]:
        """List all jobs ordered newest-first."""
        with self._lock:
            records = sorted(self._jobs.values(), key=lambda r: r.created_at, reverse=True)
            return [r.to_response() for r in records]

    def get_output_video_path(self, job_id: str) -> Path | None:
        """Return the tracked MP4 path if the job completed and the file exists."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None or record.status != "completed":
                return None
            return record.output_path if record.output_path.exists() else None

    def shutdown(self) -> None:
        """Stop the background worker cleanly."""
        self._executor.shutdown(wait=True, cancel_futures=False)
