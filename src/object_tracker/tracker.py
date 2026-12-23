"""Core YOLO26 + ByteTrack/BoT-SORT video tracking service."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from object_tracker.coco_classes import COCO_CLASSES, resolve_class_ids
from object_tracker.video import (
    BrowserVideoWriter,
    TrackedDetection,
    draw_tracked_frame,
    get_video_metadata,
)

TrackerName = Literal["bytetrack", "botsort"]
SUPPORTED_TRACKERS: tuple[str, ...] = ("bytetrack", "botsort")


@dataclass(frozen=True)
class TrackerConfig:
    """Configuration options for running video object tracking."""

    model_name: str = "yolo26n.pt"
    tracker_type: TrackerName = "bytetrack"
    confidence: float = 0.25
    iou: float = 0.70
    imgsz: int = 640
    frame_stride: int = 1
    draw_trails: bool = True

    def __post_init__(self) -> None:
        if self.tracker_type not in SUPPORTED_TRACKERS:
            raise ValueError(
                f"Unsupported tracker '{self.tracker_type}'. Choose from {SUPPORTED_TRACKERS}."
            )
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError("confidence must be in (0.0, 1.0].")
        if self.frame_stride < 1:
            raise ValueError("frame_stride must be >= 1.")


@dataclass
class TrackingResult:
    """Summary metrics and output artifact path from a completed tracking run."""

    output_video_path: Path | None
    tracker_type: str
    model_name: str
    selected_classes: list[str]
    total_frames: int
    processed_frames: int
    fps: float
    duration_seconds: float
    unique_track_count: int
    counts_by_class: dict[str, int] = field(default_factory=dict)


def _reset_predictor_trackers(model: Any) -> None:
    """Clear persisted tracker state between independent videos without reloading weights."""
    predictor = getattr(model, "predictor", None)
    if predictor is None:
        return
    trackers = getattr(predictor, "trackers", None)
    if trackers:
        for tracker in trackers:
            if hasattr(tracker, "reset"):
                tracker.reset()
        predictor.trackers = []


def _extract_detections(result: Any) -> list[TrackedDetection]:
    """Convert a single Ultralytics Results object into TrackedDetection records."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy_list = boxes.xyxy.cpu().tolist()
    cls_list = boxes.cls.cpu().tolist()
    conf_list = boxes.conf.cpu().tolist()
    ids_tensor = getattr(boxes, "id", None)
    id_list = ids_tensor.int().cpu().tolist() if ids_tensor is not None else list(range(len(boxes)))
    names = getattr(result, "names", None) or COCO_CLASSES

    detections: list[TrackedDetection] = []
    for coords, cls_val, conf_val, track_id in zip(
        xyxy_list, cls_list, conf_list, id_list, strict=True
    ):
        class_id = int(cls_val)
        class_name = str(names.get(class_id, f"class_{class_id}"))
        x1, y1, x2, y2 = (int(round(v)) for v in coords)
        detections.append(
            TrackedDetection(
                track_id=int(track_id),
                class_id=class_id,
                class_name=class_name,
                confidence=float(conf_val),
                bbox=(x1, y1, x2, y2),
            )
        )
    return detections


class ObjectTrackerService:
    """Runs YOLO26 detection + multi-object tracking on video files."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self.config = config or TrackerConfig()
        self._model_loader = model_loader
        self._model: Any = None

    def get_model(self) -> Any:
        """Lazily load and cache the YOLO model."""
        if self._model is None:
            if self._model_loader is not None:
                self._model = self._model_loader(self.config.model_name)
            else:
                from ultralytics import YOLO

                self._model = YOLO(self.config.model_name)
        return self._model

    def _resolve_tracker_and_classes(
        self,
        selected_classes: Sequence[str | int] | None,
        tracker_type: TrackerName | None,
    ) -> tuple[TrackerName, list[int] | None, list[str]]:
        active_tracker: TrackerName = tracker_type or self.config.tracker_type
        if active_tracker not in SUPPORTED_TRACKERS:
            raise ValueError(
                f"Unsupported tracker '{active_tracker}'. Choose from {SUPPORTED_TRACKERS}."
            )
        class_ids = resolve_class_ids(selected_classes)
        selected_names = [COCO_CLASSES[cid] for cid in class_ids] if class_ids else ["all"]
        return active_tracker, class_ids, selected_names

    def _track_and_annotate_frame(
        self,
        model: Any,
        frame: Any,
        active_tracker: TrackerName,
        class_ids: list[int] | None,
        track_history: dict[int, deque[tuple[int, int]]],
        all_unique_ids: set[int],
        unique_ids_by_class: dict[str, set[int]],
    ) -> Any:
        results = model.track(
            frame,
            persist=True,
            tracker=f"{active_tracker}.yaml",
            classes=class_ids,
            conf=self.config.confidence,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            verbose=False,
        )
        detections = _extract_detections(results[0]) if results else []
        for det in detections:
            all_unique_ids.add(det.track_id)
            unique_ids_by_class[det.class_name].add(det.track_id)

        return draw_tracked_frame(
            frame,
            detections,
            track_history=track_history,
            draw_trails=self.config.draw_trails,
        )

    def track_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        selected_classes: Sequence[str | int] | None = None,
        tracker_type: TrackerName | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> TrackingResult:
        """Track selected object classes across an input video and write an annotated MP4."""
        src = Path(input_path)
        dst = Path(output_path)
        if not src.exists():
            raise FileNotFoundError(f"Input video not found: {src}")

        active_tracker, class_ids, selected_names = self._resolve_tracker_and_classes(
            selected_classes, tracker_type
        )
        meta = get_video_metadata(src)
        model = self.get_model()
        _reset_predictor_trackers(model)

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {src}")

        output_fps = meta.fps / self.config.frame_stride
        track_history: dict[int, deque[tuple[int, int]]] = {}
        unique_ids_by_class: dict[str, set[int]] = defaultdict(set)
        all_unique_ids: set[int] = set()

        processed_frames = 0
        frame_index = 0

        try:
            with BrowserVideoWriter(dst, meta.width, meta.height, output_fps) as writer:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break

                    if frame_index % self.config.frame_stride != 0:
                        frame_index += 1
                        continue

                    annotated = self._track_and_annotate_frame(
                        model=model,
                        frame=frame,
                        active_tracker=active_tracker,
                        class_ids=class_ids,
                        track_history=track_history,
                        all_unique_ids=all_unique_ids,
                        unique_ids_by_class=unique_ids_by_class,
                    )
                    writer.write(annotated)

                    processed_frames += 1
                    frame_index += 1
                    if progress_callback is not None:
                        progress_callback(frame_index, max(meta.frame_count, frame_index))
        finally:
            cap.release()

        counts_by_class = {
            cls_name: len(track_ids)
            for cls_name, track_ids in sorted(unique_ids_by_class.items())
        }

        return TrackingResult(
            output_video_path=dst,
            tracker_type=active_tracker,
            model_name=self.config.model_name,
            selected_classes=selected_names,
            total_frames=meta.frame_count or frame_index,
            processed_frames=processed_frames,
            fps=round(output_fps, 2),
            duration_seconds=meta.duration_seconds,
            unique_track_count=len(all_unique_ids),
            counts_by_class=counts_by_class,
        )

    def track_camera(
        self,
        camera_index: int = 0,
        selected_classes: Sequence[str | int] | None = None,
        tracker_type: TrackerName | None = None,
        output_path: str | Path | None = None,
        show_window: bool = True,
        max_frames: int | None = None,
    ) -> TrackingResult:
        """Run live object tracking from a webcam, optionally saving an annotated MP4."""
        active_tracker, class_ids, selected_names = self._resolve_tracker_and_classes(
            selected_classes, tracker_type
        )
        model = self.get_model()
        _reset_predictor_trackers(model)

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera at index {camera_index}.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        dst = Path(output_path) if output_path is not None else None

        track_history: dict[int, deque[tuple[int, int]]] = {}
        unique_ids_by_class: dict[str, set[int]] = defaultdict(set)
        all_unique_ids: set[int] = set()
        processed_frames = 0
        window_title = "YOLO26 Object Tracker (press 'q' or Esc to quit)"

        writer = BrowserVideoWriter(dst, width, height, fps) if dst is not None else None
        try:
            while max_frames is None or processed_frames < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break

                annotated = self._track_and_annotate_frame(
                    model=model,
                    frame=frame,
                    active_tracker=active_tracker,
                    class_ids=class_ids,
                    track_history=track_history,
                    all_unique_ids=all_unique_ids,
                    unique_ids_by_class=unique_ids_by_class,
                )
                if writer is not None:
                    writer.write(annotated)
                processed_frames += 1

                if show_window:
                    cv2.imshow(window_title, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
        finally:
            cap.release()
            if writer is not None:
                writer.close()
            if show_window:
                cv2.destroyAllWindows()

        counts_by_class = {
            cls_name: len(track_ids)
            for cls_name, track_ids in sorted(unique_ids_by_class.items())
        }
        return TrackingResult(
            output_video_path=dst,
            tracker_type=active_tracker,
            model_name=self.config.model_name,
            selected_classes=selected_names,
            total_frames=processed_frames,
            processed_frames=processed_frames,
            fps=round(fps, 2),
            duration_seconds=round(processed_frames / fps, 2) if fps > 0 else 0.0,
            unique_track_count=len(all_unique_ids),
            counts_by_class=counts_by_class,
        )

    def create_frame_session(self) -> FrameTrackerSession:
        """Create a stateful frame-by-frame tracker session (e.g. for WebSocket webcam)."""
        return FrameTrackerSession(self)


class FrameTrackerSession:
    """Stateful per-connection frame tracker for live browser webcam streams."""

    def __init__(self, service: ObjectTrackerService) -> None:
        self._service = service
        self._active_tracker: TrackerName | None = None
        self._all_unique_ids: set[int] = set()
        self._unique_ids_by_class: dict[str, set[int]] = defaultdict(set)

    def reset(self) -> None:
        """Clear accumulated track IDs and reset Ultralytics tracker state."""
        model = self._service.get_model()
        _reset_predictor_trackers(model)
        self._all_unique_ids.clear()
        self._unique_ids_by_class.clear()
        self._active_tracker = None

    def process_jpeg_bytes(
        self,
        jpeg_bytes: bytes,
        selected_classes: Sequence[str | int] | None = None,
        tracker_type: TrackerName | None = None,
        confidence: float | None = None,
    ) -> dict[str, Any]:
        """Decode a JPEG frame, run tracking with persisted IDs, and return JSON metrics."""
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid JPEG frame data.")

        active_tracker, class_ids, _ = self._service._resolve_tracker_and_classes(
            selected_classes, tracker_type
        )
        conf = self._service.config.confidence if confidence is None else float(confidence)
        if not 0.0 < conf <= 1.0:
            raise ValueError("confidence must be in (0.0, 1.0].")

        model = self._service.get_model()
        if self._active_tracker is None or self._active_tracker != active_tracker:
            _reset_predictor_trackers(model)
            self._active_tracker = active_tracker

        t0 = time.perf_counter()
        results = model.track(
            frame,
            persist=True,
            tracker=f"{active_tracker}.yaml",
            classes=class_ids,
            conf=conf,
            iou=self._service.config.iou,
            imgsz=self._service.config.imgsz,
            verbose=False,
        )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        detections = _extract_detections(results[0]) if results else []
        for det in detections:
            self._all_unique_ids.add(det.track_id)
            self._unique_ids_by_class[det.class_name].add(det.track_id)

        height, width = frame.shape[:2]
        return {
            "frame_width": width,
            "frame_height": height,
            "inference_ms": inference_ms,
            "tracker": active_tracker,
            "unique_track_count": len(self._all_unique_ids),
            "counts_by_class": {
                cls_name: len(ids)
                for cls_name, ids in sorted(self._unique_ids_by_class.items())
            },
            "detections": [
                {
                    "track_id": det.track_id,
                    "class_id": det.class_id,
                    "class_name": det.class_name,
                    "confidence": round(det.confidence, 3),
                    "bbox": list(det.bbox),
                }
                for det in detections
            ],
        }
