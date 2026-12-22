"""Video I/O, metadata inspection, browser-compatible H.264 writing, and drawing helpers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """Basic properties of an input video file."""

    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        return round(self.frame_count / self.fps, 2) if self.fps > 0 else 0.0


@dataclass(frozen=True)
class TrackedDetection:
    """Single tracked object bounding box in one frame."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


def get_video_metadata(video_path: Path) -> VideoMetadata:
    """Read resolution, FPS, and frame count from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return VideoMetadata(width=width, height=height, fps=fps, frame_count=frame_count)
    finally:
        cap.release()


class BrowserVideoWriter:
    """Write BGR frames to an MP4 file using H.264 (via PyAV) for browser playback.

    Falls back to OpenCV's ``mp4v`` codec if ``libx264`` is unavailable in the runtime.
    """

    def __init__(self, output_path: Path, width: int, height: int, fps: float) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        # H.264 yuv420p requires even dimensions
        self.width = width if width % 2 == 0 else width - 1
        self.height = height if height % 2 == 0 else height - 1
        self.fps = max(1.0, min(fps, 120.0))
        self._container: Any = None
        self._stream: Any = None
        self._cv_writer: cv2.VideoWriter | None = None
        self._open_writer()

    def _open_writer(self) -> None:
        try:
            self._container = av.open(str(self.output_path), mode="w")
            fps_fraction = Fraction(self.fps).limit_denominator(1000)
            self._stream = self._container.add_stream("libx264", rate=fps_fraction)
            self._stream.width = self.width
            self._stream.height = self.height
            self._stream.pix_fmt = "yuv420p"
            self._stream.options = {"preset": "veryfast", "crf": "23", "movflags": "+faststart"}
        except Exception as exc:
            if self._container is not None:
                self._container.close()
                self._container = None
            self._stream = None
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, (self.width, self.height)
            )
            if not self._cv_writer.isOpened():
                raise RuntimeError(f"Could not open video writer for {self.output_path}") from exc

    def write(self, bgr_frame: np.ndarray) -> None:
        """Encode and write a single BGR OpenCV frame."""
        if bgr_frame.shape[1] != self.width or bgr_frame.shape[0] != self.height:
            bgr_frame = cv2.resize(bgr_frame, (self.width, self.height))

        if self._container is not None and self._stream is not None:
            video_frame = av.VideoFrame.from_ndarray(bgr_frame, format="bgr24")
            for packet in self._stream.encode(video_frame):
                self._container.mux(packet)
        elif self._cv_writer is not None:
            self._cv_writer.write(bgr_frame)

    def close(self) -> None:
        """Flush buffered frames and finalize the MP4 container."""
        if self._container is not None and self._stream is not None:
            for packet in self._stream.encode():
                self._container.mux(packet)
            self._container.close()
            self._container = None
            self._stream = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> BrowserVideoWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def color_for_track_id(track_id: int) -> tuple[int, int, int]:
    """Return a deterministic, high-contrast BGR color for a given track ID."""
    palette = [
        (56, 204, 112),
        (255, 166, 48),
        (94, 114, 255),
        (232, 110, 214),
        (52, 211, 235),
        (110, 231, 183),
        (244, 114, 182),
        (251, 191, 36),
    ]
    return palette[abs(track_id) % len(palette)]


def draw_tracked_frame(
    frame: np.ndarray,
    detections: list[TrackedDetection],
    track_history: dict[int, deque[tuple[int, int]]] | None = None,
    draw_trails: bool = True,
) -> np.ndarray:
    """Annotate a video frame with bounding boxes, track IDs, labels, and optional trails."""
    annotated = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = color_for_track_id(det.track_id)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = f"#{det.track_id} {det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(
            annotated,
            (x1, label_top),
            (x1 + tw + 8, label_top + th + baseline + 6),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 4, label_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

        if draw_trails and track_history is not None:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            history = track_history.setdefault(det.track_id, deque(maxlen=30))
            history.append((cx, cy))
            if len(history) > 1:
                pts = np.array(history, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts], isClosed=False, color=color, thickness=2)

    return annotated
