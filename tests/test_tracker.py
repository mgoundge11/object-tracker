"""Unit tests for ObjectTrackerService and video I/O without downloading weights."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from object_tracker.tracker import ObjectTrackerService, TrackerConfig


def _create_sample_video(
    path: Path, num_frames: int = 6, width: int = 160, height: int = 120
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 5, 20), (50 + i * 5, 80), (0, 255, 0), -1)
        writer.write(frame)
    writer.release()


class _FakeTensor:
    def __init__(self, data: list) -> None:
        self._data = data

    def cpu(self) -> "_FakeTensor":
        return self

    def int(self) -> "_FakeTensor":
        return _FakeTensor([int(x) for x in self._data])

    def tolist(self) -> list:
        return self._data


class _FakeBoxes:
    def __init__(self, boxes, classes, confs, ids) -> None:
        self.xyxy = _FakeTensor(boxes)
        self.cls = _FakeTensor(classes)
        self.conf = _FakeTensor(confs)
        self.id = _FakeTensor(ids)

    def __len__(self) -> int:
        return len(self.xyxy.tolist())


class _FakeYOLO:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.predictor = SimpleNamespace(trackers=[SimpleNamespace(reset=lambda: None)])

    def track(self, frame, **kwargs):
        self.calls.append(kwargs)
        classes = kwargs.get("classes")
        if classes == [0]:
            boxes = _FakeBoxes([[10, 20, 50, 80]], [0], [0.92], [1])
        else:
            boxes = _FakeBoxes([[10, 20, 50, 80], [70, 30, 120, 90]], [0, 2], [0.92, 0.85], [1, 2])
        return [SimpleNamespace(boxes=boxes, names={0: "person", 2: "car"})]


def test_track_video_filters_classes_and_writes_output(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_video = tmp_path / "tracked.mp4"
    _create_sample_video(input_video, num_frames=5)

    fake_model = _FakeYOLO()
    progress_updates: list[tuple[int, int]] = []

    service = ObjectTrackerService(
        config=TrackerConfig(tracker_type="bytetrack"),
        model_loader=lambda _: fake_model,
    )
    result = service.track_video(
        input_path=input_video,
        output_path=output_video,
        selected_classes=["person"],
        progress_callback=lambda done, total: progress_updates.append((done, total)),
    )

    assert output_video.exists()
    assert output_video.stat().st_size > 0
    assert result.processed_frames == 5
    assert result.unique_track_count == 1
    assert result.counts_by_class == {"person": 1}
    assert result.selected_classes == ["person"]
    assert fake_model.calls[0]["classes"] == [0]
    assert fake_model.calls[0]["tracker"] == "bytetrack.yaml"
    assert len(progress_updates) == 5


def test_tracker_config_rejects_invalid_tracker() -> None:
    with pytest.raises(ValueError, match="Unsupported tracker"):
        TrackerConfig(tracker_type="invalid")  # type: ignore[arg-type]


def test_track_camera_with_mock_capture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class _FakeCapture:
        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 160.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 120.0
            return 15.0

        def read(self):
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _idx: _FakeCapture())

    output_video = tmp_path / "cam.mp4"
    service = ObjectTrackerService(model_loader=lambda _: _FakeYOLO())
    result = service.track_camera(
        camera_index=0,
        selected_classes=["person"],
        output_path=output_video,
        show_window=False,
        max_frames=3,
    )

    assert result.processed_frames == 3
    assert result.unique_track_count == 1
    assert result.counts_by_class == {"person": 1}
    assert output_video.exists() and output_video.stat().st_size > 0
