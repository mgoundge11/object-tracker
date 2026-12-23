"""API integration tests for the FastAPI object-tracker endpoints."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi.testclient import TestClient

from object_tracker.api import create_app
from object_tracker.jobs import TrackingJobManager
from object_tracker.tracker import ObjectTrackerService


def _create_sample_video(path: Path, num_frames: int = 4) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 5, 20), (50 + i * 5, 80), (0, 255, 0), -1)
        writer.write(frame)
    writer.release()


class _FakeTensor:
    def __init__(self, data: list) -> None:
        self._data = data

    def cpu(self) -> _FakeTensor:
        return self

    def int(self) -> _FakeTensor:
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
        self.predictor = SimpleNamespace(trackers=[SimpleNamespace(reset=lambda: None)])

    def track(self, frame, **kwargs):
        boxes = _FakeBoxes([[10, 20, 50, 80], [70, 30, 120, 90]], [0, 2], [0.92, 0.85], [1, 2])
        return [SimpleNamespace(boxes=boxes, names={0: "person", 2: "car"})]


def _build_test_client(tmp_path: Path) -> TestClient:
    service = ObjectTrackerService(model_loader=lambda _: _FakeYOLO())
    manager = TrackingJobManager(workspace_dir=tmp_path / "jobs", tracker_service=service)
    app = create_app(job_manager=manager)
    return TestClient(app)


def test_health_and_classes_endpoints(tmp_path: Path) -> None:
    with _build_test_client(tmp_path) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers["content-type"]
        assert "YOLO26 Object Tracker" in index_resp.text

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        classes_resp = client.get("/api/classes")
        assert classes_resp.status_code == 200
        data = classes_resp.json()
        assert len(data["classes"]) == 80
        assert data["classes"][0] == {"id": 0, "name": "person"}
        assert "bytetrack" in data["trackers"]
        assert "botsort" in data["trackers"]


def test_create_job_and_poll_to_completion(tmp_path: Path) -> None:
    sample_video = tmp_path / "input.mp4"
    _create_sample_video(sample_video, num_frames=4)

    with _build_test_client(tmp_path) as client:
        with sample_video.open("rb") as fh:
            create_resp = client.post(
                "/api/jobs",
                files={"file": ("input.mp4", fh, "video/mp4")},
                data={"classes": "person, car", "tracker": "botsort", "confidence": "0.3"},
            )
        assert create_resp.status_code == 202
        job = create_resp.json()
        job_id = job["job_id"]
        assert job["selected_classes"] == ["person", "car"]

        final_job = job
        for _ in range(50):
            poll_resp = client.get(f"/api/jobs/{job_id}")
            assert poll_resp.status_code == 200
            final_job = poll_resp.json()
            if final_job["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert final_job["status"] == "completed", final_job.get("error")
        assert final_job["progress"] == 100
        assert final_job["summary"]["processed_frames"] == 4
        assert final_job["summary"]["tracker_type"] == "botsort"
        assert final_job["video_url"] == f"/api/jobs/{job_id}/video"

        video_resp = client.get(final_job["video_url"])
        assert video_resp.status_code == 200
        assert video_resp.headers["content-type"] == "video/mp4"
        assert len(video_resp.content) > 0


def test_create_job_rejects_invalid_inputs(tmp_path: Path) -> None:
    with _build_test_client(tmp_path) as client:
        bad_ext = client.post(
            "/api/jobs",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        bad_class = client.post(
            "/api/jobs",
            files={"file": ("clip.mp4", b"1234", "video/mp4")},
            data={"classes": "unicorn"},
        )
        assert bad_class.status_code == 400

        missing_job = client.get("/api/jobs/nonexistent")
        assert missing_job.status_code == 404


def test_websocket_webcam_tracking(tmp_path: Path) -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    b64_frame = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    with _build_test_client(tmp_path) as client:
        with client.websocket_connect("/ws/track-webcam") as ws:
            ws.send_json(
                {
                    "image": b64_frame,
                    "classes": ["person", "car"],
                    "tracker": "bytetrack",
                    "confidence": 0.3,
                }
            )
            msg = ws.receive_json()
            assert msg["frame_width"] == 160
            assert msg["frame_height"] == 120
            assert msg["unique_track_count"] == 2
            assert msg["counts_by_class"] == {"car": 1, "person": 1}
            assert len(msg["detections"]) == 2

            ws.send_json({"action": "reset"})
            reset_msg = ws.receive_json()
            assert reset_msg == {"status": "reset"}
