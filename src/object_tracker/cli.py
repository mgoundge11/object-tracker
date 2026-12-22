"""Command-line entry point for the object-tracker package."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from object_tracker import __version__
from object_tracker.coco_classes import list_coco_classes
from object_tracker.tracker import SUPPORTED_TRACKERS, ObjectTrackerService, TrackerConfig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="object-tracker",
        description="YOLO26 + ByteTrack/BoT-SORT video object tracking CLI.",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("classes", help="List supported COCO object classes.")

    track_parser = subparsers.add_parser("track", help="Run object tracking on a video file.")
    track_parser.add_argument("input", type=Path, help="Path to input video file.")
    track_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs/tracked.mp4"),
        help="Path for annotated output MP4 (default: outputs/tracked.mp4).",
    )
    track_parser.add_argument(
        "-c",
        "--classes",
        nargs="*",
        default=None,
        help="COCO class names or IDs to track (e.g. --classes person car).",
    )
    track_parser.add_argument(
        "-t",
        "--tracker",
        choices=SUPPORTED_TRACKERS,
        default="bytetrack",
        help="Tracking algorithm to use (default: bytetrack).",
    )
    track_parser.add_argument(
        "--model",
        default="yolo26n.pt",
        help="Ultralytics YOLO model name or weights path (default: yolo26n.pt).",
    )
    track_parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold (default: 0.25).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the object-tracker CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        print(f"object-tracker v{__version__} is installed and ready.")
        return

    if args.command == "classes":
        for item in list_coco_classes():
            print(f"{item['id']:>2}: {item['name']}")
        return

    if args.command == "track":
        config = TrackerConfig(
            model_name=args.model,
            tracker_type=args.tracker,
            confidence=args.conf,
        )
        service = ObjectTrackerService(config=config)
        result = service.track_video(
            input_path=args.input,
            output_path=args.output,
            selected_classes=args.classes,
        )
        print(
            f"Done! Saved {result.output_video_path} "
            f"({result.processed_frames} frames, {result.unique_track_count} unique tracks, "
            f"counts={result.counts_by_class})."
        )


if __name__ == "__main__":
    main()
