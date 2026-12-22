"""Unit tests for COCO class registry and validation."""

import pytest

from object_tracker.coco_classes import COCO_CLASSES, list_coco_classes, resolve_class_ids


def test_coco_has_80_classes() -> None:
    assert len(COCO_CLASSES) == 80
    assert len(list_coco_classes()) == 80


def test_resolve_class_ids_names_and_ids() -> None:
    assert resolve_class_ids(["person", "Car", "2", 0]) == [0, 2]


def test_resolve_class_ids_empty_returns_none() -> None:
    assert resolve_class_ids(None) is None
    assert resolve_class_ids([]) is None


def test_resolve_class_ids_invalid_raises() -> None:
    with pytest.raises(ValueError, match="Unknown COCO class name"):
        resolve_class_ids(["spaceship"])

    with pytest.raises(ValueError, match="Unknown COCO class ID"):
        resolve_class_ids([999])
