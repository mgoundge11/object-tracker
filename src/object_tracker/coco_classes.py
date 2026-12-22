"""COCO 80-class registry and class selection helpers."""

from __future__ import annotations

from collections.abc import Sequence

COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}

_NAME_TO_ID: dict[str, int] = {name.lower(): idx for idx, name in COCO_CLASSES.items()}


def list_coco_classes() -> list[dict[str, int | str]]:
    """Return COCO classes formatted for API/UI dropdown consumption."""
    return [{"id": idx, "name": name} for idx, name in COCO_CLASSES.items()]


def resolve_class_ids(selected: Sequence[str | int] | None) -> list[int] | None:
    """Validate and convert selected class names or IDs to sorted unique COCO IDs.

    Returns ``None`` when ``selected`` is empty or ``None`` (track all classes).
    """
    if not selected:
        return None

    resolved: set[int] = set()
    for item in selected:
        if isinstance(item, int) and not isinstance(item, bool):
            if item not in COCO_CLASSES:
                raise ValueError(f"Unknown COCO class ID: {item}")
            resolved.add(item)
            continue

        text = str(item).strip().lower()
        if not text:
            continue
        if text.isdigit():
            idx = int(text)
            if idx not in COCO_CLASSES:
                raise ValueError(f"Unknown COCO class ID: {idx}")
            resolved.add(idx)
        elif text in _NAME_TO_ID:
            resolved.add(_NAME_TO_ID[text])
        else:
            raise ValueError(f"Unknown COCO class name: '{item}'")

    return sorted(resolved) if resolved else None
