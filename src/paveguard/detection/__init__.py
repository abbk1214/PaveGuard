"""PaveGuard object-detection package (Ultralytics YOLO).

Strictly separate from :mod:`paveguard.classification` — the image-level
classifier and this detector are different model families with different
output types (probabilities vs. boxes) and are never conflated.
"""

from .predict import (
    DEFAULT_CONF,
    DEFAULT_IOU,
    Detection,
    DetectionError,
    DetectionResult,
    annotated_jpeg,
    default_device,
    detect_bytes,
    detection_table,
    find_weights,
    load_detector,
    sha256_of,
)

__all__ = [
    "DEFAULT_CONF",
    "DEFAULT_IOU",
    "Detection",
    "DetectionError",
    "DetectionResult",
    "annotated_jpeg",
    "default_device",
    "detect_bytes",
    "detection_table",
    "find_weights",
    "load_detector",
    "sha256_of",
]
