"""Ultralytics YOLO detection pipeline for PaveGuard (separate from the classifier).

Honesty rules (mirrors the field layer):

* This module performs **object detection** — localised boxes with class
  names and confidence scores. It is never described as image-level
  classification, and the classifier is never described as detection.
* Nothing is fabricated: a result contains exactly the boxes the detector
  emitted above the chosen confidence threshold; an empty list means "no
  detection above threshold", never "road is clear".
* Weights are loaded from disk only (``models/yolo/*.pt``); if no trained
  weights exist the UI reports the detector as unavailable instead of
  silently falling back to something else.

Inference uses the GPU when available (CUDA torch), otherwise the CPU.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

#: Default operating point — reported honestly alongside every result.
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.7
MAX_IMAGE_BYTES = 32 * 1024 * 1024
JPEG_QUALITY = 90


class DetectionError(ValueError):
    """Raised for missing weights, undecodable images or runtime failures."""


@dataclass(frozen=True)
class Detection:
    """One detected box in absolute pixel coordinates."""

    xyxy: tuple[float, float, float, float]
    class_id: int
    name: str
    confidence: float


@dataclass
class DetectionResult:
    """Outcome of one detector call."""

    detections: list[Detection] = field(default_factory=list)
    width: int = 0
    height: int = 0
    model_name: str = ""
    conf_threshold: float = DEFAULT_CONF
    iou_threshold: float = DEFAULT_IOU
    elapsed_ms: float = 0.0
    annotated_bgr: np.ndarray | None = None

    @property
    def class_names(self) -> list[str]:
        return sorted({d.name for d in self.detections})

    @property
    def summary(self) -> str:
        if not self.detections:
            return (
                f"No detection above confidence {self.conf_threshold:g} — "
                "this is not evidence that the road is undamaged."
            )
        parts = ", ".join(
            f"{name} ×{sum(1 for d in self.detections if d.name == name)}"
            for name in self.class_names
        )
        return f"{len(self.detections)} detection(s): {parts}."


def find_weights(directory: Path) -> Path | None:
    """Return the preferred trained weights file, or ``None`` if absent.

    Preference order: ``best.pt`` (the trained detector), then any other
    ``*.pt`` in the directory. COCO-pretrained test weights are never
    picked up from outside this directory.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return None
    preferred = directory / "best.pt"
    if preferred.is_file():
        return preferred
    candidates = sorted(p for p in directory.glob("*.pt") if p.is_file())
    return candidates[0] if candidates else None


_detector_cache: dict[str, Any] = {}


def load_detector(weights: Path) -> Any:
    """Load (and cache) a YOLO model from *weights*."""
    from ultralytics import YOLO

    key = str(Path(weights).resolve())
    if key in _detector_cache:
        return _detector_cache[key]
    path = Path(weights)
    if not path.is_file():
        raise DetectionError(f"Detector weights not found: {path.name}")
    try:
        model = YOLO(str(path))
    except Exception as error:
        raise DetectionError(
            f"Could not load detector weights: {error}"
        ) from None
    _detector_cache[key] = model
    return model


def _decode(payload: bytes) -> np.ndarray:
    if not payload:
        raise DetectionError("The uploaded file is empty.")
    if len(payload) > MAX_IMAGE_BYTES:
        raise DetectionError("The image is larger than 32 MB.")
    array = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise DetectionError(
            "Could not decode this file as an image (supported: JPEG/PNG/"
            "WebP/BMP as decoded by OpenCV)."
        )
    return image


def default_device() -> str:
    """``"0"`` when CUDA is usable, otherwise ``"cpu"``.

    Public because the evaluation helpers need the same device choice as
    inference — a mismatch would report timings from a different device
    than the one the app actually uses.
    """
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch missing entirely
        return "cpu"


def detect_bytes(
    payload: bytes,
    weights: Path,
    *,
    conf: float = DEFAULT_CONF,
    iou: float = DEFAULT_IOU,
) -> DetectionResult:
    """Run the detector on raw image bytes and return boxes + annotation."""
    if not 0.0 < conf < 1.0:
        raise DetectionError("Confidence threshold must be between 0 and 1.")
    if not 0.0 < iou < 1.0:
        raise DetectionError("IoU threshold must be between 0 and 1.")
    image = _decode(payload)
    model = load_detector(weights)

    start = time.perf_counter()
    try:
        prediction = model.predict(
            source=image,
            conf=conf,
            iou=iou,
            device=default_device(),
            verbose=False,
        )[0]
    except Exception as error:
        raise DetectionError(f"Detection failed: {error}") from None
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    height, width = image.shape[:2]
    detections: list[Detection] = []
    boxes = getattr(prediction, "boxes", None)
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        names = prediction.names
        for box, score, class_id in zip(xyxy, confidences, class_ids):
            detections.append(
                Detection(
                    xyxy=tuple(float(v) for v in box),
                    class_id=int(class_id),
                    name=str(names.get(int(class_id), int(class_id))),
                    confidence=float(score),
                )
            )

    # Annotated copy for display (boxes + labels drawn by ultralytics).
    annotated = prediction.plot()
    return DetectionResult(
        detections=detections,
        width=width,
        height=height,
        model_name=Path(weights).name,
        conf_threshold=conf,
        iou_threshold=iou,
        elapsed_ms=elapsed_ms,
        annotated_bgr=annotated,
    )


def annotated_jpeg(result: DetectionResult, quality: int = JPEG_QUALITY) -> bytes:
    """Encode the annotated image as JPEG bytes for display/export."""
    if result.annotated_bgr is None:
        raise DetectionError("No annotated image available.")
    ok, buffer = cv2.imencode(
        ".jpg", result.annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not ok:
        raise DetectionError("Could not encode the annotated image.")
    return buffer.tobytes()


def detection_table(result: DetectionResult) -> list[list[Any]]:
    """Rows for a results table: [class, name, confidence, box]."""
    rows: list[list[Any]] = []
    for detection in sorted(
        result.detections, key=lambda d: -d.confidence
    ):
        x1, y1, x2, y2 = detection.xyxy
        rows.append(
            [
                detection.class_id,
                detection.name,
                round(detection.confidence, 4),
                f"({x1:.0f}, {y1:.0f}) – ({x2:.0f}, {y2:.0f})",
            ]
        )
    return rows


def sha256_of(payload: bytes) -> str:
    """Content hash — lets callers reuse cached analysis for the same file."""
    return hashlib.sha256(payload).hexdigest()
