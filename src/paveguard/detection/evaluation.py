"""Shared evaluation helpers for the PaveGuard YOLO detector.

Kept separate from :mod:`paveguard.detection.predict` (inference) so the
training script and the standalone evaluation script report **identical**
metrics from one implementation — no second, divergent copy of the
scoring logic.

Every function here is read-only with respect to the dataset: it scores a
set of weights against a split and returns numbers. Nothing tunes
thresholds, nothing rewrites labels, nothing is interpolated or
estimated — a missing split raises rather than being silently skipped.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .predict import default_device

#: Splits scored by default: in-country validation, in-country test and
#: the held-out country (Czech) — the same partitions as the classifier.
DEFAULT_SPLITS: tuple[str, ...] = ("val", "test", "held_out")

WARMUP_RUNS = 5
TIMED_RUNS = 30


def per_class_metrics(metrics: Any) -> dict[str, dict[str, float]]:
    """Extract per-class precision / recall / F1 from an ultralytics Metrics.

    Returns ``{class_name: {precision, recall, f1}}``. Classes the
    validator scored as absent are reported as 0.0 rather than omitted, so
    a missing class is visible instead of silently dropping out of the
    table.
    """
    box = getattr(metrics, "box", None)
    names = getattr(metrics, "names", None) or {}
    arrays: dict[str, list[float]] = {}
    for attribute in ("p", "r", "f1"):
        value = getattr(box, attribute, None)
        if isinstance(value, (list, np.ndarray)):
            arrays[attribute] = [float(v) for v in value]

    count = len(arrays.get("r", []))
    if not count:
        # No class scored (e.g. no ground-truth boxes in the split).
        return {
            str(name): {"precision": 0.0, "recall": 0.0, "f1": 0.0}
            for name in names.values()
        }

    out: dict[str, dict[str, float]] = {}
    for index in range(count):
        class_name = str(names.get(index, index))
        out[class_name] = {
            "precision": arrays.get("p", [0.0] * count)[index],
            "recall": arrays.get("r", [0.0] * count)[index],
            "f1": arrays.get("f1", [0.0] * count)[index],
        }
    return out


def measure_inference_ms(
    model: Any,
    image: Any,
    imgsz: int,
    *,
    runs: int = TIMED_RUNS,
    warmup: int = WARMUP_RUNS,
) -> float:
    """Warm single-image inference latency in milliseconds on this host.

    *image* is an in-memory BGR array (what the app passes), so the
    measurement excludes disk I/O and reflects model cost only. Warmup
    runs are discarded so cuDNN autotuning and tracing are not billed to
    the measurement. This is a host measurement, not a benchmark of any
    other machine.
    """
    for _ in range(warmup):
        model.predict(image, imgsz=imgsz, verbose=False)
    start = time.perf_counter()
    for _ in range(runs):
        model.predict(image, imgsz=imgsz, verbose=False)
    return (time.perf_counter() - start) / max(1, runs) * 1000.0


def count_split_images(data_yaml: Path, split: str) -> int:
    """Count the images actually present in one split directory.

    Used instead of the validator's internal counters (which report
    targets, not images) so every summary records a real, checkable
    image count.
    """
    root = Path(data_yaml).resolve().parent
    for candidate in (root / split / "images", Path(split)):
        if candidate.is_dir():
            return sum(
                1
                for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp")
                for _ in candidate.glob(pattern)
            )
    return 0


def evaluate_weights(
    weights: Path,
    data_yaml: Path,
    *,
    imgsz: int = 640,
    batch: int = 16,
    splits: Iterable[str] = DEFAULT_SPLITS,
    plots: bool = True,
    speed_runs: int = TIMED_RUNS,
    project: Path | None = None,
) -> dict[str, Any]:
    """Score one set of weights on every requested split.

    Returns a JSON-serialisable record with mAP50, mAP50-95, mean
    precision/recall, per-class precision/recall/F1, the real image count
    per split, model size and warm single-image inference latency.

    *project*, when given, receives the confusion-matrix / PR-curve PNGs
    (one subdirectory per split) instead of scattering them under
    ``runs/detect/``.

    Raises ``FileNotFoundError`` if the weights or data YAML are missing,
    and lets ultralytics raise if a split is absent — a silent skip would
    turn "not evaluated" into a misleading "no data".
    """
    import cv2
    from ultralytics import YOLO

    weights = Path(weights)
    data_yaml = Path(data_yaml)
    if not weights.is_file():
        raise FileNotFoundError(f"Detector weights not found: {weights}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    model = YOLO(str(weights))
    device = default_device()

    results: dict[str, Any] = {
        "model": weights.stem,
        "weights": str(weights),
        "weights_mb": round(weights.stat().st_size / (1024 * 1024), 3),
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "timing_basis": (
            "in-memory BGR array, warm, excludes disk I/O; host measurement"
        ),
        "splits": {},
    }

    for split in splits:
        metrics = model.val(
            data=str(data_yaml),
            split=split,
            imgsz=imgsz,
            batch=max(1, batch),
            device=device,
            workers=2,
            plots=plots,
            verbose=False,
            **(
                {"project": str(Path(project).resolve()), "name": f"eval_{split}"}
                if project
                else {}
            ),
        )
        results["splits"][split] = {
            "images": count_split_images(data_yaml, split),
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "precision_mean": float(metrics.box.mp),
            "recall_mean": float(metrics.box.mr),
            "per_class": per_class_metrics(metrics),
            "results_dict": {
                key: float(value)
                for key, value in metrics.results_dict.items()
                if isinstance(value, (int, float))
            },
        }

    probe = _probe_image(data_yaml, splits)
    if probe is not None:
        image = cv2.imread(str(probe), cv2.IMREAD_COLOR)
    else:
        image = None
    results["single_image_inference_ms"] = (
        round(measure_inference_ms(model, image, imgsz, runs=speed_runs), 2)
        if image is not None
        else None
    )
    results["inference_probe"] = str(probe) if probe else None
    return results


def _probe_image(data_yaml: Path, splits: Iterable[str]) -> Path | None:
    """Pick a real image from the first available split for timing."""
    root = Path(data_yaml).resolve().parent
    for split in splits:
        # data.yaml stores split dirs as "<split>/images" under its own dir,
        # except held_out which may be absolute — both resolve here.
        candidate_dir = root / split / "images"
        if candidate_dir.is_dir():
            images = sorted(candidate_dir.glob("*.jpg"))
            if images:
                return images[0]
    return None
