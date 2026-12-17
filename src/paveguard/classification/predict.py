"""Single-image prediction API for the PaveGuard TensorFlow classifier.

This module is used by the notebook, the CLI and the optional Gradio demo.
It returns the classes present above the validation-tuned thresholds plus
probabilities for all four classes. It does **not** localise damage boxes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from .data import CLASSES, IMAGE_SIZE
from .labels import CLASS_NAMES

KERAS = tf.keras


def load_saved_model(model_path: Path) -> KERAS.Model:
    """Load a saved ``.keras`` Sequential model without recompiling it."""
    return KERAS.models.load_model(str(model_path), compile=False)


def load_thresholds(run_dir: Path) -> dict[str, float]:
    """Read validation-tuned thresholds from a run's ``run.json``."""
    info = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    return {name: float(info["thresholds"][name]) for name in CLASSES}


def preprocess_image_bytes(
    image_bytes: bytes, image_size: int = IMAGE_SIZE
) -> np.ndarray:
    """Decode arbitrary uploaded image bytes to a float32 RGB batch."""
    try:
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    except Exception as error:  # pragma: no cover - invalid input guard
        raise ValueError(f"Could not decode image: {error}") from error
    image = tf.image.resize(image, (image_size, image_size), method="bilinear")
    array = tf.cast(image, tf.float32).numpy()
    return np.expand_dims(array, axis=0)


def predict_array(
    model: KERAS.Model,
    image_batch: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Run one preprocessed batch through the model and format predictions."""
    probabilities = np.asarray(model(image_batch, training=False)).reshape(-1)
    probability_map = {
        name: float(probabilities[index]) for index, name in enumerate(CLASSES)
    }
    predicted = [
        name for name in CLASSES if probability_map[name] >= thresholds[name]
    ]
    return {
        "predicted_classes": predicted,
        "predicted_names": [CLASS_NAMES[name] for name in predicted],
        "probabilities": {name: round(value, 4) for name, value in probability_map.items()},
        "thresholds": {name: float(thresholds[name]) for name in CLASSES},
        "summary": (
            f"{len(predicted)} of 4 supported damage classes above threshold"
            if predicted
            else "No supported damage class above the calibrated threshold"
        ),
    }


def predict_image(
    model: KERAS.Model,
    image_path: Path,
    thresholds: dict[str, float],
    *,
    image_size: int = IMAGE_SIZE,
) -> dict[str, Any]:
    """Predict one image file on disk."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    payload = path.read_bytes()
    batch = preprocess_image_bytes(payload, image_size=image_size)
    return predict_array(model, batch, thresholds)
