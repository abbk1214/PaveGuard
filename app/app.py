"""PaveGuard Gradio demo: image-level road-damage class screening.

The demo is an educational prototype. It reports **which of the four
supported RDD2022 damage classes are present in an uploaded photograph**,
the four independent probabilities, a short summary and measured inference
time. It does **not** draw bounding boxes, estimate severity or repair cost,
or make any road-safety, legal or professional determination.

Run from the repository root after exporting the selected model::

    python app/app.py

The selected model and metadata are read from ``models/``
(``model.keras``, ``model_metadata.json``, ``thresholds.json``).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.data import CLASSES, IMAGE_SIZE  # noqa: E402
from paveguard.classification.labels import CLASS_NAMES  # noqa: E402
from paveguard.classification.predict import (  # noqa: E402
    load_saved_model,
    preprocess_image_bytes,
    predict_array,
)

MODELS_DIR = REPO_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.keras"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

_BUNDLE: tuple[Any, dict[str, float], dict[str, Any]] | None = None

DISCLAIMER = (
    "**Demo limitations:** this prototype reports only image-level presence "
    "of the four supported RDD2022 classes. It does not locate damage, "
    "estimate severity or cost, verify road safety, or provide legal, "
    "insurance or engineering advice. A prediction can be wrong — always "
    "inspect the road. PaveGuard is an independent student project and is "
    "not affiliated with any government agency."
)


def load_bundle(
    model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH
) -> tuple[Any, dict[str, float], dict[str, Any]]:
    """Load the selected model, thresholds and metadata once."""
    global _BUNDLE
    if _BUNDLE is None:
        if not model_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                "Selected model not found. Run scripts/export_selected_model.py "
                "after training before starting the demo."
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        thresholds = {
            name: float(metadata["thresholds"][name]) for name in CLASSES
        }
        model = load_saved_model(model_path)
        _BUNDLE = (model, thresholds, metadata)
    return _BUNDLE


def analyze_image(image_path: str | None) -> str:
    """Validate one uploaded image, run inference and format the report."""
    if not image_path:
        return "**No image supplied.** Upload a road photograph (JPG or PNG) and try again."
    path = Path(image_path)
    if not path.is_file():
        return "**Invalid input:** the uploaded file could not be read as an image."
    try:
        payload = path.read_bytes()
    except OSError:
        return "**Invalid input:** the uploaded file could not be read."
    if not payload:
        return "**Invalid input:** the uploaded file is empty."
    if len(payload) > 20 * 1024 * 1024:
        return "**Invalid input:** file is larger than 20 MB."
    try:
        model, thresholds, metadata = load_bundle()
        start = time.perf_counter()
        batch = preprocess_image_bytes(payload, image_size=IMAGE_SIZE)
        result = predict_array(model, batch, thresholds)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    except ValueError:
        return "**Invalid input:** this file is not a readable image. Upload a JPG, PNG or WebP photograph."
    except Exception as error:  # pragma: no cover - shown to the user
        return f"**Could not analyse the image:** {type(error).__name__}: {error}"

    predicted = result["predicted_classes"]
    if predicted:
        summary = (
            f"**Screening summary:** above the validation-tuned thresholds, "
            f"the model flags {len(predicted)} of 4 supported classes — "
            + ", ".join(
                f"`{name}` ({CLASS_NAMES[name]})" for name in predicted
            )
            + "."
        )
    else:
        summary = (
            "**Screening summary:** no supported damage class is above its "
            "validation-tuned threshold. This does not guarantee that the "
            "road is undamaged."
        )

    rows = [
        "| Class | Supported type | Probability | Threshold | Above threshold? |",
        "| --- | --- | ---: | ---: | :---: |",
    ]
    for name in CLASSES:
        probability = result["probabilities"][name]
        threshold = thresholds[name]
        rows.append(
            f"| {name} | {CLASS_NAMES[name]} | {probability:.3f} | "
            f"{threshold:.2f} | {'Yes' if probability >= threshold else 'No'} |"
        )

    details = [
        summary,
        "",
        "\n".join(rows),
        "",
        f"**Measured inference time:** {elapsed_ms:.1f} ms on the host CPU "
        "(resize + forward pass, batch size 1; this machine, not a benchmark on your device).",
        f"**Model used:** `{metadata.get('architecture', 'unknown')}` "
        f"(seed {metadata.get('seed', 'unknown')}, image size {IMAGE_SIZE}×{IMAGE_SIZE}).",
        "",
        "**Interpretation:** probabilities are independent sigmoid outputs, "
        "not a single multi-class certainty. A low threshold may produce "
        "false positives; a high one may miss damage. See the model card in "
        "`models/model-card.md`.",
        "",
        DISCLAIMER,
    ]
    return "\n".join(details)


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks interface."""
    load_bundle()
    with gr.Blocks(title="PaveGuard — Road Damage Analysis") as demo:
        gr.Markdown(
            "# PaveGuard — Road Damage Analysis\n"
            "Upload a road photograph to screen for the four supported RDD2022 "
            "damage classes: **D00 longitudinal crack**, **D10 transverse crack**, "
            "**D20 alligator crack** and **D40 pothole**. This is an image-level "
            "screening prototype, not a bounding-box detector or a road-safety assessment."
        )
        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="filepath",
                    label="Road photograph (JPG / PNG / WebP)",
                    height=300,
                )
                analyze_button = gr.Button("Analyze Road", variant="primary")
                clear_button = gr.Button("Clear")
            with gr.Column(scale=1):
                output = gr.Markdown(
                    "Upload an image and select **Analyze Road** to see the "
                    "predicted classes, independent probabilities and inference time."
                )
        analyze_button.click(analyze_image, inputs=image_input, outputs=output)
        clear_button.click(
            lambda: (None, "Upload an image and select **Analyze Road** to see the "
                      "predicted classes, independent probabilities and inference time."),
            inputs=None,
            outputs=[image_input, output],
        )
        gr.Markdown(DISCLAIMER)
    return demo


if __name__ == "__main__":
    build_demo().launch()
