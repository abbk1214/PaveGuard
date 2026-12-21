"""PaveGuard Gradio demo: image-level road-damage class screening.

The demo is an educational prototype. It reports **which of the four
supported RDD2022 damage classes are present in an uploaded photograph**,
the four independent probabilities against their validation-tuned
thresholds, a short summary and measured inference time. It does **not**
draw bounding boxes, estimate severity or repair cost, or make any
road-safety, legal or professional determination.

Run from the repository root after exporting the selected model::

    python app/app.py

The selected model and metadata are read from ``models/``
(``model.keras``, ``model_metadata.json``, ``thresholds.json``) once at
startup and cached; the sample gallery ground truth comes from the
committed RDD2022 sample manifest and the saved failure-case records.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image as PILImage

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.data import CLASSES, IMAGE_SIZE  # noqa: E402
from paveguard.classification.labels import CLASS_NAMES  # noqa: E402
from paveguard.classification.predict import (  # noqa: E402
    load_saved_model,
    preprocess_image_bytes,
    predict_array,
)

logger = logging.getLogger("paveguard.demo")

MODELS_DIR = REPO_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.keras"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
SAMPLES_DIR = REPO_ROOT / "data" / "samples" / "classification"
SAMPLE_MANIFEST = SAMPLES_DIR / "MANIFEST.json"
FAILURE_RECORD = (
    REPO_ROOT
    / "reports"
    / "experiments"
    / "runs"
    / "efficientnet_b0_seed20241208"
    / "failure_cases"
    / "failure_cases.json"
)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

_BUNDLE: tuple[Any, dict[str, float], dict[str, Any]] | None = None
_STARTUP_ERROR: str | None = None
_FIRST_INFERENCE_DONE = False

DISCLAIMER = (
    "**Limitations and disclaimer.** This prototype reports only image-level "
    "presence of the four supported RDD2022 classes. It does not locate "
    "damage, estimate severity or cost, verify road safety, or provide legal, "
    "insurance or engineering advice. An all-zero result is not evidence that "
    "a road is clean or safe. A prediction can be wrong — always inspect the "
    "road. PaveGuard is an independent student research project and is not "
    "affiliated with any government agency."
)

ALL_ZERO_MESSAGE = (
    "**No target damage category was flagged by the model. This does not "
    "establish that road is clean or safe.**"
)

NO_GROUND_TRUTH = (
    "**Ground truth:** not available for user-uploaded images. Verified "
    "annotations exist only for the bundled dataset samples and gallery "
    "examples (from the official RDD2022 XML)."
)

# Difficult gallery examples: committed failure-case images whose labels
# come from the official RDD2022 annotations (never invented).
_DIFFICULT_EXAMPLES = {
    "images/04_United_States_003071.jpg": (
        "Test · multi-label D00+D10+D20 (difficult: one class missed)",
        "in-country test split",
    ),
    "images/00_India_009471.jpg": (
        "Test · negative (difficult: model false positives)",
        "in-country test split",
    ),
    "images/07_Czech_002942.jpg": (
        "Held-out Czech · all four classes (difficult: domain shift)",
        "held-out Czech split",
    ),
}


# ---------------------------------------------------------------------------
# Model bundle (loaded once)
# ---------------------------------------------------------------------------


def load_bundle(
    model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH
) -> tuple[Any, dict[str, float], dict[str, Any]]:
    """Load the selected model, thresholds and metadata once and cache them."""
    global _BUNDLE, _STARTUP_ERROR
    if _BUNDLE is None and _STARTUP_ERROR is None:
        try:
            if not model_path.is_file() or not metadata_path.is_file():
                raise FileNotFoundError(
                    "selected model files are missing from models/"
                )
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            thresholds = {
                name: float(metadata["thresholds"][name]) for name in CLASSES
            }
            model = load_saved_model(model_path)
            _BUNDLE = (model, thresholds, metadata)
            logger.info(
                "Loaded %s (%.3f MB) from %s",
                metadata.get("architecture", "model"),
                float(metadata.get("model_size_mb", 0.0)),
                model_path.name,
            )
        except Exception:
            logger.exception("Failed to load the model bundle from %s", model_path)
            _STARTUP_ERROR = (
                "The selected model could not be loaded. Ensure "
                "`models/model.keras`, `models/model_metadata.json` and "
                "`models/thresholds.json` exist and are intact, then run "
                "`python scripts/export_selected_model.py` to regenerate them. "
                "Technical details were written to the console."
            )
    if _BUNDLE is None:
        raise RuntimeError(
            _STARTUP_ERROR
            or "The model bundle is unavailable (see the console log)."
        )
    return _BUNDLE


# ---------------------------------------------------------------------------
# Sample gallery (committed assets + verified ground truth)
# ---------------------------------------------------------------------------


def load_gallery() -> list[dict[str, Any]]:
    """Build the curated gallery from committed samples and failure cases.

    Every ground-truth label is read from a committed annotation record
    (``MANIFEST.json`` or ``failure_cases.json``); nothing is invented.
    Missing files are skipped with a logged warning so the demo still runs.
    """
    items: list[dict[str, Any]] = []
    try:
        manifest = json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))
        for entry in manifest.get("samples", []):
            path = SAMPLES_DIR / entry["file"]
            if not path.is_file():
                logger.warning("Gallery sample missing, skipped: %s", path.name)
                continue
            labels = list(entry.get("labels", []))
            title = (
                "Negative · no target-class boxes"
                if not labels
                else " · ".join(
                    f"{name} {CLASS_NAMES[name]}" for name in labels
                )
            )
            items.append(
                {
                    "path": str(path),
                    "caption": f"Sample · {title}",
                    "labels": labels,
                    "source": (
                        "RDD2022 bundled sample — official XML annotation "
                        f"({entry.get('subset', 'unknown subset')})"
                    ),
                }
            )
    except Exception:
        logger.exception("Could not load the sample manifest; gallery empty")

    try:
        cases = json.loads(FAILURE_RECORD.read_text(encoding="utf-8"))
        by_image = {case["saved_image"]: case for case in cases}
        for relative, (caption, split) in _DIFFICULT_EXAMPLES.items():
            case = by_image.get(relative)
            if case is None:
                logger.warning("Gallery failure case not found: %s", relative)
                continue
            path = FAILURE_RECORD.parent / relative
            if not path.is_file():
                logger.warning("Gallery image missing, skipped: %s", relative)
                continue
            items.append(
                {
                    "path": str(path),
                    "caption": caption,
                    "labels": list(case.get("true_labels", [])),
                    "source": (
                        "RDD2022 official XML annotation — saved "
                        f"failure-case image, {split}"
                    ),
                }
            )
    except Exception:
        logger.exception("Could not load failure-case gallery entries")
    return items


# ---------------------------------------------------------------------------
# Pure formatting helpers (unit-testable without a model)
# ---------------------------------------------------------------------------


def probability_bars_html(
    probabilities: dict[str, float], thresholds: dict[str, float]
) -> str:
    """Render the four-class probability bars with threshold markers.

    Colour is never the only signal: every row carries a text status
    (``above threshold`` / ``below threshold``).
    """
    rows: list[str] = []
    for name in CLASSES:
        probability = float(probabilities[name])
        threshold = float(thresholds[name])
        flagged = probability >= threshold
        fill = "#253c35" if flagged else "#a5b3a0"
        status = "above threshold" if flagged else "below threshold"
        badge_style = (
            "background:#253c35;color:#ffffff;"
            if flagged
            else "background:#dcd7cd;color:#292e2c;"
        )
        rows.append(
            "<div class='pg-row'>"
            f"<div class='pg-label'><strong>{name}</strong> · {CLASS_NAMES[name]}</div>"
            "<div class='pg-track'>"
            f"<div class='pg-fill' style='width:{probability * 100:.1f}%;background:{fill};'></div>"
            f"<div class='pg-threshold' style='left:{threshold * 100:.1f}%;'></div>"
            "</div>"
            "<div class='pg-values'>"
            f"<span class='pg-prob'>p = {probability:.3f}</span>"
            f"<span class='pg-thr'>threshold {threshold:.2f}</span>"
            f"<span class='pg-badge' style='{badge_style}'>{status}</span>"
            "</div>"
            "</div>"
        )
    return (
        "<div class='pg-bars'>"
        "<div class='pg-legend'>bar = raw model probability · "
        "dashed marker = validation-tuned threshold</div>"
        + "".join(rows)
        + "</div>"
    )


def format_outputs(
    result: dict[str, Any],
    elapsed_ms: float,
    metadata: dict[str, Any],
    ground_truth: dict[str, Any] | None,
    *,
    first_call: bool = False,
) -> tuple[str, str, str, str]:
    """Format one inference into (summary, bars, ground truth, info) HTML/MD."""
    predicted = list(result["predicted_classes"])
    probabilities = {name: float(result["probabilities"][name]) for name in CLASSES}
    thresholds = {name: float(result["thresholds"][name]) for name in CLASSES}

    if predicted:
        summary = (
            "**Model prediction:** above the validation-tuned thresholds, the "
            f"model flags {len(predicted)} of 4 supported classes — "
            + ", ".join(
                f"**{name}** ({CLASS_NAMES[name]})" for name in predicted
            )
            + ". All four classes are shown below, including those not flagged."
        )
    else:
        summary = ALL_ZERO_MESSAGE

    bars = probability_bars_html(probabilities, thresholds)

    if ground_truth is None:
        truth = NO_GROUND_TRUTH
    else:
        labels = list(ground_truth.get("labels", []))
        if labels:
            truth_list = ", ".join(
                f"**{name}** ({CLASS_NAMES[name]})" for name in labels
            )
        else:
            truth_list = "**none** (no target-class boxes in the annotation)"
        agreement = (
            "match"
            if set(labels) == set(predicted)
            else "mismatch"
        )
        truth = (
            f"**Ground truth (verified):** {truth_list} — "
            f"{ground_truth.get('source', 'official RDD2022 annotation')}. "
            f"**Model prediction:** "
            + (
                ", ".join(
                    f"{name} ({CLASS_NAMES[name]})" for name in predicted
                )
                if predicted
                else "no class flagged"
            )
            + f". Agreement with the annotation: **{agreement}**. "
            "Ground truth and model output are recorded separately — the "
            "annotation is fact; the prediction is the model's opinion."
        )

    latency_note = (
        "first call includes one-off TensorFlow tracing, so it is slower "
        "than subsequent calls"
        if first_call
        else "resize + forward pass, batch size 1"
    )
    info = (
        f"**Measured inference time:** {elapsed_ms:.1f} ms on the host CPU "
        f"({latency_note}; this machine, not a benchmark of your device). "
        f"**Model:** `{metadata.get('architecture', 'unknown')}` "
        f"TensorFlow/Keras Sequential, seed {metadata.get('seed', 'unknown')}, "
        f"input {IMAGE_SIZE}x{IMAGE_SIZE}. "
        "**Interpretation:** probabilities are four independent sigmoid "
        "outputs, not one multi-class certainty; thresholds were tuned on "
        "validation data and frozen before test evaluation."
    )
    return summary, bars, truth, info


def model_info_markdown(metadata: dict[str, Any]) -> str:
    """Static model/dataset information panel built from committed metadata."""
    params = metadata.get("parameters", {})
    thresholds = metadata.get("thresholds", {})
    dataset = metadata.get("dataset", {})
    threshold_rows = "\n".join(
        f"| {name} | {CLASS_NAMES[name]} | {float(thresholds[name]):.2f} |"
        for name in CLASSES
    )
    return (
        "| Field | Value |\n| --- | --- |\n"
        f"| Model | `{metadata.get('model_file', 'models/model.keras')}` "
        f"({float(metadata.get('model_size_mb', 0.0)):.3f} MB, "
        f"SHA-256 recorded in `models/model_metadata.json`) |\n"
        f"| Architecture | `{metadata.get('architecture', 'unknown')}` — "
        f"TensorFlow {metadata.get('tensorflow_version', '?')} / Keras "
        f"{metadata.get('keras_version', '?')} `Sequential` |\n"
        f"| Parameters | {int(params.get('total_parameters', 0)):,} total "
        f"({int(params.get('trainable_parameters', 0)):,} trainable) |\n"
        f"| Input | {IMAGE_SIZE}x{IMAGE_SIZE} RGB, float32 in [0, 255] "
        "(the original training preprocessing) |\n"
        f"| Seed / selected run | {metadata.get('seed', '?')} / "
        f"`{metadata.get('selected_run', '?')}` |\n"
        f"| Reference latency | {float(metadata.get('inference_latency_ms_batch_1', 0.0)):.1f} "
        "ms batch-1 CPU (recorded during evaluation) |\n"
        f"| Dataset | {dataset.get('name', 'RDD2022')} · DOI "
        f"{dataset.get('doi', '?')} · {dataset.get('licence', '?')} |\n"
        "\n**Validation-tuned thresholds** "
        f"({metadata.get('threshold_source', 'frozen before test evaluation')}):\n\n"
        "| Class | Damage type | Threshold |\n| --- | --- | ---: |\n"
        f"{threshold_rows}\n"
        "\n**Frozen evaluation results (research record, not live app "
        "performance):** in-country test macro-F1 "
        f"{float(metadata.get('in_country_test_macro_f1', 0.0)):.3f}; "
        "held-out Czech macro-F1 "
        f"{float(metadata.get('held_out_macro_f1', 0.0)):.3f}. No candidate "
        "met the accuracy (R1) or cross-country (R3) requirements; this "
        "model was selected by the pre-registered fallback rule with "
        "shortfalls reported."
    )


# ---------------------------------------------------------------------------
# Inference entry point
# ---------------------------------------------------------------------------


def analyze_image(
    image_path: str | None, ground_truth: dict[str, Any] | None
) -> tuple[str, str, str, str]:
    """Validate one uploaded image, run real inference and format the report."""
    if not image_path:
        message = (
            "**No image supplied.** Upload a road photograph (JPG or PNG) "
            "or pick a gallery example, then select **Analyze Road**."
        )
        return message, "", NO_GROUND_TRUTH, ""
    path = Path(image_path)
    if not path.is_file():
        return (
            "**Invalid input:** the uploaded file could not be read as an image.",
            "",
            NO_GROUND_TRUTH,
            "",
        )
    try:
        payload = path.read_bytes()
    except OSError as error:
        logger.warning("Could not read upload %s: %s", path.name, error)
        return (
            "**Invalid input:** the uploaded file could not be read.",
            "",
            NO_GROUND_TRUTH,
            "",
        )
    if not payload:
        return (
            "**Invalid input:** the uploaded file is empty.",
            "",
            NO_GROUND_TRUTH,
            "",
        )
    if len(payload) > MAX_UPLOAD_BYTES:
        return (
            f"**Invalid input:** file is larger than "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            "",
            NO_GROUND_TRUTH,
            "",
        )

    try:
        model, thresholds, metadata = load_bundle()
    except RuntimeError as error:
        return (f"**Demo unavailable:** {error}", "", NO_GROUND_TRUTH, "")

    global _FIRST_INFERENCE_DONE
    first_call = not _FIRST_INFERENCE_DONE
    start = time.perf_counter()
    try:
        batch = preprocess_image_bytes(payload, image_size=IMAGE_SIZE)
        result = predict_array(model, batch, thresholds)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _FIRST_INFERENCE_DONE = True
    except ValueError as error:
        logger.warning("Decode failed for %s: %s", path.name, error)
        return (
            "**Invalid input:** this file is not a readable image. "
            "Upload a JPG, PNG or WebP photograph.",
            "",
            NO_GROUND_TRUTH,
            "",
        )
    except Exception as error:
        logger.exception("Inference failed for %s", path.name)
        return (
            "**Could not analyse the image:** the model failed while "
            f"processing this file ({type(error).__name__}). Technical "
            "details were written to the console running the app.",
            "",
            NO_GROUND_TRUTH,
            "",
        )

    return format_outputs(
        result, elapsed_ms, metadata, ground_truth, first_call=first_call
    )


def on_upload(file_path: str | None) -> tuple[Any, ...]:
    """Validate an upload, set the preview and reset stale results.

    Uses ``gr.File`` so invalid files reach *our* validation instead of
    failing inside Gradio's image preprocessing. Returns values for
    (image_path_state, preview_image, selection_status, ground_truth_state,
    summary, probability bars, ground truth, info).
    """
    reset = ("", "", "", "")
    if not file_path:
        return None, None, _PLACEHOLDER, None, *reset
    path = Path(file_path)
    try:
        size = path.stat().st_size if path.is_file() else -1
    except OSError:
        size = -1
    if size <= 0:
        message = "**Invalid input:** the uploaded file is empty."
    elif size > MAX_UPLOAD_BYTES:
        message = (
            f"**Invalid input:** file is larger than "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    else:
        try:
            with PILImage.open(path) as probe:
                probe.verify()
            message = None
        except Exception:
            logger.warning("Rejected unreadable upload: %s", path.name)
            message = (
                "**Invalid input:** this file is not a readable image. "
                "Upload a JPG, PNG or WebP photograph."
            )
    if message:
        return None, None, message, None, *reset
    status = (
        f"**Ready to analyze:** `{path.name}` — select **Analyze Road**. "
        "Ground truth is shown only for gallery examples."
    )
    return str(path), str(path), status, None, *reset


def on_gallery_select(
    evt: gr.SelectData, gallery: list[dict[str, Any]]
) -> tuple[Any, ...]:
    """Load a gallery example into the preview with its ground truth."""
    index = int(evt.index)
    if index < 0 or index >= len(gallery):
        return None, None, None, "", "", "", "", ""
    item = gallery[index]
    truth = {"labels": item["labels"], "source": item["source"]}
    status = (
        f"**Gallery example loaded:** {item['caption']}. Ground truth "
        "is shown with the results after you select **Analyze Road**."
    )
    return item["path"], item["path"], truth, status, "", "", "", ""


def clear_all() -> tuple[Any, ...]:
    """Reset input, preview, ground truth and every result panel."""
    return (
        None,  # file_input
        None,  # image path state
        None,  # preview
        None,  # ground truth state
        "Upload an image or pick a gallery example, then select "
        "**Analyze Road**.",
        "",
        "",
        "",
        "",
    )


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

_CSS = """
.pg-bars { display:flex; flex-direction:column; gap:10px; }
.pg-legend { font-size:12.5px; color:#565f5a; }
.pg-row { display:flex; flex-direction:column; gap:4px;
          padding:8px 10px; border:1px solid #dcd7cd; border-radius:6px;
          background:#faf8f3; }
.pg-label { font-size:13.5px; color:#292e2c; }
.pg-track { position:relative; height:14px; border-radius:4px;
            background:#eae6dd; overflow:visible; }
.pg-fill { height:100%; border-radius:4px; }
.pg-threshold { position:absolute; top:-3px; bottom:-3px; width:0;
                border-left:2px dashed #a88965; }
.pg-values { display:flex; flex-wrap:wrap; gap:10px; align-items:center;
             font-size:12.5px; color:#292e2c; }
.pg-prob { font-weight:600; }
.pg-thr { color:#565f5a; }
.pg-badge { padding:1px 8px; border-radius:10px; font-size:11.5px; }
.pg-error { border-left:4px solid #a88965; padding:6px 10px;
            background:#faf8f3; }
"""

_PLACEHOLDER = (
    "Upload a road photograph or pick a gallery example, then select "
    "**Analyze Road** to see the four-class probabilities, threshold "
    "decisions and measured inference time."
)


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks interface."""
    bundle_error: str | None = None
    metadata: dict[str, Any] = {}
    gallery: list[dict[str, Any]] = []
    try:
        _, _, metadata = load_bundle()
    except RuntimeError as error:
        bundle_error = str(error)
    gallery = load_gallery()

    with gr.Blocks(
        title="PaveGuard — Road Damage Classification Demo",
        css=_CSS,
        analytics_enabled=False,  # local demo: no phone-home telemetry
    ) as demo:
        gr.Markdown(
            "# PaveGuard — Road Damage Classification\n"
            "**AI-Based Road Damage Classification Using Deep Learning** · "
            "TensorFlow/Keras `Sequential` (EfficientNetB0) · RDD2022 · "
            "image-level multi-label classification"
        )
        gr.Markdown(
            "Upload a road photograph to screen for the four supported "
            "RDD2022 damage classes — **D00 longitudinal crack**, "
            "**D10 transverse crack**, **D20 alligator crack** and "
            "**D40 pothole**. The model outputs four independent "
            "probabilities; each is compared with its validation-tuned "
            "threshold. This is a research prototype: it does not draw "
            "bounding boxes, estimate severity or cost, or assess road "
            "safety."
        )

        if bundle_error:
            gr.Markdown(f"<div class='pg-error'>**Demo unavailable:** {bundle_error}</div>")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1 · Choose an image")
                with gr.Tabs():
                    with gr.Tab("Upload"):
                        file_input = gr.File(
                            label="Road photograph (JPG / PNG / WebP)",
                            type="filepath",
                        )
                    with gr.Tab("Sample gallery"):
                        gallery_display = gr.Gallery(
                            value=[
                                (item["path"], item["caption"])
                                for item in gallery
                            ],
                            label=(
                                "Curated RDD2022 examples — ground truth comes "
                                "from the official annotations"
                            ),
                            columns=4,
                            height=340,
                            object_fit="contain",
                            preview=False,
                        )
                preview_image = gr.Image(
                    type="filepath",
                    label="Selected image preview",
                    height=280,
                    interactive=False,
                )
                with gr.Row():
                    analyze_button = gr.Button(
                        "Analyze Road",
                        variant="primary",
                        interactive=bundle_error is None,
                    )
                    clear_button = gr.Button("Clear")
                selection_status = gr.Markdown(_PLACEHOLDER)
                image_path_state = gr.State(None)
                ground_truth_state = gr.State(None)

            with gr.Column(scale=1):
                gr.Markdown("### 2 · Results")
                summary_output = gr.Markdown("")
                probability_output = gr.HTML("")
                ground_truth_output = gr.Markdown("")
                info_output = gr.Markdown("")

        gr.Markdown("### Model information")
        gr.Markdown(
            model_info_markdown(metadata)
            if metadata
            else "_Model metadata unavailable._"
        )

        gr.Markdown("### Limitations and scope")
        gr.Markdown(DISCLAIMER)
        gr.Markdown(
            "**Scope statements:** image-level multi-label classification "
            "only — bounding boxes were used solely to derive image labels, "
            "not to localise damage. No GPS, severity estimation, "
            "repair-cost prediction or road-safety determination. No "
            "Pakistan-specific validation and no field deployment. The "
            "Gradio server runs locally only: uploads are processed in "
            "memory and are not stored or transmitted by this application. "
            "China_MotorBike imagery is about 10% of the corpus with no "
            "motorcycle-specific evaluation. An all-zero prediction means "
            "none of the four target categories was flagged — it does not "
            "mean the road is clean or safe."
        )

        file_input.change(
            on_upload,
            inputs=file_input,
            outputs=[
                image_path_state,
                preview_image,
                selection_status,
                ground_truth_state,
                summary_output,
                probability_output,
                ground_truth_output,
                info_output,
            ],
        )
        analyze_button.click(
            analyze_image,
            inputs=[image_path_state, ground_truth_state],
            outputs=[
                summary_output,
                probability_output,
                ground_truth_output,
                info_output,
            ],
        )
        if gallery:
            gallery_display.select(
                on_gallery_select,
                inputs=[gr.State(gallery)],
                outputs=[
                    image_path_state,
                    preview_image,
                    ground_truth_state,
                    selection_status,
                    summary_output,
                    probability_output,
                    ground_truth_output,
                    info_output,
                ],
            )
        clear_button.click(
            clear_all,
            inputs=None,
            outputs=[
                file_input,
                image_path_state,
                preview_image,
                ground_truth_state,
                selection_status,
                summary_output,
                probability_output,
                ground_truth_output,
                info_output,
            ],
        )
    return demo


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    build_demo().launch()
