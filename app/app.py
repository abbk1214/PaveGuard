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
import os
import re
import sys
import time
from datetime import datetime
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
from paveguard.field.export import rows_to_csv, rows_to_geojson  # noqa: E402
from paveguard.field.geo import (  # noqa: E402
    GPS_SOURCE_DEVICE,
    GPS_SOURCE_MANUAL,
    GeoError,
    parse_observed_at,
    validate_location,
)
from paveguard.field.store import (  # noqa: E402
    VERIFICATION_STATUSES,
    ObservationStore,
)
from paveguard.field.video import (  # noqa: E402
    VideoError,
    probe_video,
    sample_video,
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
    "**No damage class detected.** None of the four supported classes "
    "reached its validation-tuned threshold, so nothing is flagged. "
    "That is a statement about this model on this image only — a "
    "prediction can be wrong, so always inspect the road before "
    "drawing any conclusion about it."
)

#: A class whose probability sits within this distance *below* its
#: threshold makes an all-zero result "uncertain" rather than a clean
#: negative. Deliberately wide enough to catch near-misses (the baseline
#: error analysis shows many D20 misses land within 0.10 of threshold).
UNCERTAINTY_MARGIN = 0.10

UNCERTAIN_MESSAGE = (
    "**Uncertain — manual review recommended.** No class crossed its "
    "threshold, but {near} finished within {margin:g} of it, so this "
    "image is a near-miss rather than a confident negative. Treat it as "
    "unresolved and inspect the road manually."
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
    image_size: int = IMAGE_SIZE,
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
        # Nothing flagged: distinguish a confident negative from a
        # near-miss. Never claim the road is clear either way.
        near = [
            name
            for name in CLASSES
            if thresholds[name] - probabilities[name] <= UNCERTAINTY_MARGIN
        ]
        if near:
            summary = UNCERTAIN_MESSAGE.format(
                near=", ".join(
                    f"**{name}** ({CLASS_NAMES[name]})" for name in near
                ),
                margin=UNCERTAINTY_MARGIN,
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
        f"input {image_size}x{image_size}. "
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


def _validate_upload(image_path: str | None) -> tuple[bytes | None, str]:
    """Validate one uploaded file.

    Returns ``(payload, "")`` when the file is usable, otherwise
    ``(None, message)`` where *message* is a user-facing error. Shared by
    every analysis route so the classifier and the detector reject bad
    input identically (one validation path, one set of messages).
    """
    if not image_path:
        return None, (
            "**No image supplied.** Upload a road photograph (JPG or PNG) "
            "or pick a gallery example, then select **Analyze Road**."
        )
    path = Path(image_path)
    if not path.is_file():
        return None, (
            "**Invalid input:** the uploaded file could not be read as an image."
        )
    try:
        payload = path.read_bytes()
    except OSError as error:
        logger.warning("Could not read upload %s: %s", path.name, error)
        return None, "**Invalid input:** the uploaded file could not be read."
    if not payload:
        return None, "**Invalid input:** the uploaded file is empty."
    if len(payload) > MAX_UPLOAD_BYTES:
        return None, (
            f"**Invalid input:** file is larger than "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    return payload, ""


def _classify_payload(
    payload: bytes,
    source_name: str,
    ground_truth: dict[str, Any] | None,
    bundle: tuple[Any, dict[str, float], dict[str, Any]],
    *,
    image_size: int = IMAGE_SIZE,
) -> tuple[str, str, str, str]:
    """Run the image-level classifier on validated bytes and format it.

    ``bundle`` is ``(model, thresholds, metadata)`` — the baseline bundle
    for V1, the separately-versioned bundle for V2 — so both classifiers
    share exactly one inference and error-handling path.
    """
    model, thresholds, metadata = bundle

    global _FIRST_INFERENCE_DONE
    first_call = not _FIRST_INFERENCE_DONE
    start = time.perf_counter()
    try:
        batch = preprocess_image_bytes(payload, image_size=image_size)
        result = predict_array(model, batch, thresholds)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _FIRST_INFERENCE_DONE = True
    except ValueError as error:
        logger.warning("Decode failed for %s: %s", source_name, error)
        return (
            "**Invalid input:** this file is not a readable image. "
            "Upload a JPG, PNG or WebP photograph.",
            "",
            NO_GROUND_TRUTH,
            "",
        )
    except Exception as error:
        logger.exception("Inference failed for %s", source_name)
        return (
            "**Could not analyse the image:** the model failed while "
            f"processing this file ({type(error).__name__}). Technical "
            "details were written to the console running the app.",
            "",
            NO_GROUND_TRUTH,
            "",
        )

    return format_outputs(
        result,
        elapsed_ms,
        metadata,
        ground_truth,
        first_call=first_call,
        image_size=image_size,
    )


def analyze_image(
    image_path: str | None, ground_truth: dict[str, Any] | None
) -> tuple[str, str, str, str]:
    """Validate one uploaded image, run real inference and format the report."""
    payload, error = _validate_upload(image_path)
    if error:
        return error, "", NO_GROUND_TRUTH, ""

    try:
        bundle = load_bundle()
    except RuntimeError as error:
        return (f"**Demo unavailable:** {error}", "", NO_GROUND_TRUTH, "")

    return _classify_payload(
        payload, Path(image_path).name, ground_truth, bundle
    )


# ---------------------------------------------------------------------------
# Model registry — classifier and detector, selected explicitly
# ---------------------------------------------------------------------------

V2_DIR = MODELS_DIR / "v2"
V2_MODEL_PATH = V2_DIR / "model.keras"
V2_METADATA_PATH = V2_DIR / "model_metadata.json"
YOLO_DIR = MODELS_DIR / "yolo"

_KIND_LABEL = {
    "classifier": "image-level classification (one label set for the whole image)",
    "detector": "object detection (bounding boxes with class labels and confidence)",
}

_V2_BUNDLE: tuple[Any, dict[str, float], dict[str, Any]] | None = None
_V2_ERROR: str | None = None


def load_v2_bundle() -> tuple[Any, dict[str, float], dict[str, Any]]:
    """Load the separately-versioned V2 classifier, or raise.

    V2 lives in ``models/v2/`` and is completely independent of the
    baseline bundle in ``models/`` — if V2 was never exported the app
    reports it as unavailable instead of silently substituting V1.
    """
    global _V2_BUNDLE, _V2_ERROR
    if _V2_BUNDLE is None and _V2_ERROR is None:
        try:
            if not V2_MODEL_PATH.is_file() or not V2_METADATA_PATH.is_file():
                raise FileNotFoundError(
                    "models/v2/model.keras or models/v2/model_metadata.json "
                    "is missing"
                )
            metadata = json.loads(V2_METADATA_PATH.read_text(encoding="utf-8"))
            thresholds = {
                name: float(metadata["thresholds"][name]) for name in CLASSES
            }
            model = load_saved_model(V2_MODEL_PATH)
            _V2_BUNDLE = (model, thresholds, metadata)
            logger.info(
                "Loaded V2 classifier (%s px) from %s",
                metadata.get("image_size", "?"),
                V2_MODEL_PATH.name,
            )
        except Exception:
            logger.exception("Failed to load the V2 bundle from %s", V2_DIR)
            _V2_ERROR = (
                "The V2 classifier could not be loaded. Ensure "
                "`models/v2/model.keras` and `models/v2/model_metadata.json` "
                "exist and are intact. Technical details were written to "
                "the console."
            )
    if _V2_BUNDLE is None:
        raise RuntimeError(
            _V2_ERROR or "The V2 classifier bundle is unavailable."
        )
    return _V2_BUNDLE


def _v2_image_size(metadata: dict[str, Any]) -> int:
    """Input resolution recorded for the V2 run (never guessed at runtime)."""
    try:
        return int(metadata.get("image_size") or metadata["config"]["image_size"])
    except (KeyError, TypeError, ValueError):
        logger.warning("V2 metadata has no image_size; falling back to %s", IMAGE_SIZE)
        return IMAGE_SIZE


def model_registry() -> list[dict[str, Any]]:
    """Every analysis model this install can actually run.

    Availability is decided purely by artefacts on disk, so the UI never
    offers a model that would then fail. Each entry states its **kind** —
    ``classifier`` vs ``detector`` — because the two produce different
    outputs and must never be described as the same thing.
    """
    from paveguard.detection import find_weights

    yolo_weights = find_weights(YOLO_DIR)
    entries: list[dict[str, Any]] = [
        {
            "key": "classifier_v1",
            "kind": "classifier",
            "version": "baseline-v1",
            "label": (
                f"Image classifier · Baseline V1 "
                f"(EfficientNetB0, {IMAGE_SIZE} px)"
            ),
            "requires": (MODEL_PATH, METADATA_PATH),
            "weights": MODEL_PATH,
        },
        {
            "key": "classifier_v2",
            "kind": "classifier",
            "version": "v2",
            "label": "Image classifier · V2 (EfficientNetB0, improved training)",
            "requires": (V2_MODEL_PATH, V2_METADATA_PATH),
            "weights": V2_MODEL_PATH,
        },
        {
            "key": "yolo",
            "kind": "detector",
            "version": "yolo11",
            "label": "Object detector · YOLO11 (bounding boxes + confidence)",
            "requires": (yolo_weights,),
            "weights": yolo_weights,
        },
    ]
    for entry in entries:
        entry["available"] = bool(entry["weights"]) and all(
            path is not None and Path(path).is_file() for path in entry["requires"]
        )
        entry["detail"] = _KIND_LABEL[entry["kind"]]
    return entries


def available_models() -> list[dict[str, Any]]:
    """Registry entries whose artefacts exist — the choices actually offered."""
    return [entry for entry in model_registry() if entry["available"]]


def pending_models() -> list[dict[str, Any]]:
    """Registry entries whose artefacts are absent (honest 'not yet' list)."""
    return [entry for entry in model_registry() if not entry["available"]]


def model_choices() -> list[tuple[str, str]]:
    """``(label, value)`` pairs for the dropdown, kind spelled out in the label.

    Gradio reads a two-tuple as ``(label, value)`` — the value is what the
    handler receives, so it is the registry **key**.
    """
    return [
        (f"{entry['label']} — {entry['kind']}", entry["key"])
        for entry in available_models()
    ]


def _bundle_for(key: str) -> tuple[tuple[Any, dict[str, float], dict[str, Any]], int]:
    """Return ``(bundle, image_size)`` for a classifier key."""
    if key == "classifier_v2":
        bundle = load_v2_bundle()
        return bundle, _v2_image_size(bundle[2])
    return load_bundle(), IMAGE_SIZE


def _tick(progress: Any, value: float, desc: str) -> None:
    """Best-effort progress update — never let reporting break inference."""
    if progress is None:
        return
    try:
        progress(value, desc=desc)
    except Exception:  # pragma: no cover - only if Gradio internals change
        logger.debug("progress update failed", exc_info=True)


# ---------------------------------------------------------------------------
# Unified analysis entry point (model selected in the UI)
# ---------------------------------------------------------------------------

ANALYSIS_OUTPUTS = (
    "summary",
    "probability bars",
    "annotated image",
    "detections table",
    "detector note",
    "ground truth",
    "info",
)

#: Prefixes that mean "this run did not produce a result".
_ERROR_PREFIXES = (
    "**No image supplied.**",
    "**Invalid input:**",
    "**Could not analyse the image:**",
    "**Demo unavailable:**",
    "**Model unavailable:**",
    "Unknown model",
)


def _analysis_note(
    summary: str,
    annotated: Any,
    detections: list[list[Any]],
    entry: dict[str, Any] | None,
) -> str:
    """Explain which results panel applies — the explicit empty state.

    Every panel is always present in the layout, so each run has to say
    whether the detector output was *filled*, *legitimately empty*, or
    *not applicable to this model* rather than leaving a blank box.
    """
    if summary.startswith(_ERROR_PREFIXES):
        return ""
    if summary.startswith("**Object detection result:") or summary.startswith(
        "**No detection above"
    ):
        count = len(detections)
        if count == 0:
            return (
                "**No box drawn** — the detector found nothing above its "
                "confidence threshold, so there is nothing to annotate."
            )
        if annotated is not None:
            return (
                f"**{count} box(es)** drawn on the annotated image and "
                "listed above."
            )
        return (
            "**Annotation unavailable** — the boxes were detected but the "
            "annotated image could not be written to disk."
        )
    if entry is not None and entry.get("kind") == "detector":
        return ""
    return (
        "_Not applicable:_ the selected model is an **image classifier** "
        "and returns one label set for the whole image. Choose the "
        "**YOLO detector** to get bounding boxes, class labels and "
        "confidences."
    )


def analyze_selected(
    image_path: str | None,
    ground_truth: dict[str, Any] | None,
    model_key: str | None,
    progress: gr.Progress = gr.Progress(),
) -> tuple[str, str, Any, list[list[Any]], str, str, str]:
    """Run the chosen model and return every results panel in one call.

    Returns ``(summary, probability_bars, annotated_image, detections,
    detector_note, ground_truth, info)``. Panels that do not apply to the
    selected model are returned empty rather than filled with placeholder
    content: a detector produces no sigmoid probabilities, and a
    classifier produces no bounding boxes — ``detector_note`` says which
    of the two happened.
    """
    registry = {entry["key"]: entry for entry in model_registry()}
    entry = registry.get(model_key or "classifier_v1")
    summary, bars, annotated, detections, truth, info = _analyze_impl(
        image_path, ground_truth, model_key, progress
    )
    note = _analysis_note(summary, annotated, detections, entry)
    return summary, bars, annotated, detections, note, truth, info


def _analyze_impl(
    image_path: str | None,
    ground_truth: dict[str, Any] | None,
    model_key: str | None,
    progress: Any = None,
) -> tuple[str, str, Any, list[list[Any]], str, str]:
    """The actual model dispatch (see :func:`analyze_selected`)."""
    key = model_key or "classifier_v1"
    registry = {entry["key"]: entry for entry in model_registry()}
    entry = registry.get(key)

    payload, error = _validate_upload(image_path)
    if error:
        return error, "", None, [], NO_GROUND_TRUTH, ""
    source_name = Path(image_path).name

    if entry is None or not entry["available"]:
        names = ", ".join(
            f"**{m['label']}**" for m in pending_models()
        ) or "nothing"
        return (
            f"**Model unavailable:** `{key}` is not installed on this "
            f"machine. Models not yet available: {names}.",
            "",
            None,
            [],
            NO_GROUND_TRUTH,
            "",
        )

    _tick(progress, 0.1, f"Running {entry['kind']}…")
    if entry["kind"] == "detector":
        return _run_detector(
            payload, source_name, ground_truth, entry, progress
        )

    try:
        bundle, image_size = _bundle_for(key)
    except RuntimeError as failure:
        return (f"**Demo unavailable:** {failure}", "", None, [], NO_GROUND_TRUTH, "")

    summary, bars, truth, info = _classify_payload(
        payload, source_name, ground_truth, bundle, image_size=image_size
    )
    _tick(progress, 1.0, "Done")
    return summary, bars, None, [], truth, info


def _run_detector(
    payload: bytes,
    source_name: str,
    ground_truth: dict[str, Any] | None,
    entry: dict[str, Any],
    progress: Any = None,
) -> tuple[str, str, Any, list[list[Any]], str, str]:
    """Run the YOLO detector and format boxes, annotation and metadata."""
    from paveguard.detection import (
        DetectionError,
        annotated_jpeg,
        detect_bytes,
        detection_table,
    )

    _tick(progress, 0.3, "Detecting damage boxes…")
    try:
        result = detect_bytes(payload, Path(entry["weights"]))
    except DetectionError as failure:
        logger.warning("Detection rejected %s: %s", source_name, failure)
        return (
            f"**Could not analyse the image:** {failure}",
            "",
            None,
            [],
            NO_GROUND_TRUTH,
            "",
        )
    except Exception as error:  # unexpected: report, never guess
        logger.exception("Detection failed for %s", source_name)
        return (
            "**Could not analyse the image:** the detector failed while "
            f"processing this file ({type(error).__name__}). Technical "
            "details were written to the console running the app.",
            "",
            None,
            [],
            NO_GROUND_TRUTH,
            "",
        )
    _tick(progress, 0.8, "Rendering annotation…")

    try:
        annotated_path = _write_annotation(payload, result)
    except Exception:  # never let annotation ruin a valid detection
        logger.exception("Could not write the annotated image for %s", source_name)
        annotated_path = None
    rows = detection_table(result)

    if result.detections:
        summary = (
            "**Object detection result:** the detector localised "
            f"{len(result.detections)} box(es) — {result.summary} "
            "Boxes, class labels and confidence scores are drawn on the "
            "annotated image and listed below. This is **object "
            "detection**, not image-level classification."
        )
    else:
        summary = (
            f"**{result.summary}** The detector found nothing above its "
            "confidence threshold, so there is no box to draw. This is "
            "**object detection** — an empty result is not a statement "
            "about road condition, and it is not the same as an "
            "image-level classifier reporting no class."
        )

    truth = _detector_ground_truth(ground_truth)
    info = (
        f"**Measured inference time:** {result.elapsed_ms:.1f} ms on "
        f"device `{result.model_name}` (this host, not a benchmark of "
        "your device). "
        f"**Model:** `{result.model_name}` — Ultralytics YOLO object "
        "detector, weights loaded from `models/yolo/`. "
        f"**Operating point:** confidence ≥ {result.conf_threshold:g}, "
        f"IoU {result.iou_threshold:g}; both are reported with every "
        "result and were not tuned to make an image trigger. "
        f"**Input:** {result.width}×{result.height} px. "
        "**Output type:** bounding boxes with class names and confidence "
        "scores (localisation), separate from the image-level "
        "classifier's four probabilities."
    )
    _tick(progress, 1.0, "Done")
    return summary, "", annotated_path, rows, truth, info


def _write_annotation(payload: bytes, result: Any) -> str | None:
    """Persist the annotated JPEG where the app is allowed to serve it."""
    from paveguard.detection import DetectionError, annotated_jpeg, sha256_of

    try:
        data = annotated_jpeg(result)
    except DetectionError:
        return None
    directory = MODELS_DIR.parent / "data" / "paveguard" / "analysis"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"yolo_{sha256_of(payload)[:16]}.jpg"
        target.write_bytes(data)
        return str(target)
    except OSError:
        logger.warning("Could not write the annotated image", exc_info=True)
        return None


def _detector_ground_truth(ground_truth: dict[str, Any] | None) -> str:
    """Explain what ground truth means for a detector result."""
    if ground_truth is None:
        return (
            "**Ground truth:** not available for user-uploaded images. "
            "Verified annotations exist only for the bundled dataset "
            "samples and gallery examples (from the official RDD2022 XML)."
        )
    labels = list(ground_truth.get("labels", []))
    listing = (
        ", ".join(f"**{n}** ({CLASS_NAMES[n]})" for n in labels)
        if labels
        else "**none** (no target-class boxes in the annotation)"
    )
    return (
        f"**Ground truth (verified, image level):** {listing} — "
        f"{ground_truth.get('source', 'official RDD2022 annotation')}. "
        "These labels say *which classes are present in the image*; they "
        "are not box-by-box matches for the detector, and no box-level "
        "agreement is claimed here."
    )


def on_upload(file_path: str | None) -> tuple[Any, ...]:
    """Validate an upload, set the preview and reset stale results.

    Uses ``gr.File`` so invalid files reach *our* validation instead of
    failing inside Gradio's image preprocessing. Returns values for
    (image_path_state, preview_image, selection_status, ground_truth_state,
    summary, probability bars, detector note, annotated image, detections,
    ground truth, info).
    """
    # Reset order must match the wiring in build_demo().
    reset = ("", "", "", None, [], "", "")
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
    empty = ("", "", "", None, [], "", "")
    if index < 0 or index >= len(gallery):
        return None, None, None, "", *empty
    item = gallery[index]
    truth = {"labels": item["labels"], "source": item["source"]}
    status = (
        f"**Gallery example loaded:** {item['caption']}. Ground truth "
        "is shown with the results after you select **Analyze Road**."
    )
    return item["path"], item["path"], truth, status, *empty


def clear_all() -> tuple[Any, ...]:
    """Reset input, preview, ground truth and every result panel."""
    return (
        None,  # file_input
        None,  # image path state
        None,  # preview
        None,  # ground truth state
        "Upload an image or pick a gallery example, then select "
        "**Analyze Road**.",
        "",  # summary
        "",  # probability bars
        "",  # detector note
        None,  # annotated image
        [],  # detections
        "",  # ground truth
        "",  # info
    )


# ---------------------------------------------------------------------------
# Field log: GPS-tagged observation workflow (new MVP layer)
#
# Everything below is additive: the Baseline V1 classifier, thresholds
# and the original demo above are untouched. Coordinates come only from
# explicit input (manual entry or the browser fix) — never invented.
# ---------------------------------------------------------------------------


def _store() -> ObservationStore:
    """Fresh store handle; DB path resolved per call (``PAVEGUARD_DB``)."""
    return ObservationStore()


_DETAIL_PLACEHOLDER = (
    "Select an observation above to inspect its stored evidence "
    "(image, probabilities, coordinates, timestamps)."
)


def _device_position(device_coords: str | None) -> tuple[float, float] | None:
    """Parse the ``lat, lon`` string filled by the geolocation button."""
    if not device_coords or "," not in str(device_coords):
        return None
    lat_raw, _, lon_raw = str(device_coords).partition(",")
    try:
        return float(lat_raw.strip()), float(lon_raw.strip())
    except ValueError:
        return None


def field_on_upload(file_path: str | None) -> tuple[Any, str | None, str]:
    """Validate a field-log upload: (staged reset, preview, status)."""
    if not file_path:
        return (
            None,
            None,
            "Upload a road photograph, then select "
            "**Analyze (Baseline V1)**.",
        )
    path = Path(file_path)
    try:
        size = path.stat().st_size if path.is_file() else -1
    except OSError:
        size = -1
    if size <= 0:
        return None, None, "**Invalid input:** the uploaded file is empty."
    if size > MAX_UPLOAD_BYTES:
        return (
            None,
            None,
            "**Invalid input:** file is larger than "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    try:
        with PILImage.open(path) as probe:
            probe.verify()
    except Exception:
        return (
            None,
            None,
            "**Invalid input:** this file is not a readable image. "
            "Upload a JPG, PNG or WebP photograph.",
        )
    return (
        None,
        str(path),
        f"**Ready:** `{path.name}` — select **Analyze (Baseline V1)**, "
        "then enter the location and save.",
    )


def field_analyze(file_path: str | None) -> tuple[Any, str, str, str]:
    """Run Baseline V1 on the field-log image and stage the evidence.

    Returns (staged state, status, summary, probability bars) — the
    same frozen inference path as the classify tab.
    """
    if not file_path:
        return (
            None,
            "**No image selected.** Upload a photograph first.",
            "",
            "",
        )
    path = Path(file_path)
    try:
        payload = path.read_bytes()
    except OSError:
        return (
            None,
            "**Invalid input:** the uploaded file could not be read.",
            "",
            "",
        )
    if not payload:
        return None, "**Invalid input:** the uploaded file is empty.", "", ""
    if len(payload) > MAX_UPLOAD_BYTES:
        return (
            None,
            "**Invalid input:** file is larger than "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            "",
            "",
        )
    try:
        model, thresholds, metadata = load_bundle()
    except RuntimeError as error:
        return None, f"**Demo unavailable:** {error}", "", ""

    start = time.perf_counter()
    try:
        batch = preprocess_image_bytes(payload, image_size=IMAGE_SIZE)
        result = predict_array(model, batch, thresholds)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    except ValueError:
        return (
            None,
            "**Invalid input:** this file is not a readable image. "
            "Upload a JPG, PNG or WebP photograph.",
            "",
            "",
        )
    except Exception:
        logger.exception("Field-log inference failed for %s", path.name)
        return (
            None,
            "**Could not analyse the image:** technical details were "
            "written to the console running the app.",
            "",
            "",
        )

    staged = {
        "path": str(path),
        "result": result,
        "elapsed_ms": elapsed_ms,
        "model_version": (
            f"baseline-v1:{metadata.get('selected_run', 'unknown')}"
        ),
    }
    summary, bars, _, _ = format_outputs(result, elapsed_ms, metadata, None)
    status = (
        f"**Analyzed:** `{path.name}` in {elapsed_ms:.0f} ms — enter the "
        "location and select **Save observation**."
    )
    return staged, status, summary, bars


def _resolve_timestamp(observed_at: Any) -> tuple[str | None, str | None]:
    """Validate the observation timestamp → ``(value, error_message)``."""
    try:
        return parse_observed_at(observed_at), None
    except GeoError as error:
        return None, f"**Timestamp problem:** {error}"


def _resolve_location(
    latitude: Any,
    longitude: Any,
    device_coords: Any,
    device_accuracy: Any,
) -> tuple[Any, float | None, str | None]:
    """Resolve the operator position → ``(location, accuracy, error)``.

    The source is ``device`` only when the typed coordinates still match
    the browser fix; any manual edit makes it ``manual``. Both fields
    blank = ``location`` is ``None`` (saved without a position).
    """
    device = _device_position(device_coords)
    source = GPS_SOURCE_MANUAL
    if device is not None:
        try:
            entered = validate_location(
                latitude, longitude, GPS_SOURCE_MANUAL
            )
        except GeoError:
            entered = None
        if (
            entered is not None
            and abs(entered.latitude - device[0]) <= 1e-6
            and abs(entered.longitude - device[1]) <= 1e-6
        ):
            source = GPS_SOURCE_DEVICE
    try:
        location = validate_location(latitude, longitude, source)
    except GeoError as error:
        return None, None, f"**Location problem:** {error}"

    accuracy: float | None = None
    if location is not None and location.source == GPS_SOURCE_DEVICE:
        try:
            accuracy = float(str(device_accuracy).strip())
        except (TypeError, ValueError):
            accuracy = None
    return location, accuracy, None


def field_save(
    staged: dict[str, Any] | None,
    latitude: str | None,
    longitude: str | None,
    observed_at: str | None,
    notes: str | None,
    verification: str | None,
    device_coords: str | None,
    device_accuracy: str | None,
    allow_duplicate: bool,
) -> str:
    """Validate input and persist one observation. Returns a status md."""
    if not staged or not staged.get("path"):
        return (
            "**Nothing to save.** Upload an image and select "
            "**Analyze (Baseline V1)** first."
        )

    # 1. Timestamp (required, validated, never silently invented).
    observed, error = _resolve_timestamp(observed_at)
    if error is not None:
        return error

    # 2. Location + source (see _resolve_location).
    location, accuracy, error = _resolve_location(
        latitude, longitude, device_coords, device_accuracy
    )
    if error is not None:
        return error

    # 3. Image evidence: content-addressed copy, no blobs in the DB.
    path = Path(staged["path"])
    try:
        payload = path.read_bytes()
    except OSError:
        return (
            "**Invalid input:** the staged image could no longer be "
            "read — upload it again."
        )
    try:
        image_ref, sha256 = _store().save_image(payload, path.name)
    except ValueError as error:
        return f"**Storage problem:** {error}"

    # 4. Persist (parameterised SQL inside the store).
    result = staged["result"]
    try:
        outcome = _store().add(
            image_ref=image_ref,
            image_sha256=sha256,
            predicted_classes=list(result["predicted_classes"]),
            probabilities={
                key: float(value) for key, value in result["probabilities"].items()
            },
            thresholds={
                key: float(value) for key, value in result["thresholds"].items()
            },
            model_version=str(staged.get("model_version", "baseline-v1")),
            inference_ms=float(staged.get("elapsed_ms") or 0.0) or None,
            observed_at=observed,
            latitude=None if location is None else location.latitude,
            longitude=None if location is None else location.longitude,
            gps_source=None if location is None else location.source,
            gps_accuracy_m=accuracy,
            notes=(notes or "").strip() or None,
            verification_status=(
                verification
                if verification in VERIFICATION_STATUSES
                else "unverified"
            ),
            allow_duplicate=bool(allow_duplicate),
        )
    except ValueError as error:
        return f"**Could not save:** {error}"
    except Exception:
        logger.exception("Failed to persist observation")
        return (
            "**Could not save:** a database error occurred — see the "
            "console running the app."
        )

    if outcome.is_duplicate:
        return (
            f"**Duplicate suppressed:** this image was already saved as "
            f"observation **#{outcome.duplicate_of}** within the last "
            "10 minutes. Tick *Allow duplicate* to save it again."
        )
    if location is None:
        location_text = "no GPS (saved without a position)"
    else:
        location_text = (
            f"{location.latitude:g}, {location.longitude:g} "
            f"({location.source})"
        )
    flagged = ", ".join(result["predicted_classes"]) or "none flagged"
    return (
        f"<div class='pg-save-ok'>**Saved observation "
        f"#{outcome.observation_id}** — observed {observed.replace('T', ' ')} · "
        f"{location_text} · flagged: {flagged}. Open the "
        "**Map &amp; reports** tab to view it.</div>"
    )


# ---------------------------------------------------------------------------
# Video sampling (P4): frame sampling -> frozen inference -> save frames
# ---------------------------------------------------------------------------

_VIDEO_HEADERS = ["Frame", "t (s)", "Flagged", "p D00", "p D10", "p D20", "p D40"]


def video_on_upload(file_path: str | None) -> tuple[str, list[list[Any]], None]:
    """Validate and probe an uploaded video (clears any stale analysis)."""
    if not file_path:
        return (
            "Upload a video, then select **Sample & analyze**.",
            [],
            None,
        )
    try:
        info = probe_video(file_path)
    except VideoError as error:
        return f"**Invalid video:** {error}", [], None
    return (
        f"**Ready:** `{Path(file_path).name}` — "
        f"{info['duration_s']:.1f} s @ {info['fps']:.1f} fps "
        f"({info['width']}×{info['height']}) — select **Sample & analyze**.",
        [],
        None,
    )


def video_analyze(
    file_path: str | None,
    interval_s: Any,
    max_frames: Any,
):
    """Generator: sample frames and analyse each with frozen Baseline V1.

    Yields ``(status, rows, staged)`` after every frame so the UI shows
    real progress instead of a spinner that may hang.
    """
    rows: list[list[Any]] = []
    staged: dict[str, Any] | None = None
    if not file_path:
        yield "**No video selected.** Upload a video first.", rows, None
        return
    try:
        result = sample_video(
            file_path, interval_s=interval_s, max_frames=max_frames
        )
    except VideoError as error:
        yield f"**Invalid video:** {error}", rows, None
        return
    try:
        model, thresholds, metadata = load_bundle()
    except RuntimeError as error:
        yield f"**Demo unavailable:** {error}", rows, None
        return

    total = len(result.samples)
    for index, frame in enumerate(result.samples, start=1):
        yield (
            f"**Analyzing frame {index}/{total}** (t = {frame.offset_s:.1f} s)…",
            rows,
            staged,
        )
        start = time.perf_counter()
        try:
            batch = preprocess_image_bytes(frame.payload, image_size=IMAGE_SIZE)
            prediction = predict_array(model, batch, thresholds)
        except Exception:
            logger.exception("Video frame inference failed for %s", file_path)
            yield (
                "**Could not analyse the video frames** — technical details "
                "were written to the console running the app.",
                rows,
                None,
            )
            return
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        rows.append(
            [
                index,
                round(frame.offset_s, 2),
                ", ".join(prediction["predicted_classes"]) or "none flagged",
                *[
                    round(prediction["probabilities"][name], 4)
                    for name in CLASSES
                ],
            ]
        )
        frames = list((staged or {}).get("frames", []))
        frames.append(
            {
                "offset_s": frame.offset_s,
                "payload": frame.payload,
                "sha256": frame.sha256,
                "result": prediction,
                "elapsed_ms": elapsed_ms,
            }
        )
        staged = {
            "path": str(file_path),
            "frames": frames,
            "duplicates_skipped": result.duplicates_skipped,
            "model_version": (
                f"baseline-v1:{metadata.get('selected_run', 'unknown')}"
            ),
        }
        yield (
            f"**Analyzing frame {index}/{total}** (t = {frame.offset_s:.1f} s)…",
            rows,
            staged,
        )

    skipped = int(result.duplicates_skipped)
    duplicate_note = (
        f" — {skipped} identical frame(s) suppressed" if skipped else ""
    )
    yield (
        f"**Video analysis complete:** {total} frame(s) analyzed"
        f"{duplicate_note}. Enter the location and time above, then select "
        "**Save frame observations**.",
        rows,
        staged,
    )


def video_save(
    staged: dict[str, Any] | None,
    latitude: str | None,
    longitude: str | None,
    observed_at: str | None,
    notes: str | None,
    verification: str | None,
    device_coords: str | None,
    device_accuracy: str | None,
    allow_duplicate: bool,
) -> str:
    """Persist every analysed frame as its own observation.

    Uses the same timestamp/location/source rules as the image path and
    the store's content-hash duplicate suppression as a safety net.
    """
    if not staged or not staged.get("frames"):
        return (
            "**Nothing to save.** Upload a video and select "
            "**Sample & analyze** first."
        )

    observed, error = _resolve_timestamp(observed_at)
    if error is not None:
        return error
    location, accuracy, error = _resolve_location(
        latitude, longitude, device_coords, device_accuracy
    )
    if error is not None:
        return error

    base_notes = (notes or "").strip()
    verification_status = (
        verification
        if verification in VERIFICATION_STATUSES
        else "unverified"
    )
    store = _store()
    saved = 0
    duplicates = 0
    failed = 0
    for index, frame in enumerate(staged["frames"], start=1):
        offset = float(frame.get("offset_s") or 0.0)
        frame_notes = (
            f"{base_notes} · video frame t={offset:.1f}s"
            if base_notes
            else f"video frame t={offset:.1f}s"
        )
        try:
            image_ref, sha256 = store.save_image(
                frame["payload"], f"frame_{index}.jpg"
            )
            outcome = store.add(
                image_ref=image_ref,
                image_sha256=sha256,
                predicted_classes=list(frame["result"]["predicted_classes"]),
                probabilities={
                    key: float(value)
                    for key, value in frame["result"]["probabilities"].items()
                },
                thresholds={
                    key: float(value)
                    for key, value in frame["result"]["thresholds"].items()
                },
                model_version=str(
                    staged.get("model_version", "baseline-v1")
                ),
                inference_ms=float(frame.get("elapsed_ms") or 0.0) or None,
                observed_at=observed,
                latitude=None if location is None else location.latitude,
                longitude=None if location is None else location.longitude,
                gps_source=None if location is None else location.source,
                gps_accuracy_m=accuracy,
                notes=frame_notes,
                verification_status=verification_status,
                allow_duplicate=bool(allow_duplicate),
            )
        except ValueError as error:
            logger.warning("Skipped video frame %d: %s", index, error)
            failed += 1
            continue
        except Exception:
            logger.exception("Failed to persist video frame %d", index)
            failed += 1
            continue
        if outcome.is_duplicate:
            duplicates += 1
        else:
            saved += 1

    parts: list[str] = []
    if saved:
        parts.append(f"**Saved {saved} frame observation(s)**")
    if duplicates:
        parts.append(f"{duplicates} duplicate(s) suppressed")
    if failed:
        parts.append(f"{failed} frame(s) failed to save")
    if not saved and duplicates and not failed:
        return (
            f"<div class='pg-save-ok'>**Duplicate suppressed:** all "
            f"{duplicates} frame observation(s) were already saved within "
            "the last 10 minutes. Tick *Allow duplicate* to save them "
            "again.</div>"
        )
    if not parts:
        return "**Could not save:** no frames were available to store."
    detail = " · ".join(parts)
    if location is None:
        location_text = "no GPS"
    else:
        location_text = (
            f"{location.latitude:g}, {location.longitude:g} "
            f"({location.source})"
        )
    return (
        f"<div class='pg-save-ok'>{detail} — observed "
        f"{observed.replace('T', ' ')} · {location_text}. Open the "
        "**Map &amp; reports** tab to view them.</div>"
    )


def _report_label(row: dict[str, Any]) -> str:
    classes = (
        ", ".join(row["predicted_classes"])
        if row["predicted_classes"]
        else "no class flagged"
    )
    gps = (
        f"{row['gps_source']} GPS"
        if row["latitude"] is not None
        else "no GPS"
    )
    stamp = str(row["observed_at"]).replace("T", " ")
    return f"#{row['id']} · {stamp} · {classes} · {gps}"


def _map_html(rows: list[dict[str, Any]], preview: bool = False) -> str:
    """Map container carrying real saved coordinates as data attributes.

    A MutationObserver in the page head renders the Leaflet map (or an
    honest text fallback when the map library is unavailable) — inline
    ``<script>`` execution from ``gr.HTML`` is never relied upon.
    ``preview=True`` renders a shorter map for the dashboard.
    """
    features = json.loads(rows_to_geojson(rows))["features"]
    located = sum(1 for feature in features if feature["geometry"])
    payload = (
        json.dumps(features, ensure_ascii=False)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace('"', "&quot;")
    )
    if not features:
        note = (
            "<div class='pg-map-empty'>No observations yet — save one in "
            "the <strong>Field log</strong> tab.</div>"
        )
    elif not located:
        note = (
            "<div class='pg-map-empty'>Saved observations have no GPS "
            "coordinates — enter latitude and longitude when saving to "
            "place them on the map.</div>"
        )
    else:
        note = ""
    legend = (
        f"<div class='pg-legend'>{located} of {len(features)} observation(s) "
        "have coordinates. Markers show saved observations only — "
        "nothing is fabricated.</div>"
    )
    classes = "pg-mapbox pg-map-preview" if preview else "pg-mapbox"
    return (
        f'<div class="{classes}" data-features="{payload}"></div>'
        + note
        + legend
    )


def reports_refresh(
    category: str | None,
    date_from: str | None,
    date_to: str | None,
    search: str | None = None,
) -> tuple[str, str, Any, Any, str, Any]:
    """Apply filters and refresh map, count, list and detail panel.

    ``search`` is an optional free-text term (id, filename or note) added
    in the UI redesign; it defaults to ``None`` so existing three-argument
    callers behave exactly as before.
    """
    cat = None if not category or category == "all" else str(category)
    start = str(date_from).strip() if date_from else ""
    end = str(date_to).strip() if date_to else ""
    term = str(search).strip() if search else ""
    try:
        rows = _store().list(
            category=cat,
            date_from=start or None,
            date_to=end or None,
            search=term or None,
        )
    except ValueError as error:
        return (
            _map_html([]),
            f"**Filter problem:** {error}",
            gr.update(),
            None,
            _DETAIL_PLACEHOLDER,
            gr.update(),
        )
    labels = [_report_label(row) for row in rows]
    if rows:
        count_md = f"**{len(rows)} observation(s)** match the current filters."
        if term:
            count_md += f" Search term: `{term}`."
    else:
        count_md = (
            "**No observations match.** Save one in the Field log tab, "
            "or widen the filters."
        )
        if term:
            count_md += f" (searched for `{term}`)"
    return (
        _map_html(rows),
        count_md,
        gr.update(choices=labels, value=None),
        None,
        _DETAIL_PLACEHOLDER,
        gr.update(value="unverified"),
    )


def report_detail(choice: str | None) -> tuple[str | None, str, Any]:
    """Load one observation's stored evidence into the detail panel."""
    if not choice:
        return None, _DETAIL_PLACEHOLDER, gr.update(value="unverified")
    match = re.match(r"#(\d+)", str(choice))
    if not match:
        return None, "**Invalid selection.**", gr.update()
    row = _store().get(int(match.group(1)))
    if row is None:
        return (
            None,
            "**Observation not found** — it may have been deleted.",
            gr.update(value="unverified"),
        )

    image_path = _store().resolve_image_ref(row["image_ref"])
    image_value = str(image_path) if image_path.is_file() else None

    if row["latitude"] is None:
        location_text = "not recorded (saved without GPS)"
    else:
        location_text = (
            f"{row['latitude']:.6f}, {row['longitude']:.6f} "
            f"({row['gps_source']})"
        )
        if row.get("gps_accuracy_m"):
            location_text += f" ± {row['gps_accuracy_m']:.1f} m"

    probability_lines = [
        f"- **{name}** — p = {row['probabilities'][name]:.3f}, "
        f"threshold {row['thresholds'][name]:.2f} → "
        + (
            "**flagged**"
            if name in row["predicted_classes"]
            else "not flagged"
        )
        for name in CLASSES
    ]
    detail_lines = [
        f"**Observation #{row['id']}** · status: "
        f"**{row['verification_status']}**",
        "",
        f"- **Observed:** {str(row['observed_at']).replace('T', ' ')}",
        f"- **Saved:** {str(row['created_at']).replace('T', ' ')}",
        f"- **Location:** {location_text}",
        "- **Flagged:** "
        + (", ".join(row["predicted_classes"]) or "none"),
        f"- **Model:** {row['model_version']}"
        + (
            f" · inference {row['inference_ms']:.0f} ms"
            if row.get("inference_ms")
            else ""
        ),
        f"- **Image:** `{row['image_ref']}`",
    ]
    if row.get("notes"):
        detail_lines.append(f"- **Notes:** {row['notes']}")
    detail_lines.append("")
    detail_lines.append("**Probabilities vs frozen thresholds**")
    detail_lines.extend(probability_lines)
    detail_lines.append("")
    detail_lines.append(
        "_Image-level multi-label classification (Baseline V1) — no "
        "bounding boxes, severity or safety assessment._"
    )
    if image_value is None:
        detail_lines.append("")
        detail_lines.append(
            "**Image file missing on disk** — the record is intact but "
            "the evidence file could not be found."
        )
    return image_value, "\n".join(detail_lines), gr.update(
        value=row["verification_status"]
    )


def report_set_verification(choice: str | None, status: str | None) -> str:
    """Update the verification status of the selected observation."""
    if not choice:
        return "**Select an observation first.**"
    match = re.match(r"#(\d+)", str(choice))
    if not match:
        return "**Invalid selection.**"
    obs_id = int(match.group(1))
    try:
        updated = _store().set_verification(obs_id, str(status))
    except ValueError as error:
        return f"**Could not update:** {error}"
    if not updated:
        return "**Observation not found.**"
    return f"**Observation #{obs_id}** marked **{status}**."


def _export_file(
    fmt: str,
    category: str | None,
    date_from: str | None,
    date_to: str | None,
    search: str | None = None,
) -> str:
    cat = None if not category or category == "all" else str(category)
    start = str(date_from).strip() if date_from else ""
    end = str(date_to).strip() if date_to else ""
    term = str(search).strip() if search else ""
    rows = _store().list(
        category=cat,
        date_from=start or None,
        date_to=end or None,
        search=term or None,
    )
    # Exports sit beside the database (respects PAVEGUARD_DB in tests).
    export_dir = Path(_store().db_path).parent / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if fmt == "GeoJSON":
        path = export_dir / f"paveguard_observations_{stamp}.geojson"
        path.write_text(rows_to_geojson(rows), encoding="utf-8")
    else:
        path = export_dir / f"paveguard_observations_{stamp}.csv"
        path.write_text(rows_to_csv(rows), encoding="utf-8")
    logger.info("Exported %d observation(s) to %s", len(rows), path.name)
    return str(path)


def export_csv(
    category: str | None, date_from: str | None, date_to: str | None
) -> str:
    return _export_file("CSV", category, date_from, date_to)


def export_geojson(
    category: str | None, date_from: str | None, date_to: str | None
) -> str:
    return _export_file("GeoJSON", category, date_from, date_to)


def export_csv_action(
    category: str | None,
    date_from: str | None,
    date_to: str | None,
    search: str | None = None,
) -> tuple[str, str]:
    """Prepare the CSV and tell the user how DownloadButton works.

    Gradio's DownloadButton stores the returned file on the first
    selection and starts the browser download on the next one — the
    status line makes that explicit instead of silently confusing.
    ``search`` is optional so three-argument callers behave as before.
    """
    path = _export_file("CSV", category, date_from, date_to, search)
    return (
        path,
        "**CSV prepared** — select **Export CSV (filtered)** once more "
        "to download it.",
    )


def export_geojson_action(
    category: str | None,
    date_from: str | None,
    date_to: str | None,
    search: str | None = None,
) -> tuple[str, str]:
    path = _export_file("GeoJSON", category, date_from, date_to, search)
    return (
        path,
        "**GeoJSON prepared** — select **Export GeoJSON (filtered)** once "
        "more to download it.",
    )


def field_now() -> str:
    """Fresh timestamp for the observed-at field when the page loads."""
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------------------
# Dashboard (tab 1) — every figure comes from the live store
# ---------------------------------------------------------------------------

DASHBOARD_TOTALS_PLACEHOLDER = (
    "**No observations saved yet.** Save one in the Field log tab and "
    "the dashboard fills in from the local database."
)


def _esc(value: Any) -> str:
    """HTML-escape for the dashboard cards (notes can contain markup)."""
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _distribution_html(counts: dict[str, int], empty: str) -> str:
    """A tiny inline bar list — real counts, no invented scale."""
    if not counts:
        return f"<p class='pg-empty'>{_esc(empty)}</p>"
    peak = max(counts.values()) or 1
    rows = []
    for name, value in counts.items():
        width = max(2, round(100 * value / peak))
        rows.append(
            "<div class='pg-dist-row'>"
            f"<span class='pg-dist-name'>{_esc(name)}</span>"
            "<span class='pg-dist-track'>"
            f"<span class='pg-dist-fill' style='width:{width}%'></span>"
            "</span>"
            f"<span class='pg-dist-value'>{value}</span>"
            "</div>"
        )
    return "<div class='pg-dist'>" + "".join(rows) + "</div>"


def dashboard_stats(recent: int = 5) -> tuple[str, str, str, str]:
    """Render the dashboard panels from ``ObservationStore.stats()``.

    Returns ``(totals, distribution, recent, map)``. Nothing here is
    estimated: every number is a count from the local SQLite store, and
    an empty store produces an honest empty state instead of zeros that
    look like data.
    """
    try:
        stats = _store().stats(recent=recent)
    except Exception as error:  # pragma: no cover - corrupt/unavailable DB
        logger.exception("Dashboard could not read the store")
        message = f"**Dashboard unavailable:** {type(error).__name__}."
        return message, "", "", _map_html([], preview=True)

    total = int(stats["total"])
    if total == 0:
        return (
            DASHBOARD_TOTALS_PLACEHOLDER,
            "",
            "",
            _map_html([], preview=True),
        )

    with_gps = int(stats["with_gps"])
    without_gps = int(stats["without_gps"])
    unflagged = int(stats["unflagged"])
    first_at = str(stats["first_observed_at"] or "—").replace("T", " ")
    last_at = str(stats["last_observed_at"] or "—").replace("T", " ")
    verification = {str(k): int(v) for k, v in stats["by_verification"].items()}

    cards = [
        ("Observations", total, "saved in this database"),
        ("With GPS", with_gps, f"{100 * with_gps / total:.0f}% of records"),
        ("Without GPS", without_gps, "saved without coordinates"),
        ("No class flagged", unflagged, "at save time"),
    ]
    card_html = "".join(
        "<div class='pg-card'>"
        f"<span class='pg-card-value'>{value}</span>"
        f"<span class='pg-card-label'>{_esc(label)}</span>"
        f"<span class='pg-card-note'>{_esc(note)}</span>"
        "</div>"
        for label, value, note in cards
    )
    totals = (
        f"<div class='pg-cards'>{card_html}</div>"
        f"<p class='pg-legend'>Observed range: {_esc(first_at)} → "
        f"{_esc(last_at)}</p>"
    )

    distribution = (
        "<div class='pg-dist-grid'>"
        "<div><h4 class='pg-dist-title'>Flagged classes "
        "(an image may carry more than one)</h4>"
        + _distribution_html(
            {str(k): int(v) for k, v in stats["by_class"].items()},
            "No class has been flagged by any saved observation.",
        )
        + "</div>"
        "<div><h4 class='pg-dist-title'>Verification status</h4>"
        + _distribution_html(
            verification, "No verification status recorded yet."
        )
        + "</div></div>"
    )

    rows = list(stats["recent"])
    if rows:
        lines = [
            f"- **#{row['id']}** · "
            f"{str(row['observed_at']).replace('T', ' ')} · "
            + (
                ", ".join(row["predicted_classes"])
                if row["predicted_classes"]
                else "no class flagged"
            )
            + (
                f" · {row['latitude']:.5f}, {row['longitude']:.5f}"
                if row.get("latitude") is not None
                else " · no GPS"
            )
            + f" · {row['verification_status']}"
            for row in rows
        ]
        recent_md = (
            f"**Newest {len(rows)} of {total}**\n\n" + "\n".join(lines)
        )
    else:
        recent_md = "_No observations yet._"

    return totals, distribution, recent_md, _map_html(rows, preview=True)


def model_note(key: str | None) -> str:
    """Describe the model currently selected in the AI Analysis tab."""
    registry = {entry["key"]: entry for entry in model_registry()}
    entry = registry.get(key or "classifier_v1")
    if entry is None:
        return "_Select a model._"
    state = (
        "**Ready.**" if entry["available"] else "**Not installed on this machine.**"
    )
    lines = [
        f"{state} **{entry['label']}** — {entry['detail']}.",
    ]
    if entry["kind"] == "detector":
        lines.append(
            "The detector returns bounding boxes, class labels and "
            "confidences drawn on the image. It does **not** replace the "
            "classifier, and it does not save anything to the field log."
        )
    else:
        lines.append(
            "The classifier returns one label set for the whole image "
            "with all four probabilities against validation-tuned "
            "thresholds. It does **not** localise damage."
        )
    pending = [p for p in pending_models() if p["key"] != entry["key"]]
    if pending:
        listing = ", ".join(f"**{p['label']}**" for p in pending)
        lines.append(f"Also available to install: {listing} — not shown here.")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

_CSS = """
/* ---- shared tokens ---------------------------------------------------- */
:root {
  --pg-ivory: #f5f1e9;
  --pg-forest: #253c35;
  --pg-charcoal: #292e2c;
  --pg-sage: #a5b3a0;
  --pg-stone: #dcd7cd;
  --pg-bronze: #a88965;
  --pg-surface: #faf8f3;
}
.gradio-container { max-width: 1240px; }
h1, h2, h3, h4 { color: var(--pg-forest); }

/* ---- probability bars ------------------------------------------------- */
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
.pg-save-ok { border-left:4px solid #253c35; padding:6px 10px;
              background:#f3f6f2; }
.pg-empty { font-size:13.5px; color:#565f5a; font-style:italic; }

/* ---- dashboard -------------------------------------------------------- */
.pg-cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
            gap:12px; margin:8px 0 4px; }
.pg-card { display:flex; flex-direction:column; gap:2px;
           padding:14px 16px; border:1px solid var(--pg-stone);
           border-radius:8px; background:var(--pg-surface); }
.pg-card-value { font-size:30px; font-weight:600; color:var(--pg-forest);
                 line-height:1.1; }
.pg-card-label { font-size:13.5px; color:var(--pg-charcoal); font-weight:600; }
.pg-card-note { font-size:12px; color:#565f5a; }
.pg-dist-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr));
                gap:18px; margin-top:6px; }
.pg-dist-title { font-size:14px; margin:0 0 6px; color:var(--pg-forest); }
.pg-dist { display:flex; flex-direction:column; gap:6px; }
.pg-dist-row { display:grid; grid-template-columns:64px 1fr 46px;
               align-items:center; gap:8px; font-size:13px; }
.pg-dist-name { color:var(--pg-charcoal); font-weight:600; }
.pg-dist-track { height:12px; background:#eae6dd; border-radius:3px;
                 overflow:hidden; }
.pg-dist-fill { display:block; height:100%; background:var(--pg-sage);
                border-radius:3px; }
.pg-dist-value { text-align:right; color:var(--pg-charcoal); }

/* ---- results panels --------------------------------------------------- */
.pg-panel { border:1px solid var(--pg-stone); border-radius:8px;
            background:var(--pg-surface); padding:10px 12px; }
.pg-panel-title { font-size:13px; font-weight:600; color:var(--pg-forest);
                  margin-bottom:4px; }
.pg-note { font-size:13px; color:#565f5a; border-left:3px solid var(--pg-sage);
           padding-left:8px; }

/* ---- map -------------------------------------------------------------- */
.pg-mapbox { height:420px; border:1px solid #dcd7cd; border-radius:6px;
             background:#f2efe8; z-index:0; }
.pg-map-preview { height:280px; }
.pg-map-empty { padding:10px 12px; margin-top:6px; font-size:13.5px;
                color:#292e2c; background:#faf8f3;
                border:1px dashed #dcd7cd; border-radius:6px; }
.pg-map-fallback { padding:8px 2px; font-size:13px; color:#292e2c; }

/* ---- geolocation button ---------------------------------------------- */
.pg-geo-btn { padding:8px 14px; border:1px solid #253c35; border-radius:6px;
              background:#253c35; color:#ffffff; font-size:13.5px;
              cursor:pointer; }
.pg-geo-btn:hover { background:#2f4c43; }
.pg-geo-btn:focus-visible { outline:2px solid #a88965; outline-offset:2px; }

/* ---- layout rhythm ---------------------------------------------------- */
.pg-tab-intro { margin-bottom:4px; }
.pg-section { margin-top:10px; }
"""

_PLACEHOLDER = (
    "Upload a road photograph or pick a gallery example, then select "
    "**Analyze Road** to see the four-class probabilities, threshold "
    "decisions and measured inference time."
)

# Page-head scripts: browser geolocation for the field log and the
# observation map renderer. The map uses Leaflet from a pinned CDN when
# online and degrades to an honest text list of coordinates when the
# library cannot load (no fake tiles, no fabricated markers).
_HEAD_HTML = """
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script>
(function () {
  // --- browser geolocation (field log + video tabs) ---------------------
  // pgUseDeviceLocation(prefix) fills the coordinate boxes whose element
  // ids start with the given prefix ('pg' for the field log, 'pgv' for
  // the video tab), so each tab keeps its own independent GPS fields.
  function pgField(id) {
    var host = document.getElementById(id);
    if (!host) { return null; }
    return host.querySelector('textarea, input') || host;
  }
  function pgSet(id, value) {
    var field = pgField(id);
    if (!field) { return false; }
    field.value = value;
    field.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  }
  window.pgUseDeviceLocation = function (prefix) {
    prefix = prefix || 'pg';
    var status = document.getElementById(prefix + '-geo-status');
    if (!status) { return; }
    if (!navigator.geolocation) {
      status.textContent = ' Geolocation is not supported here - enter coordinates manually.';
      return;
    }
    status.textContent = ' Locating...';
    navigator.geolocation.getCurrentPosition(function (pos) {
      var lat = Number(pos.coords.latitude).toFixed(6);
      var lon = Number(pos.coords.longitude).toFixed(6);
      var okLat = pgSet(prefix + '-lat', lat);
      var okLon = pgSet(prefix + '-lon', lon);
      pgSet(prefix + '-device-coords', lat + ', ' + lon);
      pgSet(prefix + '-device-acc',
            (typeof pos.coords.accuracy === 'number')
              ? pos.coords.accuracy.toFixed(1) : '');
      status.textContent = (okLat && okLon)
        ? ' Device location filled in (GPS source: device).'
        : ' Got a fix but could not fill the form - please type it manually.';
    }, function (err) {
      status.textContent = ' Device location unavailable ('
        + (err && err.message ? err.message : 'error')
        + ') - enter coordinates manually.';
    }, { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 });
  };

  // --- observation map (dashboard + map & reports tabs) -----------------
  // One Leaflet instance per container, held in a WeakMap: the dashboard
  // preview and the full reports map are both in the DOM at the same
  // time, so a single shared instance would blank the other one whenever
  // the observer re-rendered.
  var pgMaps = new WeakMap();
  function pgPopup(props) {
    var wrap = document.createElement('div');
    function line(label, value) {
      var row = document.createElement('div');
      var strong = document.createElement('strong');
      strong.textContent = label + ': ';
      row.appendChild(strong);
      row.appendChild(document.createTextNode(String(value)));
      wrap.appendChild(row);
    }
    line('Observation', '#' + props.id);
    line('Observed', String(props.observed_at || '').replace('T', ' '));
    var classes = props.predicted_classes || [];
    line('Flagged', classes.length ? classes.join(', ') : 'none');
    line('GPS source', props.gps_source || 'not recorded');
    line('Status', props.verification_status || 'unverified');
    return wrap;
  }
  function pgFallback(box, features) {
    var list = document.createElement('div');
    list.className = 'pg-map-fallback';
    var head = document.createElement('div');
    head.textContent = features.length
      ? 'Map library unavailable (offline) - coordinates as text:'
      : 'Map library unavailable (offline) and no observations saved yet.';
    list.appendChild(head);
    features.forEach(function (f) {
      var p = f.properties || {};
      var line = document.createElement('div');
      line.textContent = f.geometry
        ? '#' + p.id + ' - ' + f.geometry.coordinates[1].toFixed(5) + ', '
          + f.geometry.coordinates[0].toFixed(5) + ' - '
          + ((p.predicted_classes || []).join(', ') || 'no class flagged')
        : '#' + p.id + ' - no location recorded';
      list.appendChild(line);
    });
    box.appendChild(list);
  }
  function pgRender(box) {
    var raw = box.getAttribute('data-features') || '[]';
    var state = pgMaps.get(box);
    // Re-render when the data changed, or when Leaflet has only just
    // loaded and the container is still holding the offline fallback.
    if (state && state.raw === raw && !(state.fallback && window.L)) { return; }
    var features;
    try { features = JSON.parse(raw); } catch (e) { features = []; }

    if (!window.L) {
      box.innerHTML = '';
      pgFallback(box, features);
      pgMaps.set(box, { raw: raw, fallback: true });
      return;
    }

    if (!state || !state.map) {
      box.innerHTML = '';
      var map = L.map(box, { scrollWheelZoom: true });
      L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 19,
        attribution: '(c) OpenStreetMap contributors'
      }).addTo(map);
      state = { map: map, layer: L.layerGroup().addTo(map), raw: null };
      pgMaps.set(box, state);
    }
    state.raw = raw;
    state.layer.clearLayers();
    var points = [];
    features.forEach(function (f) {
      if (!f.geometry) { return; }
      var p = f.properties || {};
      var latlng = [f.geometry.coordinates[1], f.geometry.coordinates[0]];
      var marker = L.circleMarker(latlng, {
        radius: 9,
        color: '#292e2c',
        weight: 2,
        fillColor: p.marker_color || '#a88965',
        fillOpacity: 0.9
      });
      marker.bindPopup(pgPopup(p));
      marker.addTo(state.layer);
      points.push(latlng);
    });
    if (points.length) {
      state.map.fitBounds(L.latLngBounds(points), { padding: [30, 30], maxZoom: 15 });
    } else {
      state.map.setView([20, 0], 2);
    }
    // A map created inside a hidden tab has a zero-sized container; re-check
    // once the browser has had a chance to lay the tab out.
    window.setTimeout(function () {
      try { state.map.invalidateSize(); } catch (e) { /* no-op */ }
    }, 150);
  }
  function pgRenderAll() {
    document.querySelectorAll('.pg-mapbox').forEach(pgRender);
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', pgRenderAll);
  } else {
    pgRenderAll();
  }
  new MutationObserver(pgRenderAll)
    .observe(document.documentElement, { childList: true, subtree: true });
})();
</script>
"""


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
        title="PaveGuard — Road Damage Monitoring and Geospatial Reporting",
        css=_CSS,
        head=_HEAD_HTML,
        analytics_enabled=False,  # local demo: no phone-home telemetry
    ) as demo:
        gr.Markdown(
            "# PaveGuard — Road Damage Monitoring and Geospatial Reporting\n"
            "**AI-powered road damage classification · object detection · "
            "GPS-tagged field observations · interactive map and exports** · "
            "RDD2022 · image-level multi-label classification"
        )
        gr.Markdown(
            "Five working tabs: **Dashboard** counts what is already saved; "
            "**AI Analysis** screens a photograph with a classifier "
            "(image-level labels for **D00 longitudinal crack**, **D10 "
            "transverse crack**, **D20 alligator crack**, **D40 pothole**) "
            "or with the **YOLO detector** (bounding boxes, class labels, "
            "confidences); **Field log** saves a GPS-tagged observation "
            "(manual coordinates or browser geolocation, timestamp, notes) "
            "to a local SQLite database; **Video** samples a clip and "
            "classifies each frame with its own location and time; "
            "**Map & reports** shows the saved observations on a real map "
            "with search, filters, report detail and CSV/GeoJSON export. "
            "This is a local-first research prototype: it does not "
            "estimate severity or cost, assess road safety, or transmit "
            "data anywhere."
        )

        choices = model_choices()
        # Gradio tuple choices are (label, value); the value is the key.
        default_model = choices[0][1] if choices else None

        with gr.Tabs():
            # ---------------- 1 · Dashboard ------------------------------
            with gr.Tab("1 · Dashboard") as dashboard_tab:
                gr.Markdown(
                    "Every figure below is counted from the local SQLite "
                    "database at the moment you look at it. Nothing is "
                    "estimated and nothing is invented.",
                    elem_classes="pg-tab-intro",
                )
                dash_totals = gr.HTML("")
                gr.Markdown("### Distribution", elem_classes="pg-section")
                dash_distribution = gr.HTML("")
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Recent observations")
                        dash_recent = gr.Markdown("")
                        dash_refresh = gr.Button("Refresh dashboard")
                    with gr.Column(scale=1):
                        gr.Markdown("### Map preview")
                        dash_map = gr.HTML(_map_html([], preview=True))

            # ---------------- 2 · AI Analysis ---------------------------
            with gr.Tab("2 · AI Analysis"):
                if bundle_error:
                    gr.Markdown(
                        f"<div class='pg-error'>**Demo unavailable:** "
                        f"{bundle_error}</div>"
                    )

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 1 · Model")
                        model_dd = gr.Dropdown(
                            choices=choices,
                            value=default_model,
                            label="Analysis model",
                            elem_id="pg-model-select",
                        )
                        model_note_md = gr.Markdown(
                            model_note(default_model)
                            if default_model
                            else "_No model is installed on this machine._"
                        )

                        gr.Markdown(
                            "### 2 · Choose an image",
                            elem_classes="pg-section",
                        )
                        with gr.Tabs():
                            with gr.Tab("Upload"):
                                file_input = gr.File(
                                    label="Road photograph (JPG / PNG / WebP)",
                                    type="filepath",
                                    elem_id="pg-classify-file",
                                )
                            with gr.Tab("Sample gallery"):
                                gallery_display = gr.Gallery(
                                    value=[
                                        (item["path"], item["caption"])
                                        for item in gallery
                                    ],
                                    label=(
                                        "Curated RDD2022 examples — ground "
                                        "truth comes from the official "
                                        "annotations"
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
                            elem_id="pg-classify-preview",
                        )
                        with gr.Row():
                            analyze_button = gr.Button(
                                "Analyze Road",
                                variant="primary",
                                interactive=bool(choices),
                            )
                            clear_button = gr.Button("Clear")
                        selection_status = gr.Markdown(_PLACEHOLDER)
                        image_path_state = gr.State(None)
                        ground_truth_state = gr.State(None)

                    with gr.Column(scale=1):
                        gr.Markdown("### 3 · Results")
                        summary_output = gr.Markdown("")
                        probability_output = gr.HTML("")
                        ground_truth_output = gr.Markdown("")
                        info_output = gr.Markdown("")
                        gr.Markdown(
                            "### 4 · Detector output",
                            elem_classes="pg-section",
                        )
                        annotated_output = gr.Image(
                            type="filepath",
                            label="Annotated image (boxes drawn by YOLO)",
                            height=320,
                            interactive=False,
                            elem_id="pg-annotated",
                        )
                        detections_output = gr.Dataframe(
                            headers=[
                                "Class ID",
                                "Class",
                                "Confidence",
                                "Box (x1, y1) – (x2, y2)",
                            ],
                            label="Detected objects",
                            interactive=False,
                            row_count=(0, "fixed"),
                            elem_id="pg-detections",
                        )
                        detector_note = gr.Markdown("")

                gr.Markdown(
                    "### Model information (Baseline V1)",
                    elem_classes="pg-section",
                )
                gr.Markdown(
                    model_info_markdown(metadata)
                    if metadata
                    else "_Model metadata unavailable._"
                )

                gr.Markdown("### Limitations and scope")
                gr.Markdown(DISCLAIMER)
                gr.Markdown(
                    "**Scope statements:** image-level multi-label "
                    "classification only — bounding boxes were used solely "
                    "to derive image labels, not to localise damage. The "
                    "YOLO detector localises boxes but is a separate model "
                    "with its own metrics; neither model estimates "
                    "severity, repair cost or road safety. No GPS, "
                    "severity estimation, repair-cost prediction or "
                    "road-safety determination. No Pakistan-specific "
                    "validation and no field deployment. The Gradio server "
                    "runs locally only: uploads are processed in memory "
                    "and are not stored or transmitted by this "
                    "application. China_MotorBike imagery is about 10% of "
                    "the corpus with no motorcycle-specific evaluation. "
                    "An all-zero prediction means none of the four target "
                    "categories was flagged — it does not mean the road is "
                    "clean or safe."
                )

            with gr.Tab("3 · Field log — save an observation"):
                gr.Markdown(
                    "Save a GPS-tagged record of a road image: "
                    "**upload → Analyze → location → Save**. Coordinates "
                    "come only from you or your browser — nothing is "
                    "invented. Missing GPS is allowed and recorded as "
                    "missing."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        field_file = gr.File(
                            label="Road photograph (JPG / PNG / WebP)",
                            type="filepath",
                            elem_id="pg-field-file",
                        )
                        field_preview = gr.Image(
                            type="filepath",
                            label="Preview",
                            height=240,
                            interactive=False,
                            elem_id="pg-field-preview",
                        )
                        field_analyze_btn = gr.Button(
                            "Analyze (Baseline V1)",
                            variant="primary",
                            interactive=bundle_error is None,
                        )
                    with gr.Column(scale=1):
                        field_status = gr.Markdown(
                            "Upload an image, then select **Analyze "
                            "(Baseline V1)**."
                        )
                        field_summary = gr.Markdown("")
                        field_bars = gr.HTML("")
                gr.Markdown("### Location and time")
                with gr.Row():
                    field_lat = gr.Textbox(
                        label="Latitude (manual)",
                        placeholder="e.g. 38.2494",
                        elem_id="pg-lat",
                    )
                    field_lon = gr.Textbox(
                        label="Longitude (manual)",
                        placeholder="e.g. -122.0100",
                        elem_id="pg-lon",
                    )
                    field_device_coords = gr.Textbox(
                        label="Device fix (browser, read-only)",
                        value="",
                        interactive=False,
                        elem_id="pg-device-coords",
                    )
                    field_device_accuracy = gr.Textbox(
                        label="Device accuracy ± m",
                        value="",
                        interactive=False,
                        elem_id="pg-device-acc",
                    )
                gr.HTML(
                    "<button type='button' class='pg-geo-btn' "
                    "onclick='pgUseDeviceLocation(\"pg\")'>Use device "
                    "location (browser)</button> "
                    "<span id='pg-geo-status' class='pg-legend'></span>"
                )
                with gr.Row():
                    field_observed = gr.Textbox(
                        label="Observed at (YYYY-MM-DDTHH:MM:SS)",
                        value="",
                        elem_id="pg-observed",
                    )
                    field_verification = gr.Dropdown(
                        choices=list(VERIFICATION_STATUSES),
                        value="unverified",
                        label="Verification status",
                    )
                    field_allow_dup = gr.Checkbox(
                        label="Allow duplicate (re-save the same image/frame)",
                        value=False,
                    )
                field_notes = gr.Textbox(
                    label="Notes (optional)",
                    lines=2,
                    placeholder="e.g. eastbound lane, after rain",
                    elem_id="pg-notes",
                )
                field_save_btn = gr.Button(
                    "Save observation", variant="primary"
                )
                field_save_status = gr.Markdown("")
                field_staged = gr.State(None)

            # ---------------- 4 · Video ---------------------------------
            with gr.Tab("4 · Video"):
                gr.Markdown(
                    "Sample a clip at a fixed interval and run the frozen "
                    "Baseline V1 classifier on each frame. Identical "
                    "frames are suppressed. Each unique frame is saved as "
                    "its own observation using the location and time "
                    "entered in this tab; the frame offset is stored in "
                    "the notes."
                )
                video_file = gr.File(
                    label="Video (MP4 / AVI / MOV, up to 200 MB)",
                    type="filepath",
                    elem_id="pg-video-file",
                )
                with gr.Row():
                    video_interval = gr.Number(
                        label="Seconds between frames",
                        value=1.0,
                        minimum=0.1,
                        maximum=3600,
                        elem_id="pg-video-interval",
                    )
                    video_max = gr.Number(
                        label="Maximum frames",
                        value=12,
                        minimum=1,
                        maximum=200,
                        precision=0,
                        elem_id="pg-video-max",
                    )
                    video_analyze_btn = gr.Button(
                        "Sample & analyze",
                        variant="primary",
                        interactive=bundle_error is None,
                    )
                video_status = gr.Markdown(
                    "Upload a video, then select **Sample & analyze**."
                )
                video_results = gr.Dataframe(
                    headers=_VIDEO_HEADERS,
                    label="Per-frame results (frozen Baseline V1)",
                    interactive=False,
                    row_count=(0, "fixed"),
                    elem_id="pg-video-results",
                )
                gr.Markdown(
                    "### Location and time for the saved frames",
                    elem_classes="pg-section",
                )
                with gr.Row():
                    video_lat = gr.Textbox(
                        label="Latitude (manual)",
                        placeholder="e.g. 38.2494",
                        elem_id="pgv-lat",
                    )
                    video_lon = gr.Textbox(
                        label="Longitude (manual)",
                        placeholder="e.g. -122.0100",
                        elem_id="pgv-lon",
                    )
                    video_device_coords = gr.Textbox(
                        label="Device fix (browser, read-only)",
                        value="",
                        interactive=False,
                        elem_id="pgv-device-coords",
                    )
                    video_device_accuracy = gr.Textbox(
                        label="Device accuracy ± m",
                        value="",
                        interactive=False,
                        elem_id="pgv-device-acc",
                    )
                gr.HTML(
                    "<button type='button' class='pg-geo-btn' "
                    "onclick='pgUseDeviceLocation(\"pgv\")'>Use device "
                    "location (browser)</button> "
                    "<span id='pgv-geo-status' class='pg-legend'></span>"
                )
                with gr.Row():
                    video_observed = gr.Textbox(
                        label="Observed at (YYYY-MM-DDTHH:MM:SS)",
                        value="",
                        elem_id="pgv-observed",
                    )
                    video_verification = gr.Dropdown(
                        choices=list(VERIFICATION_STATUSES),
                        value="unverified",
                        label="Verification status",
                    )
                    video_allow_dup = gr.Checkbox(
                        label="Allow duplicate (re-save the same frame)",
                        value=False,
                    )
                video_notes = gr.Textbox(
                    label="Notes (optional)",
                    lines=2,
                    placeholder="e.g. eastbound lane, after rain",
                    elem_id="pgv-notes",
                )
                video_save_btn = gr.Button("Save frame observations")
                video_save_status = gr.Markdown("")
                video_staged = gr.State(None)

            with gr.Tab("5 · Map & reports") as reports_tab:
                gr.Markdown(
                    "Every marker, row and export comes from the local "
                    "database — only observations you saved appear here."
                )
                with gr.Row():
                    filter_category = gr.Dropdown(
                        choices=["all", "D00", "D10", "D20", "D40", "none"],
                        value="all",
                        label="Damage category",
                    )
                    filter_from = gr.Textbox(
                        label="Observed from (YYYY-MM-DD)",
                        placeholder="2026-12-01",
                    )
                    filter_to = gr.Textbox(
                        label="Observed to (YYYY-MM-DD)",
                        placeholder="2026-12-28",
                    )
                    filter_search = gr.Textbox(
                        label="Search (observation id, file name or notes)",
                        placeholder="e.g. 12, pothole, main st",
                        elem_id="pg-search",
                    )
                    refresh_btn = gr.Button(
                        "Apply filters", variant="primary"
                    )
                map_html = gr.HTML(value=_map_html([]))
                report_count = gr.Markdown("")
                report_choice = gr.Dropdown(
                    choices=[],
                    label="Saved observations (newest first)",
                    interactive=True,
                    value=None,
                )
                with gr.Row():
                    report_image = gr.Image(
                        type="filepath",
                        label="Observation image (stored evidence)",
                        height=320,
                        interactive=False,
                    )
                    report_detail_md = gr.Markdown(_DETAIL_PLACEHOLDER)
                with gr.Row():
                    report_verif = gr.Dropdown(
                        choices=list(VERIFICATION_STATUSES),
                        value="unverified",
                        label="Verification status",
                    )
                    verif_btn = gr.Button("Update status")
                with gr.Row():
                    csv_btn = gr.DownloadButton("Export CSV (filtered)")
                    geojson_btn = gr.DownloadButton(
                        "Export GeoJSON (filtered)"
                    )
                report_action_status = gr.Markdown("")

        # --- Dashboard ----------------------------------------------------
        dashboard_outputs = [
            dash_totals,
            dash_distribution,
            dash_recent,
            dash_map,
        ]
        dashboard_tab.select(
            dashboard_stats, inputs=None, outputs=dashboard_outputs
        )
        dash_refresh.click(
            dashboard_stats, inputs=None, outputs=dashboard_outputs
        )

        # --- AI Analysis --------------------------------------------------
        model_dd.change(model_note, inputs=model_dd, outputs=model_note_md)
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
                detector_note,
                annotated_output,
                detections_output,
                ground_truth_output,
                info_output,
            ],
        )
        analyze_button.click(
            analyze_selected,
            inputs=[image_path_state, ground_truth_state, model_dd],
            outputs=[
                summary_output,
                probability_output,
                annotated_output,
                detections_output,
                detector_note,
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
                    detector_note,
                    annotated_output,
                    detections_output,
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
                detector_note,
                annotated_output,
                detections_output,
                ground_truth_output,
                info_output,
            ],
        )

        # --- Field log tab -------------------------------------------------
        field_file.change(
            field_on_upload,
            inputs=field_file,
            outputs=[field_staged, field_preview, field_status],
        )
        field_analyze_btn.click(
            field_analyze,
            inputs=field_file,
            outputs=[field_staged, field_status, field_summary, field_bars],
        )
        field_save_btn.click(
            field_save,
            inputs=[
                field_staged,
                field_lat,
                field_lon,
                field_observed,
                field_notes,
                field_verification,
                field_device_coords,
                field_device_accuracy,
                field_allow_dup,
            ],
            outputs=field_save_status,
        )

        # --- Video tab (its own location and time) -------------------------
        video_file.change(
            video_on_upload,
            inputs=video_file,
            outputs=[video_status, video_results, video_staged],
        )
        video_analyze_btn.click(
            video_analyze,
            inputs=[video_file, video_interval, video_max],
            outputs=[video_status, video_results, video_staged],
        )
        video_save_btn.click(
            video_save,
            inputs=[
                video_staged,
                video_lat,
                video_lon,
                video_observed,
                video_notes,
                video_verification,
                video_device_coords,
                video_device_accuracy,
                video_allow_dup,
            ],
            outputs=video_save_status,
        )

        # --- Map & reports tab ---------------------------------------------
        reports_inputs = [
            filter_category,
            filter_from,
            filter_to,
            filter_search,
        ]
        reports_outputs = [
            map_html,
            report_count,
            report_choice,
            report_image,
            report_detail_md,
            report_verif,
        ]
        refresh_btn.click(
            reports_refresh,
            inputs=reports_inputs,
            outputs=reports_outputs,
        )
        # Fresh data whenever the reports tab is opened (an observation
        # saved in the field-log tab must appear without a page reload).
        reports_tab.select(
            reports_refresh,
            inputs=reports_inputs,
            outputs=reports_outputs,
        )
        report_choice.change(
            report_detail,
            inputs=report_choice,
            outputs=[report_image, report_detail_md, report_verif],
        )
        verif_btn.click(
            report_set_verification,
            inputs=[report_choice, report_verif],
            outputs=report_action_status,
        )
        csv_btn.click(
            export_csv_action,
            inputs=reports_inputs,
            outputs=[csv_btn, report_action_status],
        )
        geojson_btn.click(
            export_geojson_action,
            inputs=reports_inputs,
            outputs=[geojson_btn, report_action_status],
        )
        demo.load(
            dashboard_stats, inputs=None, outputs=dashboard_outputs
        )
        demo.load(
            reports_refresh,
            inputs=reports_inputs,
            outputs=reports_outputs,
        )
        demo.load(
            field_now, inputs=None, outputs=field_observed
        )
        demo.load(
            field_now, inputs=None, outputs=video_observed
        )
    return demo


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    # Local-only file access for stored observation images and exports.
    # The runtime dir follows PAVEGUARD_DB so a custom database location
    # (tests, QA, portable installs) can still serve its own evidence.
    _allowed = [str(REPO_ROOT / "data" / "paveguard")]
    _db_override = os.environ.get("PAVEGUARD_DB", "").strip()
    if _db_override:
        _allowed.append(str(Path(_db_override).expanduser().parent))
    build_demo().launch(allowed_paths=_allowed)
