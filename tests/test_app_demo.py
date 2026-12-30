"""Tests for the PaveGuard Gradio demo (`app/app.py`).

These tests exercise the real selected model (loaded once and cached) and
the committed gallery assets. They verify input validation, real inference,
ground-truth separation, error sanitisation and preservation of the frozen
thresholds and class order.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

_APP_PATH = REPO_ROOT / "app" / "app.py"
_spec = importlib.util.spec_from_file_location("paveguard_demo_app", _APP_PATH)
app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(app)

CLASSES = ("D00", "D10", "D20", "D40")
EXPECTED_THRESHOLDS = {"D00": 0.5, "D10": 0.3, "D20": 0.2, "D40": 0.25}
SAMPLES = REPO_ROOT / "data" / "samples" / "classification"


# ---------------------------------------------------------------------------
# Model bundle and frozen configuration
# ---------------------------------------------------------------------------


def test_bundle_loads_and_is_cached() -> None:
    first = app.load_bundle()
    second = app.load_bundle()
    assert first is second, "model bundle must be loaded once and reused"
    model, thresholds, metadata = first
    assert model is not None
    assert metadata["architecture"] == "efficientnet_b0"
    assert metadata["seed"] == 20241208


def test_thresholds_and_class_order_preserved() -> None:
    _, thresholds, metadata = app.load_bundle()
    assert thresholds == EXPECTED_THRESHOLDS
    assert metadata["classes"] == list(CLASSES)
    assert tuple(app.CLASSES) == CLASSES


def test_startup_error_is_reported_not_raised_without_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A corrupt model produces a clear, non-path-leaking startup message."""
    saved_bundle, saved_error = app._BUNDLE, app._STARTUP_ERROR
    monkeypatch.setattr(
        app,
        "load_saved_model",
        lambda _p: (_ for _ in ()).throw(OSError("corrupt zip central directory")),
    )
    app._BUNDLE, app._STARTUP_ERROR = None, None
    try:
        with pytest.raises(RuntimeError) as excinfo:
            app.load_bundle()
        message = str(excinfo.value)
        assert "could not be loaded" in message
        assert "export_selected_model" in message
        assert "/home/" not in message
    finally:
        app._BUNDLE, app._STARTUP_ERROR = saved_bundle, saved_error


# ---------------------------------------------------------------------------
# Sample gallery: assets and verified ground truth
# ---------------------------------------------------------------------------


def test_gallery_covers_classes_negative_and_difficult() -> None:
    gallery = app.load_gallery()
    assert len(gallery) >= 8, "gallery should hold 5 samples + 3 difficult cases"
    for item in gallery:
        assert Path(item["path"]).is_file(), item["path"]
        assert set(item["labels"]) <= set(CLASSES), item["labels"]
        assert item["caption"] and item["source"]

    label_sets = {tuple(item["labels"]) for item in gallery}
    # one example per single class, plus a negative
    for name in CLASSES:
        assert (name,) in label_sets, f"missing single-class example for {name}"
    assert () in label_sets, "missing negative example"
    # multi-label and held-out (all four classes) difficult examples
    assert any(len(labels) >= 2 for labels in label_sets), "missing multi-label example"
    assert tuple(CLASSES) in label_sets, "missing all-four-classes held-out example"


def test_gallery_ground_truth_matches_committed_manifest() -> None:
    manifest = json.loads((SAMPLES / "MANIFEST.json").read_text(encoding="utf-8"))
    expected = {
        entry["file"]: list(entry["labels"]) for entry in manifest["samples"]
    }
    gallery = app.load_gallery()
    sample_items = {
        Path(item["path"]).name: item["labels"]
        for item in gallery
        if Path(item["path"]).parent == SAMPLES
    }
    assert sample_items == expected


def test_gallery_ground_truth_matches_failure_record() -> None:
    cases = json.loads(app.FAILURE_RECORD.read_text(encoding="utf-8"))
    by_image = {case["saved_image"]: case for case in cases}
    gallery = app.load_gallery()
    difficult = [
        item for item in gallery if Path(item["path"]).parent.name == "images"
    ]
    assert difficult, "difficult gallery examples missing"
    for item in difficult:
        relative = f"images/{Path(item['path']).name}"
        assert by_image[relative]["true_labels"] == item["labels"]


# ---------------------------------------------------------------------------
# Real inference through the app entry point
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sample_name",
    [
        "01_negative_China_Drone_000023.jpg",
        "02_D10_China_Drone_000000.jpg",
        "03_D00_China_Drone_000007.jpg",
        "04_D20_China_Drone_000012.jpg",
        "05_D40_China_Drone_000048.jpg",
    ],
)
def test_real_inference_on_every_sample(sample_name: str) -> None:
    path = SAMPLES / sample_name
    summary, bars, truth, info = app.analyze_image(str(path), None)
    # four probability rows with thresholds and text status
    for name in CLASSES:
        assert f"<strong>{name}</strong>" in bars
        assert "threshold" in bars
    assert bars.count("above threshold") + bars.count("below threshold") == 4
    assert "Measured inference time" in info
    assert "sigmoid" in info
    # summary is either flagged classes or the exact all-zero wording
    flagged = "Model prediction:" in summary and "flags" in summary
    all_zero = summary == app.ALL_ZERO_MESSAGE
    assert flagged or all_zero, summary
    # no ground truth supplied for a plain upload
    assert "not available for user-uploaded images" in truth


def test_all_zero_wording_is_exact() -> None:
    """A confident negative must say 'No damage class detected'.

    The old phrasing ("no target damage category was flagged ... does not
    establish that road is clean or safe") was replaced because the
    requirement is to never imply the road is clear. This string is
    asserted exactly so a regression cannot quietly reintroduce the old
    wording.
    """
    result = {
        "predicted_classes": [],
        "probabilities": {name: 0.01 for name in CLASSES},
        "thresholds": dict(EXPECTED_THRESHOLDS),
    }
    summary, _, _, _ = app.format_outputs(result, 12.0, {}, None)
    assert summary == (
        "**No damage class detected.** None of the four supported classes "
        "reached its validation-tuned threshold, so nothing is flagged. "
        "That is a statement about this model on this image only — a "
        "prediction can be wrong, so always inspect the road before "
        "drawing any conclusion about it."
    )
    assert summary == app.ALL_ZERO_MESSAGE
    # Never claim the road is clear, clean or safe.
    lowered = summary.lower()
    for banned in ("road is clear", "road is clean", "road is safe",
                   "no damage found", "road condition: good"):
        assert banned not in lowered


def test_near_threshold_result_is_flagged_as_uncertain() -> None:
    """A probability within 0.10 of its threshold must not read as a clean
    negative — it is reported as 'Uncertain — manual review recommended'."""
    result = {
        "predicted_classes": [],
        # D20 sits 0.02 below its 0.20 threshold: a genuine near-miss.
        "probabilities": {"D00": 0.01, "D10": 0.05, "D20": 0.18, "D40": 0.01},
        "thresholds": dict(EXPECTED_THRESHOLDS),
    }
    summary, _, _, _ = app.format_outputs(result, 12.0, {}, None)
    assert summary.startswith("**Uncertain — manual review recommended.**")
    assert "**D20**" in summary
    assert "manual review" in summary
    # ...and it must still not claim the road is clear.
    assert "clear" not in summary.lower()


def test_ground_truth_shown_separately_for_gallery_item() -> None:
    gallery = app.load_gallery()
    item = next(entry for entry in gallery if entry["labels"] == ["D10"])
    gt = {"labels": item["labels"], "source": item["source"]}
    summary, bars, truth, info = app.analyze_image(item["path"], gt)
    assert "Ground truth (verified)" in truth
    assert "**D10** (transverse crack)" in truth
    assert "Model prediction:" in truth
    assert "Agreement with the annotation" in truth
    # ground truth must never be merged into the model summary
    assert "Ground truth" not in summary


def test_app_probabilities_match_recorded_failure_case() -> None:
    """Same model + same preprocessing must reproduce recorded predictions."""
    from paveguard.classification.predict import (
        predict_array,
        preprocess_image_bytes,
    )

    cases = json.loads(app.FAILURE_RECORD.read_text(encoding="utf-8"))
    case = next(
        c for c in cases if c["saved_image"] == "images/04_United_States_003071.jpg"
    )
    path = app.FAILURE_RECORD.parent / case["saved_image"]
    model, thresholds, _ = app.load_bundle()
    batch = preprocess_image_bytes(path.read_bytes(), image_size=app.IMAGE_SIZE)
    result = predict_array(model, batch, thresholds)
    assert result["predicted_classes"] == case["predicted_labels"]
    for name in CLASSES:
        assert abs(result["probabilities"][name] - case["probabilities"][name]) < 0.02


# ---------------------------------------------------------------------------
# Input validation and error sanitisation
# ---------------------------------------------------------------------------


def test_invalid_inputs_return_clear_messages(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    text = tmp_path / "notes.txt"
    text.write_bytes(b"this is not an image")
    oversized = tmp_path / "big.jpg"
    oversized.write_bytes(b"0" * (21 * 1024 * 1024))

    assert "No image supplied" in app.analyze_image(None, None)[0]
    assert "could not be read" in app.analyze_image(str(tmp_path / "missing.jpg"), None)[0]
    assert "is empty" in app.analyze_image(str(empty), None)[0]
    assert "not a readable image" in app.analyze_image(str(text), None)[0]
    assert "larger than 20 MB" in app.analyze_image(str(oversized), None)[0]
    for bad in (None, str(tmp_path / "missing.jpg"), str(empty), str(text), str(oversized)):
        _, bars, _, _ = app.analyze_image(bad, None)
        assert bars == "", "invalid input must never produce probability bars"


def test_inference_errors_do_not_leak_paths(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*_args: object, **_kwargs: object) -> dict:
        raise RuntimeError("secret path /home/abbk/Projects/DLLPRO/models leaked")

    monkeypatch.setattr(app, "predict_array", boom)
    with caplog.at_level("ERROR", logger="paveguard.demo"):
        summary, bars, _, _ = app.analyze_image(
            str(SAMPLES / "03_D00_China_Drone_000007.jpg"), None
        )
    assert "/home/" not in summary
    assert "RuntimeError" in summary
    assert "console" in summary
    assert bars == ""
    assert any("Inference failed" in record.getMessage() for record in caplog.records)


def test_demo_builds_without_launching() -> None:
    demo = app.build_demo()
    assert demo is not None
    assert type(demo).__name__ == "Blocks"
