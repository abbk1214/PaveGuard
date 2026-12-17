"""Tests for classification metrics and architecture configuration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.evaluate import compute_metrics, tune_thresholds  # noqa: E402
from paveguard.classification.labels import TARGET_CLASSES  # noqa: E402


def test_tune_thresholds_recovers_separable_signal() -> None:
    y_true = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]])
    probabilities = np.array(
        [
            [0.90, 0.10, 0.85, 0.15],
            [0.10, 0.90, 0.20, 0.80],
            [0.80, 0.75, 0.25, 0.30],
            [0.20, 0.25, 0.70, 0.85],
        ]
    )
    thresholds = tune_thresholds(y_true, probabilities)
    assert set(thresholds) == set(TARGET_CLASSES)
    # Check that the tuned thresholds classify perfectly on this toy data.
    metrics = compute_metrics(y_true, probabilities, thresholds)
    assert metrics["macro_f1"] == 1.0
    assert metrics["exact_match"] == 1.0
    assert metrics["hamming_loss"] == 0.0
    assert metrics["micro_f1"] == 1.0


def test_metrics_count_multi_label_and_negative_errors() -> None:
    y_true = np.array([[1, 0, 0, 0], [0, 0, 0, 0]])
    probabilities = np.array([[0.9, 0.1, 0.1, 0.1], [0.8, 0.1, 0.1, 0.1]])
    thresholds = {"D00": 0.5, "D10": 0.5, "D20": 0.5, "D40": 0.5}
    metrics = compute_metrics(y_true, probabilities, thresholds)
    # D00: 1 TP + 1 FP; others have no positives and no predictions.
    with_zero_denominator = metrics["per_class"]["D00"]
    assert with_zero_denominator["tp"] == 1
    assert with_zero_denominator["fp"] == 1
    assert with_zero_denominator["precision"] == 0.5
    assert with_zero_denominator["recall"] == 1.0
    assert metrics["per_class"]["D10"]["tp"] == 0
    assert metrics["per_class"]["D40"]["tn"] == 2
    # One of the two images is exactly right, the other gets a false positive.
    assert metrics["exact_match"] == 0.5
    assert metrics["hamming_loss"] == 0.125
