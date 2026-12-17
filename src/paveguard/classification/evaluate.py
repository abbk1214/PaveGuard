"""Threshold-calibrated multi-label evaluation for PaveGuard classifiers.

Protocol (frozen before test inspection)
----------------------------------------
1. Predict per-class probabilities on the **validation** partition.
2. Tune one probability threshold per class on validation to maximise that
   class's F1. Thresholds are saved and reused unchanged for the in-country
   test partition and the held-out country.
3. Report both default-threshold (0.5) and validation-tuned metrics, so the
   effect of threshold calibration is transparent.

Metrics: per-class precision, recall, F1, average precision and AUROC (where
both classes are present), macro-F1 over all four classes, micro-F1, exact
match (subset accuracy), Hamming loss, and label-wise TP/FP/FN/TN counts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sklearn.metrics import average_precision_score, roc_auc_score

from .data import BATCH_SIZE, CLASSES, IMAGE_SIZE, make_dataset
from .labels import records_from_index
from .models import ARCHITECTURES

KERAS = tf.keras


def predict_probabilities(
    model: KERAS.Model,
    records: Sequence[dict[str, Any]],
    *,
    image_size: int = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Return an ``(n_records, 4)`` probability matrix in record order."""
    if not records:
        return np.zeros((0, len(CLASSES)), dtype=np.float32)
    ds = make_dataset(
        records,
        image_size=image_size,
        batch_size=batch_size,
        training=False,
        seed=0,
        cache=False,
    )
    probabilities = model.predict(ds, verbose=0)
    return np.asarray(probabilities, dtype=np.float32).reshape(-1, len(CLASSES))


def targets_matrix(records: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray([record["target"] for record in records], dtype=np.float32).reshape(
        -1, len(CLASSES)
    )


def tune_thresholds(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    grid: Sequence[float] | None = None,
) -> dict[str, float]:
    """Choose one F1-maximising threshold per class on validation data."""
    if grid is None:
        grid = [round(0.05 + 0.05 * index, 2) for index in range(19)]
    thresholds: dict[str, float] = {}
    for class_index, name in enumerate(CLASSES):
        truth = y_true[:, class_index] > 0.5
        scores = probabilities[:, class_index]
        best_threshold = 0.5
        best_f1 = -1.0
        for threshold in grid:
            predicted = scores >= threshold
            tp = int(np.sum(predicted & truth))
            fp = int(np.sum(predicted & ~truth))
            fn = int(np.sum(~predicted & truth))
            denominator = 2 * tp + fp + fn
            f1 = (2 * tp / denominator) if denominator else 0.0
            # Prefer the threshold closest to 0.5 when F1 ties.
            if f1 > best_f1 + 1e-12 or (
                abs(f1 - best_f1) <= 1e-12
                and abs(threshold - 0.5) < abs(best_threshold - 0.5)
            ):
                best_f1 = f1
                best_threshold = float(threshold)
        thresholds[name] = best_threshold
    return thresholds


def binary_counts(
    y_true: np.ndarray, y_pred: np.ndarray, class_index: int
) -> dict[str, int]:
    truth = y_true[:, class_index] > 0.5
    predicted = y_pred[:, class_index] > 0.5
    return {
        "tp": int(np.sum(predicted & truth)),
        "fp": int(np.sum(predicted & ~truth)),
        "fn": int(np.sum(~predicted & truth)),
        "tn": int(np.sum(~predicted & ~truth)),
        "support": int(np.sum(truth)),
    }


def compute_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Compute label-wise and aggregate multi-label metrics."""
    threshold_vector = np.asarray(
        [thresholds[name] for name in CLASSES], dtype=np.float32
    )
    y_pred = (probabilities >= threshold_vector).astype(np.float32)

    per_class: dict[str, dict[str, Any]] = {}
    f1_values: list[float] = []
    for index, name in enumerate(CLASSES):
        counts = binary_counts(y_true, y_pred, index)
        tp, fp, fn, tn = (
            counts["tp"],
            counts["fp"],
            counts["fn"],
            counts["tn"],
        )
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1_values.append(f1)
        truth = y_true[:, index] > 0.5
        has_both = bool(truth.any() and (~truth).any())
        auroc = (
            float(roc_auc_score(truth, probabilities[:, index]))
            if has_both
            else None
        )
        ap = (
            float(average_precision_score(truth, probabilities[:, index]))
            if truth.any()
            else None
        )
        per_class[name] = {
            **counts,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "auroc": auroc,
            "average_precision": ap,
            "threshold": float(thresholds[name]),
        }

    tp_total = sum(entry["tp"] for entry in per_class.values())
    fp_total = sum(entry["fp"] for entry in per_class.values())
    fn_total = sum(entry["fn"] for entry in per_class.values())
    micro_precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
    micro_recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall)
        else 0.0
    )
    exact_match = float(np.mean(np.all(y_pred == (y_true > 0.5), axis=1)))
    hamming = float(np.mean(y_pred != (y_true > 0.5)))
    valid_aucs = [
        entry["auroc"] for entry in per_class.values() if entry["auroc"] is not None
    ]
    valid_aps = [
        entry["average_precision"]
        for entry in per_class.values()
        if entry["average_precision"] is not None
    ]
    return {
        "images": int(y_true.shape[0]),
        "per_class": per_class,
        "macro_f1": float(np.mean(f1_values)),
        "macro_precision": float(
            np.mean([entry["precision"] for entry in per_class.values()])
        ),
        "macro_recall": float(
            np.mean([entry["recall"] for entry in per_class.values()])
        ),
        "macro_auroc": float(np.mean(valid_aucs)) if valid_aucs else None,
        "macro_average_precision": float(np.mean(valid_aps)) if valid_aps else None,
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "exact_match": exact_match,
        "hamming_loss": hamming,
        "thresholds": dict(thresholds),
    }


def plot_training_curves(
    history: dict[str, list[float]], output_path: Path
) -> None:
    """Plot loss and accuracy/AUC curves for training and validation."""
    epochs = list(range(1, len(history.get("loss", [])) + 1))
    if not epochs:
        return
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    axes[0].plot(epochs, history["loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Binary cross-entropy loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    axes[1].plot(epochs, history.get("binary_accuracy", []), label="train")
    axes[1].plot(epochs, history.get("val_binary_accuracy", []), label="val")
    axes[1].set_title("Label accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)

    if "auc" in history and "val_auc" in history:
        axes[2].plot(epochs, history["auc"], label="train")
        axes[2].plot(epochs, history["val_auc"], label="val")
    axes[2].set_title("Multi-label AUC (training objective)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0.0, 1.0)

    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_per_class_metrics(metrics: dict[str, Any], output_path: Path) -> None:
    """Bar chart of per-class precision/recall/F1 on one partition."""
    names = list(CLASSES)
    precision = [metrics["per_class"][name]["precision"] for name in names]
    recall = [metrics["per_class"][name]["recall"] for name in names]
    f1 = [metrics["per_class"][name]["f1"] for name in names]
    positions = np.arange(len(names))
    width = 0.26
    figure, axis = plt.subplots(figsize=(6.4, 3.2))
    axis.bar(positions - width, precision, width, label="precision")
    axis.bar(positions, recall, width, label="recall")
    axis.bar(positions + width, f1, width, label="F1")
    axis.set_xticks(positions)
    axis.set_xticklabels(names)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Score")
    axis.set_title("Per-class metrics (validation-tuned thresholds)")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_confusion_counts(metrics: dict[str, Any], output_path: Path) -> None:
    """Plot label-wise 2x2 confusion counts for all four classes."""
    figure, axes = plt.subplots(1, len(CLASSES), figsize=(11, 2.8))
    for axis, name in zip(np.atleast_1d(axes), CLASSES):
        entry = metrics["per_class"][name]
        matrix = np.array([[entry["tn"], entry["fp"]], [entry["fn"], entry["tp"]]])
        axis.imshow(matrix, cmap="Greens", vmin=0, vmax=max(1, matrix.max()))
        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=10,
                )
        axis.set_xticks([0, 1], ["neg", "pos"])
        axis.set_yticks([0, 1], ["neg", "pos"])
        axis.set_xlabel("predicted")
        axis.set_title(f"{name} ({CLASS_NAMES.get(name, '')})", fontsize=9)
    axes[0].set_ylabel("actual")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


CLASS_NAMES = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
}


def evaluate_run(
    run_dir: Path,
    *,
    dataset_root: Path,
    index_path: Path,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Evaluate a saved run on validation, in-country test and held-out country."""
    run_dir = Path(run_dir)
    run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    config = run_info["config"]
    thresholds_applied = run_info.get("thresholds")

    records = records_from_index(index_path, dataset_root)
    architecture = config["architecture"]
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture in run.json: {architecture}")

    # Load the exact sequential model that was serialised (including its
    # embedded preprocessing layers) rather than rebuilding it.
    model = KERAS.models.load_model(str(run_dir / "model.keras"), compile=False)

    probabilities: dict[str, np.ndarray] = {}
    targets: dict[str, np.ndarray] = {}
    prediction_seconds: dict[str, float] = {}
    for partition in ("val", "test", "held_out"):
        t0 = time.perf_counter()
        probabilities[partition] = predict_probabilities(
            model, records[partition], image_size=int(config["image_size"])
        )
        prediction_seconds[partition] = float(time.perf_counter() - t0)
        targets[partition] = targets_matrix(records[partition])

    if thresholds_applied is None:
        thresholds = tune_thresholds(targets["val"], probabilities["val"])
    else:
        thresholds = {name: float(thresholds_applied[name]) for name in CLASSES}

    default_thresholds = {name: 0.5 for name in CLASSES}
    results: dict[str, Any] = {
        "architecture": architecture,
        "seed": int(config["seed"]),
        "thresholds": thresholds,
        "threshold_source": (
            "validation F1 grid search (frozen before test evaluation)"
        ),
        "prediction_seconds": prediction_seconds,
        "partitions": {},
    }
    for partition in ("val", "test", "held_out"):
        results["partitions"][partition] = {
            "thresholds_tuned": compute_metrics(
                targets[partition], probabilities[partition], thresholds
            ),
            "thresholds_0_5": compute_metrics(
                targets[partition], probabilities[partition], default_thresholds
            ),
        }

    run_info["thresholds"] = thresholds
    (run_dir / "run.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    if save_plots:
        plot_training_curves(run_info["history"], run_dir / "curves.png")
        for partition in ("test", "held_out"):
            plot_per_class_metrics(
                results["partitions"][partition]["thresholds_tuned"],
                run_dir / f"per_class_f1_{partition}.png",
            )
            plot_confusion_counts(
                results["partitions"][partition]["thresholds_tuned"],
                run_dir / f"confusion_{partition}.png",
            )
    return results
