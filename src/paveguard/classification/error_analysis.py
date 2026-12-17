"""Genuine failure-case extraction and error analysis for a trained classifier.

Failure cases are selected deterministically from the in-country test split
and the held-out country, using the validation-tuned thresholds. Each case
records the image path, country, true and predicted classes, probabilities,
and a category (false positive on a negative road, missed damage, missed
class in a multi-label photo, high-confidence mistake, held-out-country
mistake). A contact sheet and copies of the selected images are saved as
evidence for the report.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CLASSES, IMAGE_SIZE
from .evaluate import predict_probabilities
from .labels import records_from_index

import tensorflow as tf

KERAS = tf.keras


def _predicted_labels(
    probabilities: np.ndarray, thresholds: dict[str, float]
) -> list[list[str]]:
    labels: list[list[str]] = []
    for row in probabilities:
        labels.append(
            [
                name
                for index, name in enumerate(CLASSES)
                if row[index] >= thresholds[name]
            ]
        )
    return labels


def select_failure_cases(
    model: KERAS.Model,
    records: list[dict[str, Any]],
    thresholds: dict[str, float],
    *,
    image_size: int = IMAGE_SIZE,
    per_partition_count: int = 8,
) -> list[dict[str, Any]]:
    """Return a deterministic set of failure cases with probabilities."""
    probabilities = predict_probabilities(
        model, records, image_size=image_size
    )
    predicted_lists = _predicted_labels(probabilities, thresholds)
    cases: list[dict[str, Any]] = []

    for index, record in enumerate(records):
        truth = record["labels"]
        predicted = predicted_lists[index]
        if set(truth) == set(predicted):
            continue
        probs = {
            name: round(float(probabilities[index][class_index]), 4)
            for class_index, name in enumerate(CLASSES)
        }
        missed = sorted(set(truth) - set(predicted))
        extra = sorted(set(predicted) - set(truth))
        if not truth:
            category = "false_positive_on_negative"
            severity = max(probabilities[index])
        elif not predicted:
            category = "missed_all_damage"
            severity = max(probabilities[index])
        elif extra and missed:
            category = "wrong_class_and_missed"
            severity = max(probabilities[index])
        elif extra:
            category = "false_positive_class"
            severity = max(probabilities[index])
        else:
            category = "missed_class_in_multilabel"
            severity = max(probabilities[index])
        cases.append(
            {
                "relative_path": record["relative_path"],
                "subset": record["subset"],
                "true_labels": truth,
                "predicted_labels": predicted,
                "missed_labels": missed,
                "extra_labels": extra,
                "probabilities": probs,
                "category": category,
                "max_probability": round(float(severity), 4),
            }
        )

    if len(cases) < per_partition_count:
        return cases

    # Prefer a diverse mix: false positives on negatives, missed damage,
    # and partial multi-label mistakes, with higher probability errors first.
    cases.sort(
        key=lambda item: (
            {"false_positive_on_negative": 0, "missed_all_damage": 1}.get(
                item["category"], 2
            ),
            -item["max_probability"],
            item["relative_path"],
        )
    )
    desired = per_partition_count
    selected: list[dict[str, Any]] = []
    seen_categories: set[str] = set()
    for case in cases:
        if len(selected) >= desired:
            break
        if case["category"] not in seen_categories:
            selected.append(case)
            seen_categories.add(case["category"])
    for case in cases:
        if len(selected) >= desired:
            break
        if case not in selected:
            selected.append(case)
    return selected


def save_failure_evidence(
    cases: list[dict[str, Any]],
    *,
    dataset_root: Path,
    output_dir: Path,
    model_name: str,
) -> Path:
    """Copy failure images and render a labelled contact sheet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for index, case in enumerate(cases):
        source = dataset_root / case["relative_path"]
        destination = image_dir / f"{index:02d}_{source.name}"
        if source.is_file() and not destination.exists():
            shutil.copy2(source, destination)
        case["saved_image"] = str(destination.relative_to(output_dir))
        case["source_image"] = case["relative_path"]
        saved_paths.append(destination)

    if cases:
        columns = 3
        rows = int(np.ceil(len(cases) / columns))
        figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.6 * rows))
        axes = np.atleast_1d(axes).ravel()
        for axis, case, image_path in zip(axes, cases, saved_paths):
            if image_path.is_file():
                image = plt.imread(str(image_path))
                axis.imshow(image)
            else:
                axis.text(0.5, 0.5, "image unavailable", ha="center")
            axis.axis("off")
            probability_text = ", ".join(
                f"{name}:{value:.2f}" for name, value in case["probabilities"].items()
            )
            axis.set_title(
                f"{case['subset']} | true: {case['true_labels'] or ['none']} | "
                f"pred: {case['predicted_labels'] or ['none']}\n"
                f"{case['category']} | {probability_text}",
                fontsize=7.5,
            )
        for axis in axes[len(cases):]:
            axis.axis("off")
        figure.suptitle(
            f"{model_name} — failure cases (validation-tuned thresholds)", fontsize=11
        )
        figure.tight_layout()
        figure.savefig(output_dir / "failure_cases_sheet.png", dpi=160)
        plt.close(figure)

    (output_dir / "failure_cases.json").write_text(
        json.dumps(cases, indent=2), encoding="utf-8"
    )
    return output_dir


def generate_failure_cases(
    run_dir: Path,
    *,
    dataset_root: Path,
    index_path: Path,
    output_dir: Path,
    per_partition_count: int = 6,
) -> list[dict[str, Any]]:
    """Load a run and produce failure-case evidence for test and held-out."""
    run_dir = Path(run_dir)
    run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    config = run_info["config"]
    thresholds = {
        name: float(run_info["thresholds"][name]) for name in CLASSES
    }
    records = records_from_index(index_path, dataset_root)
    model = KERAS.models.load_model(str(run_dir / "model.keras"), compile=False)

    all_cases: list[dict[str, Any]] = []
    for partition in ("test", "held_out"):
        partition_cases = select_failure_cases(
            model,
            records[partition],
            thresholds,
            image_size=int(config["image_size"]),
            per_partition_count=per_partition_count,
        )
        for case in partition_cases:
            case["partition"] = partition
        all_cases.extend(partition_cases)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_failure_evidence(
        all_cases,
        dataset_root=dataset_root,
        output_dir=output_dir,
        model_name=config["architecture"],
    )
    return all_cases
