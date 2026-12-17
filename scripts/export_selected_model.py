"""Export the selected PaveGuard classifier into ``models/`` for demo use.

Reads ``reports/experiments/comparison.json``, copies the selected primary-seed
run's model to ``models/model.keras`` and writes ``thresholds.json``,
``model_metadata.json`` and ``model-card.md`` with metrics taken directly from
the saved run artefacts.

Usage::

    python scripts/export_selected_model.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPARISON = REPO_ROOT / "reports" / "experiments" / "comparison.json"
RUNS = REPO_ROOT / "reports" / "experiments" / "runs"
MODELS = REPO_ROOT / "models"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
    selected = comparison["selection"]["selected_run"]
    if not selected:
        print("No selected run in comparison.json")
        return 1
    run_dir = RUNS / selected
    run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    thresholds = {
        name: float(metrics["thresholds"][name])
        for name in ("D00", "D10", "D20", "D40")
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    source_model = run_dir / "model.keras"
    destination_model = MODELS / "model.keras"
    shutil.copy2(source_model, destination_model)
    model_hash = sha256(destination_model)

    test = metrics["partitions"]["test"]["thresholds_tuned"]
    held = metrics["partitions"]["held_out"]["thresholds_tuned"]
    metadata = {
        "name": "PaveGuard Road-Damage Classifier",
        "framework": "TensorFlow/Keras Sequential",
        "architecture": run_info["config"]["architecture"],
        "seed": run_info["config"]["seed"],
        "selected_run": selected,
        "selection_rule": comparison["selection"]["rule"],
        "selection_fallback_used": comparison["selection"].get("fallback_used"),
        "model_file": "models/model.keras",
        "model_sha256": model_hash,
        "model_size_mb": run_info["model_size_mb"],
        "parameters": run_info["parameters"],
        "image_size": run_info["config"]["image_size"],
        "classes": ["D00", "D10", "D20", "D40"],
        "class_names": {
            "D00": "longitudinal crack",
            "D10": "transverse crack",
            "D20": "alligator crack",
            "D40": "pothole",
        },
        "thresholds": thresholds,
        "threshold_source": "validation F1 grid search, frozen before test evaluation",
        "in_country_test_macro_f1": test["macro_f1"],
        "held_out_macro_f1": held["macro_f1"],
        "inference_latency_ms_batch_1": run_info["inference_latency"]["batch_1"]["ms_per_image"],
        "tensorflow_version": run_info.get("tensorflow_version"),
        "keras_version": run_info.get("keras_version"),
        "dataset": {
            "name": "RDD2022",
            "doi": "10.6084/m9.figshare.21431547.v1",
            "licence": "CC BY-SA 4.0",
        },
        "scope": "Image-level multi-label classification only; no localisation, severity, cost or safety assessment.",
    }
    (MODELS / "thresholds.json").write_text(
        json.dumps(thresholds, indent=2), encoding="utf-8"
    )
    (MODELS / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    class_rows = [
        "| Class | Name | Precision | Recall | F1 | Threshold |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("D00", "D10", "D20", "D40"):
        entry = test["per_class"][name]
        class_rows.append(
            f"| {name} | {metadata['class_names'][name]} | "
            f"{entry['precision']:.3f} | {entry['recall']:.3f} | "
            f"{entry['f1']:.3f} | {thresholds[name]:.2f} |"
        )
    card = f"""# PaveGuard model card (selected classifier)

**Selected run:** `{selected}` · **Architecture:** `{metadata['architecture']}`
(**TensorFlow/Keras Sequential**) · **Seed:** {metadata['seed']}
**Model file:** `models/model.keras` ({metadata['model_size_mb']:.2f} MB, SHA-256 `{model_hash[:16]}…`)
**Parameters:** {metadata['parameters']['total_parameters']:,} total
({metadata['parameters']['trainable_parameters']:,} trainable; frozen transfer base where applicable)

## Intended use

Educational image-level screening of a road photograph for the **presence** of
the four RDD2022 damage classes (D00 longitudinal crack, D10 transverse crack,
D20 alligator crack, D40 pothole). The model outputs four independent
probabilities and thresholds; it does **not** draw boxes, measure severity or
cost, or decide whether a road is safe.

## Selected-run metrics (validation-tuned thresholds, frozen before test)

In-country test macro-F1: **{test['macro_f1']:.3f}** (micro-F1 {test['micro_f1']:.3f},
exact-match {test['exact_match']:.3f}, Hamming loss {test['hamming_loss']:.3f}).
Held-out Czech macro-F1: **{held['macro_f1']:.3f}** — a negative domain-shift
result, not evidence of cross-country reliability. Requirement thresholds and
shortfalls are recorded in `reports/experiments/comparison.md` and the CCP report.

| Class | Name | Precision | Recall | F1 | Threshold |
| --- | --- | ---: | ---: | ---: | ---: |
""" + "\n".join(class_rows[2:]) + f"""

Batch-1 CPU latency measured during the run: {metadata['inference_latency_ms_batch_1']:.1f} ms/image at 128×128.

## Data and licence

Derived from the official RDD2022 release (DOI `10.6084/m9.figshare.21431547.v1`),
licence **CC BY-SA 4.0**. The model is a derived artefact; retain attribution and
share-alike terms when redistributing.

## Limitations and misuse

- Classification only; it cannot localise damage or prioritise repairs.
- Trained on a five-subset RDD2022 extract (China_MotorBike, China_Drone,
  United_States, India, Czech held out); not validated worldwide.
- Held-out-country performance is poor; thresholds are calibrated on the
  in-country validation split and may not transfer.
- Not for legal, insurance, engineering, safety or government decisions.
  Independent student project; no government or SSA affiliation.
- Demo only: not a deployed service. Review predictions before acting.
"""
    (MODELS / "model-card.md").write_text(card, encoding="utf-8")
    print(f"Exported {selected} to {destination_model} ({metadata['model_size_mb']:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
