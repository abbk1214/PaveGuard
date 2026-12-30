"""Export the improved V2 classifier into ``models/v2/`` — never into ``models/``.

The frozen baseline (``models/model.keras``) is the MVP deliverable and is
never touched by this script. V2 is a **separately versioned** artefact so the
demo can offer both and state the trade-off honestly.

Everything written here is copied verbatim from the run directory: metrics
come from ``metrics.json``, thresholds come from the validation-only grid
search recorded there, and the SHA-256 is computed from the copied file.

Usage::

    python scripts/export_v2_model.py \
        --run reports/experiments/runs/efficientnet_b0_v2_seed20241208
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = (
    REPO_ROOT
    / "reports"
    / "experiments"
    / "runs"
    / "efficientnet_b0_v2_seed20241208"
)
BASELINE_MODEL = REPO_ROOT / "models" / "model.keras"
OUT_DIR = REPO_ROOT / "models" / "v2"
CLASSES = ("D00", "D10", "D20", "D40")

CLASS_NAMES = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_DIR,
        help="Destination directory (must not be models/ itself).",
    )
    args = parser.parse_args()

    run_dir: Path = args.run
    out_dir: Path = args.out
    if not (run_dir / "run.json").is_file():
        print(f"Missing {run_dir / 'run.json'}")
        return 1
    if not (run_dir / "model.keras").is_file():
        print(f"Missing {run_dir / 'model.keras'}")
        return 1

    # Hard guard: this script must never write the baseline artefacts.
    if out_dir.resolve() == (REPO_ROOT / "models").resolve():
        print("Refusing to export V2 over the baseline models/ directory.")
        return 1

    baseline_before = (
        sha256(BASELINE_MODEL) if BASELINE_MODEL.is_file() else None
    )

    run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    model_out = out_dir / "model.keras"
    shutil.copy2(run_dir / "model.keras", model_out)
    model_hash = sha256(model_out)

    test = metrics["partitions"]["test"]["thresholds_tuned"]
    held = metrics["partitions"]["held_out"]["thresholds_tuned"]
    val = metrics["partitions"]["val"]["thresholds_tuned"]
    thresholds = {name: float(metrics["thresholds"][name]) for name in CLASSES}

    metadata = {
        "name": "PaveGuard Road-Damage Classifier V2",
        "framework": "TensorFlow/Keras Sequential",
        "architecture": run_info["config"]["architecture"],
        "seed": run_info["config"]["seed"],
        "model_version": run_info["model_version"],
        "selected_run": run_dir.name,
        "role": (
            "Optional higher-accuracy variant. The frozen baseline V1 in "
            "models/model.keras remains the default and is untouched."
        ),
        "model_file": "models/v2/model.keras",
        "model_sha256": model_hash,
        "model_size_mb": run_info["model_size_mb"],
        "parameters": run_info["parameters"],
        "image_size": int(run_info["config"]["image_size"]),
        "classes": list(CLASSES),
        "class_names": CLASS_NAMES,
        "thresholds": thresholds,
        "threshold_source": metrics["threshold_source"],
        "training": {
            "batch_size": run_info["config"]["batch_size"],
            "phase_a_epochs": run_info["config"]["phase_a_epochs"],
            "phase_b_epochs": run_info["config"]["phase_b_epochs"],
            "head_learning_rate": run_info["config"]["head_learning_rate"],
            "finetune_learning_rate": run_info["config"]["finetune_learning_rate"],
            "class_balanced_sample_weights": run_info.get("class_positive_weights"),
            "augmentation": run_info["config"]["augment"],
            "cache_train": run_info["config"]["cache_train"],
            "training_minutes": run_info["training_seconds"] / 60.0,
            "tensorflow_version": run_info["tensorflow_version"],
            "keras_version": run_info["keras_version"],
        },
        "metrics": {
            "val_macro_f1": val["macro_f1"],
            "in_country_test_macro_f1": test["macro_f1"],
            "in_country_test_macro_precision": test["macro_precision"],
            "in_country_test_macro_recall": test["macro_recall"],
            "in_country_test_min_class_f1": min(
                test["per_class"][name]["f1"] for name in CLASSES
            ),
            "in_country_test_min_class_recall": min(
                test["per_class"][name]["recall"] for name in CLASSES
            ),
            "held_out_macro_f1": held["macro_f1"],
            "held_out_macro_precision": held["macro_precision"],
            "held_out_macro_recall": held["macro_recall"],
            "inference_latency_ms_batch_1": run_info["inference_latency"][
                "batch_1"
            ]["ms_per_image"],
        },
        "baseline_comparison": {
            "baseline_model_version": "baseline-v1:efficientnet_b0_seed20241208",
            "baseline_in_country_test_macro_f1": 0.6238454925401106,
            "baseline_held_out_macro_f1": 0.184781641520888,
            "baseline_model_size_mb": 16.317,
            "baseline_inference_latency_ms_batch_1": 21.62097812470165,
            "v2_minus_baseline_test_macro_f1": (
                test["macro_f1"] - 0.6238454925401106
            ),
            "v2_minus_baseline_held_out_macro_f1": (
                held["macro_f1"] - 0.184781641520888
            ),
            "source": "reports/experiments/comparison.md",
        },
        "limitations": [
            "Held-out-country macro-F1 remains far below the in-country "
            "figure; cross-country generalisation is not solved.",
            "Larger and slower than baseline V1 (see model_size_mb and "
            "inference_latency_ms_batch_1).",
            "Image-level multi-label classification only — no localisation, "
            "severity, cost or safety assessment.",
        ],
        "dataset": {
            "name": "RDD2022",
            "doi": "10.6084/m9.figshare.21431547.v1",
            "licence": "CC BY-SA 4.0",
        },
    }
    (out_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "thresholds.json").write_text(
        json.dumps(thresholds, indent=2) + "\n", encoding="utf-8"
    )

    baseline_after = sha256(BASELINE_MODEL) if BASELINE_MODEL.is_file() else None
    print(f"Exported V2 -> {model_out.relative_to(REPO_ROOT)} ({model_hash[:12]}…)")
    print(f"  image_size  : {metadata['image_size']} px")
    print(f"  thresholds  : {thresholds}")
    print(f"  test macro-F1: {test['macro_f1']:.4f}  held-out: {held['macro_f1']:.4f}")
    print(f"  baseline untouched: {baseline_before == baseline_after}")
    return 0 if baseline_before == baseline_after else 1


if __name__ == "__main__":
    raise SystemExit(main())
