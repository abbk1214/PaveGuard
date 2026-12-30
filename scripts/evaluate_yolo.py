"""Evaluate PaveGuard YOLO weights on val / test / held-out country.

Standalone, read-only scoring: load a ``.pt``, run it over the committed
partitions and write a JSON summary with mAP50, mAP50-95, precision,
recall, per-class metrics, model size and warm single-image inference
speed. Used both after ``scripts/train_yolo.py`` and to re-score an
already-trained run without retraining.

The three splits are the same leakage-audited partitions the classifier
uses, so detector and classifier numbers are comparable:

* ``val``        — in-country validation (threshold/model selection)
* ``test``       — in-country test (unseen images)
* ``held_out``   — held-out country (Czech Republic) — domain shift

Nothing is tuned here. A split that cannot be evaluated raises instead of
being skipped, so a missing number can never be mistaken for a real one.

Usage
-----
    python scripts/evaluate_yolo.py \
        --weights reports/experiments/yolo/yolo11n_rdd2022_16ep512f060/weights/best.pt \
        --data data/yolo/data.yaml \
        --imgsz 512 \
        --out reports/experiments/yolo/yolo11n_rdd2022_16ep512f060/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.detection.evaluation import (  # noqa: E402
    DEFAULT_SPLITS,
    evaluate_weights,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--splits",
        default=",".join(DEFAULT_SPLITS),
        help="Comma-separated splits to score (default: val,test,held_out).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Where to write summary.json (default: next to the weights).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip confusion-matrix/PR-curve PNGs (faster).",
    )
    args = parser.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    out = args.out
    if out is None:
        out = args.weights.resolve().parent.parent / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    results = evaluate_weights(
        args.weights,
        args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        splits=splits,
        plots=not args.no_plots,
        project=None if args.no_plots else out.parent / "eval",
    )
    results["note"] = (
        "Ultralytics YOLO detector — object detection with bounding "
        "boxes, evaluated independently of the Baseline V1 image-level "
        "classifier. These are detection metrics, not classification "
        "metrics; the two models are not interchangeable."
    )

    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Weights: {results['weights']} ({results['weights_mb']} MB)")
    print(
        f"Single-image inference: {results['single_image_inference_ms']} ms "
        f"on device '{results['device']}' @ {args.imgsz}px"
    )
    for split, entry in results["splits"].items():
        print(
            f"  {split:9s} images={entry['images']:5d} "
            f"mAP50={entry['mAP50']:.3f} mAP50-95={entry['mAP50_95']:.3f} "
            f"P={entry['precision_mean']:.3f} R={entry['recall_mean']:.3f}"
        )
        for name, row in entry["per_class"].items():
            print(
                f"      {name}: P={row['precision']:.3f} "
                f"R={row['recall']:.3f} F1={row['f1']:.3f}"
            )
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
