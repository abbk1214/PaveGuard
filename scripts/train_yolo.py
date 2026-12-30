"""Train and evaluate Ultralytics YOLO detectors on RDD2022 (P4/P5).

Separate object-detection pipeline — the image-level classifier is never
involved here, and classifier outputs are never drawn as boxes.

* Data: the leakage-audited partitions produced by ``scripts/voc_to_yolo.py``
  (identical image sets to the classifier's train/val/test/held_out).
* Trains sequentially (GPU is shared with the desktop): each model gets its
  own run directory under ``reports/experiments/yolo/``.
* After training, evaluates **val / in-country test / held-out country**
  with mAP50, mAP50-95, precision, recall, per-class metrics, and measures
  single-image inference speed. Writes ``summary.json`` in each run dir.

Usage
-----
    python scripts/train_yolo.py \
        --data data/yolo/data.yaml \
        --models yolo11n,yolo11s \
        --epochs 60 --imgsz 640 \
        --project reports/experiments/yolo

Budget note: on the 4 GB GTX 1650 of this host a full 60-epoch run at
640 px measures ~62 min/epoch (~62 h per model), so the delivered runs use
``--imgsz 512 --fraction 0.6`` — the exact budget of every run is recorded
in ``reports/experiments/yolo/comparison.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# One shared scoring implementation for training and standalone
# evaluation — see paveguard.detection.evaluation.
from paveguard.detection.evaluation import evaluate_weights  # noqa: E402


def train_one(
    model_name: str,
    data_yaml: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    project: Path,
    seed: int,
    patience: int,
    fraction: float = 1.0,
) -> dict[str, Any]:
    from ultralytics import YOLO

    run_name = f"{model_name}_rdd2022"
    print(f"\n=== Training {model_name} ({epochs} epochs @ {imgsz}, batch {batch}) ===")
    model = YOLO(f"{model_name}.pt")  # auto-downloads ImageNet/COCO weights
    # ``project`` must be absolute: ultralytics prefixes a relative project
    # with ``runs/detect/``, which would scatter the artefacts outside
    # ``reports/experiments/yolo``.
    train_results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=2,
        seed=seed,
        patience=patience,
        fraction=fraction,
        amp=True,
        cache=False,
        project=str(Path(project).resolve()),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )
    run_dir = Path(train_results.save_dir)
    print(f"Training artefacts: {run_dir}")

    weights = run_dir / "weights" / "best.pt"
    # Score every partition (identical splits to the classifier) with the
    # same helper the standalone evaluation script uses.
    evaluation = evaluate_weights(
        weights,
        data_yaml,
        imgsz=imgsz,
        batch=max(1, batch // 2),
        plots=True,
        project=run_dir / "eval",
    )
    for split, entry in evaluation["splits"].items():
        print(
            f"  {split:9s}: mAP50={entry['mAP50']:.3f} "
            f"mAP50-95={entry['mAP50_95']:.3f} "
            f"P={entry['precision_mean']:.3f} "
            f"R={entry['recall_mean']:.3f}"
        )

    summary = {
        "model": model_name,
        "epochs_requested": epochs,
        "epochs_completed": int(train_results.epoch or epochs),
        "imgsz": imgsz,
        "batch": batch,
        "fraction": fraction,
        "seed": seed,
        "patience": patience,
        "run_dir": str(run_dir),
        "dataset": str(data_yaml),
        **evaluation,
        "note": (
            "Detector pipeline (Ultralytics YOLO) — evaluated independently "
            "of the Baseline V1 image-level classifier."
        ),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Wrote {run_dir / 'summary.json'}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", default="yolo11n,yolo11s")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--batch",
        default="auto",
        help="'auto' (n=16, s=8 for the 4 GB GPU) or a single integer.",
    )
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20241208)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Fraction of the training split to use (GPU budget control).",
    )
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated subset of models to train (skip completed ones).",
    )
    args = parser.parse_args()

    requested = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.only:
        skip = {m.strip() for m in args.only.split(",") if m.strip()}
        requested = [m for m in requested if m not in skip]

    summaries = []
    for model_name in requested:
        batch = 16 if model_name.endswith("n") else 8 if args.batch == "auto" else int(args.batch)
        if args.batch != "auto":
            batch = int(args.batch)
        summaries.append(
            train_one(
                model_name, args.data, args.epochs, args.imgsz, batch,
                args.project, args.seed, args.patience, args.fraction,
            )
        )

    combined = args.project / "comparison.json"
    combined.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"Wrote {combined}")
    for s in summaries:
        print(
            f"{s['model']:10s} size={s['weights_mb']} MB "
            f"speed={s['single_image_inference_ms']} ms "
            f"test mAP50={s['splits']['test']['mAP50']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
