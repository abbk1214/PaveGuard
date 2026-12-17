"""Train one PaveGuard TensorFlow/Keras classification candidate.

Example::

    python scripts/train_classifier.py \
        --architecture mobilenet_v2 --seed 20241208 \
        --root data/raw/RDD2022 \
        --index reports/experiments/classification-index.json \
        --out reports/experiments/runs/mobilenet_v2_seed20241208
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.models import ARCHITECTURES  # noqa: E402
from paveguard.classification.train import TrainConfig, train_candidate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", required=True, choices=sorted(ARCHITECTURES))
    parser.add_argument("--seed", type=int, default=20241208)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    config = TrainConfig(
        architecture=args.architecture,
        seed=args.seed,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        dropout=args.dropout,
        augment=not args.no_augment,
        patience=args.patience,
    )
    train_candidate(
        config,
        dataset_root=args.root,
        index_path=args.index,
        run_dir=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
