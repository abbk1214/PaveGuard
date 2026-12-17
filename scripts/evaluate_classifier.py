"""Evaluate a trained PaveGuard classifier and generate failure-case evidence.

Usage::

    python scripts/evaluate_classifier.py \
        --run reports/experiments/runs/mobilenet_v2_seed20241208 \
        --root data/raw/RDD2022 \
        --index reports/experiments/classification-index.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.error_analysis import generate_failure_cases  # noqa: E402
from paveguard.classification.evaluate import evaluate_run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument(
        "--failures",
        action="store_true",
        help="Also extract failure cases and a contact sheet.",
    )
    parser.add_argument(
        "--failure-count",
        type=int,
        default=6,
        help="Failure cases per partition (test, held_out).",
    )
    args = parser.parse_args()

    results = evaluate_run(args.run, dataset_root=args.root, index_path=args.index)
    print(f"Architecture: {results['architecture']} (seed {results['seed']})")
    print("Thresholds:", results["thresholds"])
    for partition in ("val", "test", "held_out"):
        tuned = results["partitions"][partition]["thresholds_tuned"]
        default = results["partitions"][partition]["thresholds_0_5"]
        print(
            f"{partition:8s}: images={tuned['images']:4d} "
            f"macro_f1={tuned['macro_f1']:.4f} "
            f"micro_f1={tuned['micro_f1']:.4f} "
            f"exact_match={tuned['exact_match']:.4f} "
            f"hamming={tuned['hamming_loss']:.4f} "
            f"(at 0.5: macro_f1={default['macro_f1']:.4f})"
        )
        for name, entry in tuned["per_class"].items():
            print(
                f"    {name}: P={entry['precision']:.3f} R={entry['recall']:.3f} "
                f"F1={entry['f1']:.3f} TP={entry['tp']} FP={entry['fp']} "
                f"FN={entry['fn']} TN={entry['tn']}"
            )

    if args.failures:
        output_dir = args.run / "failure_cases"
        cases = generate_failure_cases(
            args.run,
            dataset_root=args.root,
            index_path=args.index,
            output_dir=output_dir,
            per_partition_count=args.failure_count,
        )
        print(
            f"Wrote {len(cases)} failure cases to {output_dir} "
            f"({json.dumps([case['category'] for case in cases])})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
