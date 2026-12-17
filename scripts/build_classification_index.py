"""Build the image-level multi-label index from the RDD2022 split manifest.

Usage::

    python scripts/build_classification_index.py \
        --root data/raw/RDD2022 \
        --manifest reports/research/split-manifest.json \
        --out reports/experiments/classification-index.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.labels import (  # noqa: E402
    CLASS_NAMES,
    PARTITIONS,
    TARGET_CLASSES,
    audit_records,
    build_split_records,
    write_index,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    records = build_split_records(args.root, args.manifest)
    for partition in PARTITIONS:
        if not records[partition]:
            print(
                f"ERROR: partition {partition!r} is empty; refusing to write an "
                "index that cannot be trained/evaluated.",
                file=sys.stderr,
            )
            return 1

    audit = audit_records(records)
    write_index(records, audit, args.out)
    print(f"Wrote {args.out}")
    print(
        f"Total images: {audit['total_images']} "
        f"(target classes {', '.join(TARGET_CLASSES)})"
    )
    print("| Partition | Images | Negatives | D00 | D10 | D20 | D40 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for partition in PARTITIONS:
        partition_audit = audit["partitions"][partition]
        positives = partition_audit["positives"]
        print(
            f"| {partition} | {partition_audit['images']} | "
            f"{partition_audit['negatives']} | "
            + " | ".join(str(positives[name]) for name in TARGET_CLASSES)
            + " |"
        )
    print("\nClass names:", json.dumps(CLASS_NAMES))
    print("\nPer-subset breakdown:")
    for partition in PARTITIONS:
        print(f"\n[{partition}]")
        for subset, counts in audit["partitions"][partition]["per_subset"].items():
            print(f"  {subset}: {counts}")
    print("\nLegacy boxes ignored:", audit["legacy_boxes_in_selected_partitions"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
