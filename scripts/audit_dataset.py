"""Command-line dataset audit for the extracted RDD2022 tree.

Usage
-----
    python scripts/audit_dataset.py --root data/raw/RDD2022 \
        --hash-images --out reports/research/dataset-audit-output.json

The script prints a Markdown summary and writes the full result as JSON so
that the numbers in the dataset assessment can be regenerated at any time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.dataset_audit import (  # noqa: E402
    audit_dataset,
    cluster_scenes,
    format_audit_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory containing the extracted per-sub-dataset folders.",
    )
    parser.add_argument(
        "--hash-images",
        action="store_true",
        help="Compute SHA-256 and perceptual hashes (slow, needed for duplicate checks).",
    )
    parser.add_argument(
        "--hash-size",
        type=int,
        default=16,
        help="Perceptual-hash side length (default 16 -> 256-bit hash).",
    )
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Also count the annotation-free official test images.",
    )
    parser.add_argument(
        "--cluster-scenes",
        action="store_true",
        help="Cluster images into same-scene groups using perceptual hashes.",
    )
    parser.add_argument(
        "--cluster-threshold",
        type=int,
        default=8,
        help="Maximum Hamming distance for two images to share a scene cluster.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path for the JSON dump of the audit result.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.root.exists():
        print(f"Dataset root not found: {args.root}", file=sys.stderr)
        return 1

    audit = audit_dataset(
        args.root,
        hash_images=args.hash_images,
        hash_size=args.hash_size,
        include_test=args.include_test,
    )
    print(format_audit_report(audit))

    if args.cluster_scenes and not args.hash_images:
        print(
            "--cluster-scenes needs --hash-images: perceptual hashes are only "
            "computed when --hash-images is given.",
            file=sys.stderr,
        )
        return 1

    if args.cluster_scenes:
        assignments = cluster_scenes(
            audit["records"],
            threshold=args.cluster_threshold,
        )
        clusters: dict[str, int] = {}
        for cluster_id in assignments.values():
            clusters[cluster_id] = clusters.get(cluster_id, 0) + 1
        audit["scene_clusters"] = {
            "cluster_count": len(clusters),
            "images_in_multi_image_clusters": sum(
                count for count in clusters.values() if count > 1
            ),
            "largest_clusters": sorted(clusters.items(), key=lambda kv: -kv[1])[:15],
        }
        print()
        print(
            f"Scene clusters: {len(clusters)} "
            f"({audit['scene_clusters']['images_in_multi_image_clusters']} images "
            "belong to a cluster of more than one image)"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        serialisable = {key: value for key, value in audit.items() if key != "records"}
        args.out.write_text(json.dumps(serialisable, indent=2, default=str), encoding="utf-8")
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
