"""Build the committed split manifest for every experiment in the study.

This is the script that produces the artefact the Week 2/3 results are
measured against: a deterministic partition of the released RDD2022 training
images into ``train`` / ``val`` / ``test`` plus a held-out country.

The pipeline is exactly the one described in
``reports/research/dataset-assessment.md`` §5.1:

1. **audit** the extracted tree (per-image boxes, hashes, perceptual hashes);
2. **cluster** the images into reconstructed scenes (perceptual hashing);
3. **confirm** the clusters on the actual pixels (normalised cross-correlation);
4. **group** the images by cluster;
5. **split** the clusters, scrubbing byte-identical duplicates, matching the
   negative-image fraction per sub-dataset, and holding one country out;
6. **write** the manifest to JSON.

Usage
-----
    python scripts/build_split_manifest.py \
        --root data/raw/RDD2022 \
        --out reports/research/split-manifest.json

The script needs the *image* corpus (it hashes pixels), so it is a Week 2
step; the Week 1 deliverables do not include a manifest. It is included in
Week 1 so that the split design is executable and reviewable rather than a
description only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.config import SplitPolicy  # noqa: E402
from paveguard.dataset_audit import (  # noqa: E402
    audit_dataset,
    cluster_scenes,
    confirm_clusters_with_ncc,
)
from paveguard.splits import (  # noqa: E402
    build_splits,
    group_files,
    scrub_exact_duplicates,
    summarise_manifest,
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
        "--out",
        type=Path,
        default=REPO_ROOT / "reports" / "research" / "split-manifest.json",
        help="Where to write the split manifest.",
    )
    parser.add_argument(
        "--hash-size",
        type=int,
        default=16,
        help="Perceptual-hash side length (default 16 -> 256-bit hash).",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=SplitPolicy.phash_cluster_threshold,
        help="Maximum Hamming distance for two images to share a scene cluster.",
    )
    parser.add_argument(
        "--ncc-threshold",
        type=float,
        default=SplitPolicy.ncc_confirmation_threshold,
        help="Minimum normalised cross-correlation that confirms a scene cluster.",
    )
    parser.add_argument(
        "--skip-ncc",
        action="store_true",
        help=(
            "Skip the pixel-level cluster confirmation. This is faster but "
            "leaves perceptual-hash false merges in the split, so the "
            "resulting manifest is NOT the one the study reports."
        ),
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=SplitPolicy.min_cluster_size,
        help="Clusters smaller than this are split into singleton groups.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SplitPolicy.seed,
        help="Random seed for the cluster assignment.",
    )
    parser.add_argument(
        "--held-out-country",
        default=SplitPolicy.held_out_country,
        help="Country held out entirely for the cross-country evaluation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.root.exists():
        print(f"Dataset root not found: {args.root}", file=sys.stderr)
        return 1

    policy = SplitPolicy(
        held_out_country=args.held_out_country,
        seed=args.seed,
        phash_cluster_threshold=args.phash_threshold,
        ncc_confirmation_threshold=args.ncc_threshold,
        min_cluster_size=args.min_cluster_size,
    )

    print(f"Auditing {args.root} (this hashes every image; it takes a while)...")
    audit = audit_dataset(args.root, hash_images=True, hash_size=args.hash_size)
    records = audit["records"]
    print(
        f"  {audit['total_images']} images, "
        f"{audit['total_target_instances']} target-class instances"
    )

    print("Clustering scenes by perceptual hash...")
    assignments = cluster_scenes(
        records,
        threshold=args.phash_threshold,
        min_cluster_size=policy.min_cluster_size,
    )
    cluster_count = len(set(assignments.values()))
    print(f"  {cluster_count} perceptual-hash clusters")

    if not args.skip_ncc:
        print("Confirming clusters with pixel-level NCC...")
        assignments = confirm_clusters_with_ncc(
            assignments,
            records,
            ncc_threshold=args.ncc_threshold,
        )
        cluster_count = len(set(assignments.values()))
        print(f"  {cluster_count} clusters after NCC confirmation")

    # Rule R5 — scrub byte-identical images before the split is built. The
    # keys must be the *same* root-relative paths used for the groups below,
    # otherwise the scrub is a silent no-op that the manifest still reports
    # as applied.
    root = args.root.resolve()

    def relative_path(record) -> str:
        return record.path.resolve().relative_to(root).as_posix()

    digests = {
        relative_path(record): record.sha256
        for record in records
        if record.sha256 is not None
    }
    _, dropped = scrub_exact_duplicates(digests)
    dropped_paths = set(dropped)
    if dropped_paths:
        print(f"  scrubbing {len(dropped_paths)} byte-identical duplicate(s)")

    # Group by cluster, keyed by the path relative to the dataset root so the
    # manifest stays portable between machines.
    cluster_records = []
    for record in records:
        if record.stem not in assignments:
            continue
        cluster_records.append((assignments[record.stem], relative_path(record)))

    groups = group_files(cluster_records)

    # A "negative" is an image with no target-class box — the same definition
    # the split policy balances (rule R6).
    negatives = {
        relative_path(record): record.instances == 0
        for record in records
        if record.stem in assignments
    }

    try:
        manifest = build_splits(
            groups,
            policy,
            negative_paths=negatives,
            duplicate_paths=sorted(dropped_paths),
        )
    except ValueError as error:
        print(f"Split build failed: {error}", file=sys.stderr)
        return 1

    print()
    print(summarise_manifest(manifest))
    print()

    output = manifest.write(args.out)
    print(f"Wrote {output}")

    violations = manifest.negative_balance_violations
    if violations:
        print(
            f"WARNING: {len(violations)} partition/sub-dataset pair(s) exceeded the "
            f"negative-fraction tolerance of {policy.negative_fraction_tolerance}. "
            "See the manifest's stats.negative_balance_violations.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
