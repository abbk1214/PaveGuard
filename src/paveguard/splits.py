"""Leakage-aware split construction for RDD2022.

Why this module exists
----------------------
The official RDD2022 split cannot be used for this study:

* the official **test annotations were never released**, so the official test
  images cannot be scored locally; and
* for Japan, India and Czech the official split is a **per-image random draw**
  over a continuous capture corpus — ~95 % of test images have a training
  image with an adjacent filename index.

RDD2022 publishes **no sequence or video identifiers**, and the Week 1 audit
showed that adjacent filenames are **not** adjacent video frames (the highest
normalised cross-correlation between consecutive IDs in any country was 0.603).
"Group by filename" is therefore not a leakage control. The only workable
unit is a **reconstructed scene cluster**: images that depict the same piece
of road surface, found by perceptual hashing plus a pixel-correlation
confirmation.

This module turns those cluster assignments into a deterministic, auditable
partition with the following properties (rule numbers refer to
``reports/research/dataset-assessment.md`` §5.1):

* **R4** — the split unit is the scene cluster, never the individual image.
* **R5** — byte-identical images are scrubbed before the split is built.
* **R6** — the negative-image fraction is matched across train/val/test
  *within each sub-dataset*, because the negative rate ranges from 0 %
  (United_States, China_MotorBike) to 64.3 % (Norway).
* **R7** — one country (Norway) is removed from every partition and reserved
  as the cross-country test set.
* **R8** — every sub-dataset contributes to train, validation and internal
  test, so per-country and per-class results stay computable.

The split is deterministic given the seed. The manifest is written to JSON
by ``scripts/build_split_manifest.py`` and **will be committed in Week 2**
alongside the results, so that the exact partition can be reproduced and
audited by the marker.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .config import SplitPolicy


@dataclass(frozen=True)
class SplitManifest:
    """The concrete assignment produced by :func:`build_splits`."""

    policy: SplitPolicy
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]
    held_out: tuple[str, ...]
    #: Images removed because they were byte-identical to another image.
    dropped_duplicates: tuple[str, ...] = ()
    #: Per-partition, per-country image counts and negative fractions.
    stats: dict[str, dict[str, object]] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "policy": asdict(self.policy),
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
            "held_out": list(self.held_out),
            "dropped_duplicates": list(self.dropped_duplicates),
            "stats": self.stats,
        }

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")
        return path

    def partition(self, name: str) -> tuple[str, ...]:
        """Return one partition by name (``train``/``val``/``test``/``held_out``)."""
        return getattr(self, name)

    @property
    def negative_balance_violations(self) -> tuple[dict[str, object], ...]:
        """Partitions whose negative fraction drifted beyond the tolerance.

        Rule R6 asks for the negative-image fraction to be matched across
        partitions within each sub-dataset. The greedy assignment cannot
        always hit the target exactly when clusters differ in size, so the
        residual is *measured* and reported here rather than assumed away.
        """
        return tuple(self.stats.get("negative_balance_violations", ()))


def stable_group_hash(group_key: str, seed: int) -> int:
    """Deterministic 32-bit hash of a group key under a seed.

    Using a hash instead of shuffling a Python list keeps the split stable
    across interpreter versions and across the order in which files are
    discovered on disk.
    """
    payload = f"{seed}:{group_key}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "big")


def group_files(
    records: Iterable[tuple[str, str]],
) -> dict[str, list[str]]:
    """Group ``(group_key, file_path)`` pairs into ``group_key -> files``."""
    groups: dict[str, list[str]] = defaultdict(list)
    for group_key, file_path in records:
        groups[group_key].append(file_path)
    return {key: sorted(values) for key, values in groups.items()}


def scrub_exact_duplicates(
    records: Mapping[str, str],
) -> tuple[list[str], list[str]]:
    """Drop byte-identical images, keeping the first path of each hash group.

    Parameters
    ----------
    records:
        Mapping of image path -> SHA-256 digest of the file.

    Returns
    -------
    tuple
        ``(kept_paths, dropped_paths)`` — both sorted. The kept path of each
        duplicate group is the lexicographically smallest one, so the result
        does not depend on filesystem enumeration order.
    """
    by_hash: dict[str, list[str]] = defaultdict(list)
    for path, digest in records.items():
        by_hash[digest].append(path)

    kept: list[str] = []
    dropped: list[str] = []
    for digest in sorted(by_hash):
        members = sorted(by_hash[digest])
        kept.append(members[0])
        dropped.extend(members[1:])
    return sorted(kept), sorted(dropped)


def _negative_fraction(negatives: int, total: int) -> float:
    return negatives / total if total else 0.0


def _assign_country(
    clusters: Sequence[tuple[str, Sequence[str]]],
    *,
    policy: SplitPolicy,
    negative_paths: Mapping[str, bool],
) -> dict[str, str]:
    """Assign one sub-dataset's clusters to ``val`` / ``test`` / ``train``.

    The assignment is greedy and deterministic:

    1. clusters are visited in a seed-dependent but stable order;
    2. a cluster goes to the partition that still needs images;
    3. when both validation and test still need images, the partition whose
       **resulting** negative-image fraction is closest to the sub-dataset's
       own negative fraction is chosen, so the negative rate is matched
       (rule R6) rather than left to chance.

    Greedy assignment cannot always hit the target image counts exactly when
    clusters have very different sizes; the achieved counts are reported by
    :func:`build_splits` so the residual is visible rather than hidden.
    """
    total_images = sum(len(files) for _, files in clusters)
    if total_images == 0:
        return {}

    country_negatives = sum(
        1 for _, files in clusters for path in files if negative_paths.get(path, False)
    )
    country_negative_fraction = _negative_fraction(country_negatives, total_images)

    target_val = round(total_images * policy.val_fraction)
    target_test = round(total_images * policy.test_fraction)

    counts = {"val": [0, 0], "test": [0, 0]}  # [images, negatives]
    assignment: dict[str, str] = {}

    for cluster_key, files in clusters:
        cluster_images = len(files)
        cluster_negatives = sum(1 for path in files if negative_paths.get(path, False))

        candidates = [
            name
            for name in ("val", "test")
            if counts[name][0] < {"val": target_val, "test": target_test}[name]
        ]

        if not candidates:
            assignment[cluster_key] = "train"
            continue

        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            targets = {"val": target_val, "test": target_test}
            scored: list[tuple[float, int, str]] = []
            for name in candidates:
                images, negatives = counts[name]
                new_fraction = _negative_fraction(
                    negatives + cluster_negatives, images + cluster_images
                )
                # Ties on negative fraction are broken towards the partition
                # that still needs the most images (largest shortfall), then
                # by name, so a tie can never starve one partition.
                shortfall = targets[name] - images
                scored.append(
                    (abs(new_fraction - country_negative_fraction), -shortfall, name)
                )
            scored.sort()
            chosen = scored[0][2]

        counts[chosen][0] += cluster_images
        counts[chosen][1] += cluster_negatives
        assignment[cluster_key] = chosen

    # Rule R8 — every sub-dataset must reach train, val *and* test, otherwise
    # the per-country metrics are not computable. Greedy assignment can leave a
    # partition empty when one cluster is larger than that partition's target
    # (a sign that the clustering is too coarse), so fail loudly rather than
    # emit a manifest that silently trains on nothing.
    partition_counts = Counter(assignment.values())
    empty = [name for name in ("train", "val", "test") if partition_counts[name] == 0]
    if empty:
        raise ValueError(
            f"Greedy assignment left {empty} empty for one sub-dataset "
            f"({total_images} images in {len(clusters)} cluster(s)). "
            "The clusters are too coarse for the target fractions; lower "
            "--phash-threshold or --min-cluster-size and rebuild."
        )

    return assignment


def build_splits(
    groups: Mapping[str, Sequence[str]],
    policy: SplitPolicy,
    *,
    negative_paths: Mapping[str, bool] | None = None,
    duplicate_paths: Sequence[str] = (),
) -> SplitManifest:
    """Assign scene clusters to train / val / test, holding one country out.

    Parameters
    ----------
    groups:
        Mapping of cluster key (``"<subset>/cluster/00042"``) to the image
        paths in that cluster, as produced by
        :func:`paveguard.dataset_audit.cluster_scenes`.
    policy:
        The split policy to apply.
    negative_paths:
        Optional mapping of image path -> ``True`` when the image carries no
        target-class box. Used to match the negative fraction across
        partitions (rule R6). When omitted, no negative balancing is applied.
    duplicate_paths:
        Image paths removed beforehand as byte-identical duplicates (rule R5).
        They are reported in the manifest so the removal is auditable.
    """
    if not groups:
        raise ValueError("No groups supplied; cannot build splits.")

    negatives = dict(negative_paths or {})
    dropped = set(duplicate_paths) if policy.remove_exact_duplicates else set()

    all_paths = {path for files in groups.values() for path in files}

    # A duplicate path that is not in any group means the caller and this
    # function disagree on path formatting (absolute vs relative). Without
    # this check the scrub is a silent no-op while the manifest still reports
    # the duplicates as dropped.
    unknown_duplicates = dropped - all_paths
    if unknown_duplicates:
        raise ValueError(
            f"{len(unknown_duplicates)} duplicate path(s) are not present in any "
            "group; duplicate_paths must use the same path format as groups "
            f"(first: {sorted(unknown_duplicates)[0]!r})."
        )

    if negative_paths is not None:
        missing = all_paths - set(negatives)
        if missing:
            raise ValueError(
                f"negative_paths does not cover {len(missing)} group path(s); "
                "omitting them would silently disable negative-fraction "
                f"balancing (first: {sorted(missing)[0]!r})."
            )

    # Rule R5 — duplicates never enter a partition.
    cleaned: dict[str, list[str]] = {}
    for key, files in groups.items():
        kept = [path for path in files if path not in dropped]
        if kept:
            cleaned[key] = kept

    subsets_present = {key.split("/", 1)[0] for key in cleaned}
    if policy.held_out_country not in subsets_present:
        raise ValueError(
            f"held_out_country {policy.held_out_country!r} matches no group. "
            f"Sub-datasets present: {sorted(subsets_present)}. Check --root and "
            "the spelling of the country."
        )

    held_out_groups: list[str] = []
    remaining_groups: list[str] = []
    for group_key in sorted(cleaned):
        subset = group_key.split("/", 1)[0]
        if subset == policy.held_out_country:
            held_out_groups.append(group_key)
        else:
            remaining_groups.append(group_key)

    # Rule R4/R8 — the cluster order is a seed-dependent but *interpreter
    # independent* shuffle: sorting by a keyed hash gives the same order on
    # every Python version and on every filesystem enumeration order, which a
    # second PRNG shuffle on top of it would not.
    ordered = sorted(remaining_groups, key=lambda key: stable_group_hash(key, policy.seed))

    # Group the shuffled clusters per sub-dataset so each sub-dataset can be
    # split independently (rule R8).
    by_subset: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for group_key in ordered:
        subset = group_key.split("/", 1)[0]
        by_subset[subset].append((group_key, cleaned[group_key]))

    assignment: dict[str, str] = {}
    for subset in sorted(by_subset):
        assignment.update(
            _assign_country(
                by_subset[subset],
                policy=policy,
                negative_paths=negatives,
            )
        )

    def flatten(keys: Iterable[str]) -> tuple[str, ...]:
        return tuple(sorted(path for key in keys for path in cleaned[key]))

    train_groups = [key for key, part in assignment.items() if part == "train"]
    val_groups = [key for key, part in assignment.items() if part == "val"]
    test_groups = [key for key, part in assignment.items() if part == "test"]

    partitions = {
        "train": flatten(train_groups),
        "val": flatten(val_groups),
        "test": flatten(test_groups),
        "held_out": flatten(held_out_groups),
    }

    return SplitManifest(
        policy=policy,
        train=partitions["train"],
        val=partitions["val"],
        test=partitions["test"],
        held_out=partitions["held_out"],
        dropped_duplicates=tuple(sorted(dropped)),
        stats=_partition_stats(partitions, negatives, cleaned, policy),
    )


def _partition_stats(
    partitions: Mapping[str, Sequence[str]],
    negatives: Mapping[str, bool],
    cleaned: Mapping[str, Sequence[str]],
    policy: SplitPolicy,
) -> dict[str, dict[str, object]]:
    """Per-partition image counts and negative fractions, per sub-dataset.

    The negative fraction of each partition is also compared with the
    sub-dataset's own negative fraction (rule R6). Deviations larger than
    ``policy.negative_fraction_tolerance`` are listed under
    ``negative_balance_violations`` so the residual is visible.
    """
    # Reference rate per sub-dataset, computed over the images that are
    # eligible for the train/val/test partitions (i.e. excluding the country
    # that is held out entirely).
    path_subset: dict[str, str] = {}
    subset_images: dict[str, list[str]] = defaultdict(list)
    for group_key, files in cleaned.items():
        subset = group_key.split("/", 1)[0]
        for path in files:
            path_subset[path] = subset
            subset_images[subset].append(path)
    reference: dict[str, float] = {}
    for subset, paths in subset_images.items():
        negative_count = sum(1 for path in paths if negatives.get(path, False))
        reference[subset] = _negative_fraction(negative_count, len(paths))

    stats: dict[str, dict[str, object]] = {}
    violations: list[dict[str, object]] = []
    for partition, paths in partitions.items():
        by_subset: dict[str, list[str]] = defaultdict(list)
        for path in paths:
            by_subset[path_subset[path]].append(path)

        subset_stats: dict[str, dict[str, object]] = {}
        for subset in sorted(by_subset):
            subset_paths = by_subset[subset]
            negative_count = sum(1 for path in subset_paths if negatives.get(path, False))
            fraction = _negative_fraction(negative_count, len(subset_paths))
            target = reference.get(subset)
            delta = abs(fraction - target) if target is not None else 0.0
            subset_stats[subset] = {
                "images": len(subset_paths),
                "negatives": negative_count,
                "negative_fraction": round(fraction, 4),
                "subdataset_negative_fraction": round(target, 4) if target is not None else None,
                "negative_fraction_delta": round(delta, 4),
                "within_tolerance": delta <= policy.negative_fraction_tolerance,
            }
            if partition != "held_out" and delta > policy.negative_fraction_tolerance:
                violations.append(
                    {
                        "partition": partition,
                        "subset": subset,
                        "negative_fraction": round(fraction, 4),
                        "subdataset_negative_fraction": (
                            round(target, 4) if target is not None else None
                        ),
                        "delta": round(delta, 4),
                        "tolerance": policy.negative_fraction_tolerance,
                    }
                )

        total_negatives = sum(
            int(entry["negatives"]) for entry in subset_stats.values()  # type: ignore[arg-type]
        )
        stats[partition] = {
            "images": len(paths),
            "negatives": total_negatives,
            "negative_fraction": round(
                _negative_fraction(total_negatives, len(paths)), 4
            ),
            "per_subset": subset_stats,
        }

    stats["negative_balance_violations"] = violations  # type: ignore[assignment]
    return stats


def build_replicate_manifests(
    groups: Mapping[str, Sequence[str]],
    policy: SplitPolicy,
    *,
    negative_paths: Mapping[str, bool] | None = None,
    duplicate_paths: Sequence[str] = (),
) -> list[SplitManifest]:
    """Build one manifest per replicate seed.

    Objective 1 requires the baseline to be measured over **at least three
    seeds**. The replicate seeds live in :attr:`SplitPolicy.replicate_seeds`,
    and this helper produces the corresponding manifests so the seed sweep is
    a single call and every replicate uses the *same* clustering (only the
    cluster-to-partition assignment changes).

    These are **split replicates only**. The ≥ 3-seed rule also requires
    varying the *training* seed, which is a separate axis:
    :meth:`ExperimentConfig.all_training_seeds` supplies the training seeds
    (``seed`` plus ``replicate_training_seeds``). Both must be varied.

    The primary seed is included first, so ``manifests[0]`` is the manifest
    that the headline numbers are reported on.
    """
    seeds = (policy.seed, *policy.replicate_seeds)
    return [
        build_splits(
            groups,
            replace(policy, seed=seed),
            negative_paths=negative_paths,
            duplicate_paths=duplicate_paths,
        )
        for seed in seeds
    ]


def summarise_manifest(manifest: SplitManifest) -> str:
    """Human-readable summary of a split manifest."""
    lines = [
        f"Held-out country: {manifest.policy.held_out_country}",
        f"Train images: {len(manifest.train)}",
        f"Validation images: {len(manifest.val)}",
        f"Test images: {len(manifest.test)}",
        f"Held-out images: {len(manifest.held_out)}",
    ]
    if manifest.dropped_duplicates:
        lines.append(f"Duplicates scrubbed: {len(manifest.dropped_duplicates)}")

    lines.append("")
    lines.append("| Partition | Images | Negatives | Negative fraction |")
    lines.append("| --- | ---: | ---: | ---: |")
    for partition in ("train", "val", "test", "held_out"):
        entry = manifest.stats.get(partition, {})
        lines.append(
            f"| {partition} | {entry.get('images', 0)} | {entry.get('negatives', 0)} "
            f"| {entry.get('negative_fraction', 0.0)} |"
        )

    violations = manifest.negative_balance_violations
    lines.append("")
    if violations:
        lines.append(
            f"Negative-balance violations (tolerance "
            f"{manifest.policy.negative_fraction_tolerance}): {len(violations)}"
        )
        for violation in violations:
            lines.append(
                f"- {violation['partition']} / {violation['subset']}: "
                f"{violation['negative_fraction']} vs "
                f"{violation['subdataset_negative_fraction']} "
                f"(delta {violation['delta']})"
            )
    else:
        lines.append(
            "Negative balance: every partition is within tolerance "
            f"({manifest.policy.negative_fraction_tolerance}) of its "
            "sub-dataset's negative fraction."
        )
    return "\n".join(lines)
