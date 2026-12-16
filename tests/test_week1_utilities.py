"""Tests for the PaveGuard Week 1 utilities.

Run with:

    python -m pytest tests/ -q

The tests use synthetic data only — no dataset download is required. They
verify the behaviour that the Week 1 reports rely on:

* the perceptual-hash clustering produces the same groups as the reference
  pure-Python implementation;
* the split keeps the held-out country out of every partition, keeps scene
  clusters intact, scrubs exact duplicates and balances the negative fraction;
* the augmentation pipeline applies at most one corruption, respects the
  family weights and does not move bounding boxes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import albumentations as A
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.augmentation import (  # noqa: E402
    CANDIDATE_TRANSFORMS,
    CORRUPTION_FAMILIES,
    DEFAULT_APPLY_PROBABILITY,
    EXCLUDED_TRANSFORMS,
    SELECTED_TRANSFORMS,
    build_corruption_pipeline,
    build_road_condition_pipeline,
)
from paveguard.config import (  # noqa: E402
    AUGMENTED_EXPERIMENT,
    BASELINE_EXPERIMENT,
    ExperimentConfig,
    RDD2022_TARGET_LABELS,
    SplitPolicy,
)
from paveguard.dataset_audit import (  # noqa: E402
    ImageRecord,
    audit_dataset,
    cluster_scenes,
    confirm_clusters_with_ncc,
    format_audit_report,
    hamming_distance,
    normalised_cross_correlation,
    parse_voc_annotation,
)
from paveguard.splits import (  # noqa: E402
    build_replicate_manifests,
    build_splits,
    group_files,
    scrub_exact_duplicates,
    stable_group_hash,
    summarise_manifest,
)


# --- Helpers -----------------------------------------------------------------


def make_record(stem: str, subset: str, phash: str, instances: int = 1) -> ImageRecord:
    return ImageRecord(
        path=Path(f"/data/{subset}/train/images/{stem}.jpg"),
        subset=subset,
        split="train",
        stem=stem,
        phash=phash,
        instances=instances,
    )


def hash_from_ints(values: list[int]) -> str:
    """Build a 256-bit hash string from 64 nibbles."""
    return "".join(f"{value:x}" for value in values)


# --- Perceptual hashing / clustering ----------------------------------------


def test_hamming_distance_matches_definition() -> None:
    assert hamming_distance("00ff", "00ff") == 0
    assert hamming_distance("00ff", "00f0") == 4
    assert hamming_distance("0000", "ffff") == 16
    with pytest.raises(ValueError):
        hamming_distance("00", "0000")


def test_cluster_scenes_groups_near_identical_hashes() -> None:
    base = "a" * 64
    near = "a" * 63 + "b"
    far = "0" * 64
    records = [
        make_record("Japan_000001", "Japan", base),
        make_record("Japan_000002", "Japan", near),
        make_record("Japan_000003", "Japan", far),
    ]
    assignments = cluster_scenes(records, threshold=8)
    assert assignments["Japan_000001"] == assignments["Japan_000002"]
    assert assignments["Japan_000003"] != assignments["Japan_000001"]


def test_cluster_scenes_does_not_merge_across_subsets() -> None:
    same = "b" * 64
    records = [
        make_record("Japan_000001", "Japan", same),
        make_record("Norway_000001", "Norway", same),
    ]
    assignments = cluster_scenes(records, threshold=8)
    assert assignments["Japan_000001"].startswith("Japan/")
    assert assignments["Norway_000001"].startswith("Norway/")


def test_cluster_scenes_vectorised_matches_reference_implementation() -> None:
    """The NumPy implementation must agree with the original O(n^2) logic."""
    rng = np.random.default_rng(20241208)
    stems = [f"Japan_{index:06d}" for index in range(40)]
    # Mix of identical, near-identical and random hashes.
    base = "".join(f"{value:x}" for value in rng.integers(0, 16, size=64))
    hashes: dict[str, str] = {}
    for index, stem in enumerate(stems):
        if index % 3 == 0:
            hashes[stem] = base
        elif index % 3 == 1:
            flipped = list(base)
            flipped[index % 64] = "0" if flipped[index % 64] != "0" else "1"
            hashes[stem] = "".join(flipped)
        else:
            hashes[stem] = "".join(
                f"{value:x}" for value in rng.integers(0, 16, size=64)
            )

    records = [make_record(stem, "Japan", hashes[stem]) for stem in stems]
    threshold = 8
    vectorised = cluster_scenes(records, threshold=threshold)

    # Reference implementation: plain union-find over pairwise distances.
    parent = {stem: stem for stem in stems}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for i, first in enumerate(stems):
        for second in stems[i + 1 :]:
            if hamming_distance(hashes[first], hashes[second]) <= threshold:
                root_a, root_b = find(first), find(second)
                if root_a != root_b:
                    parent[root_b] = root_a

    reference_groups: dict[str, set[str]] = {}
    for stem in stems:
        reference_groups.setdefault(find(stem), set()).add(stem)

    vectorised_groups: dict[str, set[str]] = {}
    for stem in stems:
        vectorised_groups.setdefault(vectorised[stem], set()).add(stem)

    assert {frozenset(group) for group in reference_groups.values()} == {
        frozenset(group) for group in vectorised_groups.values()
    }


# --- VOC parsing -------------------------------------------------------------


def test_parse_voc_annotation_filters_are_left_to_the_caller(tmp_path: Path) -> None:
    xml = tmp_path / "Japan_000000.xml"
    xml.write_text(
        """<?xml version="1.0"?>
<annotation>
  <size><width>600</width><height>600</height><depth>3</depth></size>
  <object>
    <name>D20</name>
    <bndbox><xmin>10</xmin><ymin>20</ymin><xmax>100</xmax><ymax>120</ymax></bndbox>
  </object>
  <object>
    <name>D44</name>
    <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>
  </object>
</annotation>
""",
        encoding="utf-8",
    )
    parsed = parse_voc_annotation(xml)
    assert parsed["width"] == 600
    assert parsed["height"] == 600
    assert [obj["name"] for obj in parsed["objects"]] == ["D20", "D44"]
    assert parsed["annotation_format"] == "LabelImg"


def test_target_label_set_is_the_four_class_taxonomy() -> None:
    assert set(RDD2022_TARGET_LABELS) == {"D00", "D10", "D20", "D40"}


# --- Duplicate scrubbing -----------------------------------------------------


def test_scrub_exact_duplicates_keeps_one_copy() -> None:
    kept, dropped = scrub_exact_duplicates(
        {
            "United_States_003260.jpg": "aaa",
            "United_States_005833.jpg": "aaa",
            "United_States_001623.jpg": "bbb",
            "United_States_003917.jpg": "bbb",
            "United_States_000001.jpg": "ccc",
        }
    )
    assert kept == [
        "United_States_000001.jpg",
        "United_States_001623.jpg",
        "United_States_003260.jpg",
    ]
    assert dropped == ["United_States_003917.jpg", "United_States_005833.jpg"]


# --- Splits ------------------------------------------------------------------


def _toy_groups() -> tuple[dict[str, list[str]], dict[str, bool]]:
    """Two sub-datasets, several clusters, mixed negative rate."""
    groups: dict[str, list[str]] = {}
    negatives: dict[str, bool] = {}
    for subset, cluster_count, negative_every in (
        ("Japan", 10, 3),
        ("India", 10, 2),
        ("Norway", 2, 2),
    ):
        for cluster in range(cluster_count):
            key = f"{subset}/cluster/{cluster:05d}"
            files = []
            for image in range(4):
                stem = f"{subset}_{cluster * 4 + image:06d}"
                path = f"{subset}/train/images/{stem}.jpg"
                files.append(path)
                negatives[path] = (cluster * 4 + image) % negative_every == 0
            groups[key] = files
    return groups, negatives


def test_split_is_deterministic() -> None:
    groups, negatives = _toy_groups()
    policy = SplitPolicy(held_out_country="Norway")
    first = build_splits(groups, policy, negative_paths=negatives)
    second = build_splits(groups, policy, negative_paths=negatives)
    assert first.train == second.train
    assert first.val == second.val
    assert first.test == second.test


def test_split_keeps_clusters_intact() -> None:
    groups, negatives = _toy_groups()
    policy = SplitPolicy(held_out_country="Norway")
    manifest = build_splits(groups, policy, negative_paths=negatives)

    partitions = {
        "train": set(manifest.train),
        "val": set(manifest.val),
        "test": set(manifest.test),
    }
    for key, files in groups.items():
        placement = {name for name, paths in partitions.items() if set(files) & paths}
        assert len(placement) <= 1, f"cluster {key} was split across {placement}"


def test_split_holds_out_country_and_keeps_others_in_all_partitions() -> None:
    groups, negatives = _toy_groups()
    policy = SplitPolicy(held_out_country="Norway")
    manifest = build_splits(groups, policy, negative_paths=negatives)

    assert len(manifest.held_out) > 0
    assert all(path.startswith("Norway/") for path in manifest.held_out)
    for partition in (manifest.train, manifest.val, manifest.test):
        assert not any(path.startswith("Norway/") for path in partition)

    for subset in ("Japan", "India"):
        for partition in (manifest.train, manifest.val, manifest.test):
            assert any(path.startswith(f"{subset}/") for path in partition)


def test_split_rejects_unknown_held_out_country() -> None:
    groups, negatives = _toy_groups()
    with pytest.raises(ValueError, match="held_out_country"):
        build_splits(
            groups,
            SplitPolicy(held_out_country="Norway_typo"),
            negative_paths=negatives,
        )


def test_split_rejects_duplicate_paths_not_in_groups() -> None:
    groups, negatives = _toy_groups()
    with pytest.raises(ValueError, match="duplicate path"):
        build_splits(
            groups,
            SplitPolicy(held_out_country="Norway"),
            negative_paths=negatives,
            duplicate_paths=["/abs/path/not/in/groups.jpg"],
        )


def test_split_requires_negative_paths_to_cover_groups() -> None:
    groups, _negatives = _toy_groups()
    with pytest.raises(ValueError, match="negative_paths"):
        build_splits(
            groups,
            SplitPolicy(held_out_country="Norway"),
            negative_paths={},
        )


def test_split_rejects_coarse_cluster_that_leaves_a_partition_empty() -> None:
    files = [f"India/train/images/India_{index:06d}.jpg" for index in range(20)]
    norway = ["Norway/train/images/Norway_000000.jpg"]
    groups = {"India/cluster/00000": files, "Norway/cluster/00000": norway}
    negatives = {path: False for path in files + norway}
    with pytest.raises(ValueError, match="empty"):
        build_splits(
            groups,
            SplitPolicy(held_out_country="Norway"),
            negative_paths=negatives,
        )


def test_split_scrubs_exact_duplicates() -> None:
    groups, negatives = _toy_groups()
    duplicate = "Japan/train/images/Japan_000000.jpg"
    policy = SplitPolicy(held_out_country="Norway")
    manifest = build_splits(
        groups,
        policy,
        negative_paths=negatives,
        duplicate_paths=[duplicate],
    )
    assert duplicate not in manifest.train
    assert duplicate not in manifest.val
    assert duplicate not in manifest.test
    assert manifest.dropped_duplicates == (duplicate,)


def test_split_reports_negative_fraction_per_partition() -> None:
    groups, negatives = _toy_groups()
    policy = SplitPolicy(held_out_country="Norway")
    manifest = build_splits(groups, policy, negative_paths=negatives)
    for partition in ("train", "val", "test"):
        stats = manifest.stats[partition]
        assert stats["images"] == len(manifest.partition(partition))
        assert 0.0 <= float(stats["negative_fraction"]) <= 1.0
    assert "Negative fraction" in summarise_manifest(manifest)


def test_group_files_sorts_paths() -> None:
    grouped = group_files([("a", "z.jpg"), ("a", "b.jpg"), ("c", "m.jpg")])
    assert grouped == {"a": ["b.jpg", "z.jpg"], "c": ["m.jpg"]}


def test_stable_group_hash_is_seed_dependent_and_deterministic() -> None:
    assert stable_group_hash("Japan/cluster/00001", 7) == stable_group_hash(
        "Japan/cluster/00001", 7
    )
    assert stable_group_hash("Japan/cluster/00001", 7) != stable_group_hash(
        "Japan/cluster/00001", 8
    )


def test_split_reports_negative_balance_violations() -> None:
    """The negative-fraction residual must be measured, not assumed away."""
    groups, negatives = _toy_groups()
    policy = SplitPolicy(held_out_country="Norway", negative_fraction_tolerance=0.05)
    manifest = build_splits(groups, policy, negative_paths=negatives)

    violations = manifest.negative_balance_violations
    assert isinstance(violations, tuple)
    # Every sub-dataset entry must carry the measured delta.
    for partition in ("train", "val", "test"):
        for entry in manifest.stats[partition]["per_subset"].values():
            assert "negative_fraction_delta" in entry
            assert "within_tolerance" in entry

    # A tolerance of zero cannot be met by the toy split, so it must be
    # reported as a violation rather than silently ignored.
    strict = SplitPolicy(held_out_country="Norway", negative_fraction_tolerance=0.0)
    strict_manifest = build_splits(groups, strict, negative_paths=negatives)
    assert len(strict_manifest.negative_balance_violations) > 0


def test_split_is_independent_of_discovery_order() -> None:
    """The split must not depend on the order files were found on disk."""
    groups, negatives = _toy_groups()
    policy = SplitPolicy(held_out_country="Norway")

    first = build_splits(groups, policy, negative_paths=negatives)

    reversed_groups = {
        key: list(reversed(files)) for key, files in reversed(list(groups.items()))
    }
    second = build_splits(reversed_groups, policy, negative_paths=negatives)

    assert first.train == second.train
    assert first.val == second.val
    assert first.test == second.test


def test_replicate_manifests_use_one_manifest_per_seed() -> None:
    groups, negatives = _toy_groups()
    policy = SplitPolicy(held_out_country="Norway")
    manifests = build_replicate_manifests(groups, policy, negative_paths=negatives)

    assert len(manifests) == 1 + len(policy.replicate_seeds)
    assert manifests[0].policy.seed == policy.seed
    # The clustering is shared, so the held-out set is identical across seeds.
    assert manifests[0].held_out == manifests[-1].held_out
    # The assignment itself must vary with the seed.
    assert len({manifest.train for manifest in manifests}) > 1


def test_split_honours_the_remove_exact_duplicates_flag() -> None:
    groups, negatives = _toy_groups()
    duplicate = "Japan/train/images/Japan_000000.jpg"

    keeping = build_splits(
        groups,
        SplitPolicy(held_out_country="Norway", remove_exact_duplicates=True),
        negative_paths=negatives,
        duplicate_paths=[duplicate],
    )
    assert duplicate not in keeping.train
    assert duplicate not in keeping.val
    assert duplicate not in keeping.test

    keeping_but_disabled = build_splits(
        groups,
        SplitPolicy(held_out_country="Norway", remove_exact_duplicates=False),
        negative_paths=negatives,
        duplicate_paths=[duplicate],
    )
    partitions = (
        set(keeping_but_disabled.train)
        | set(keeping_but_disabled.val)
        | set(keeping_but_disabled.test)
    )
    assert duplicate in partitions
    assert keeping_but_disabled.dropped_duplicates == ()


# --- NCC confirmation --------------------------------------------------------


def _write_grey_image(path: Path, seed: int, size: int = 128) -> None:
    import cv2

    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    cv2.imwrite(str(path), image)


def test_normalised_cross_correlation_matches_itself_and_differs(
    tmp_path: Path,
) -> None:
    first = tmp_path / "_ncc_a.png"
    second = tmp_path / "_ncc_b.png"
    _write_grey_image(first, 1)
    _write_grey_image(second, 2)
    same = normalised_cross_correlation(first, first)
    other = normalised_cross_correlation(first, second)
    assert same == pytest.approx(1.0, abs=1e-6)
    assert other < 0.5
    assert -1.0 <= other <= 1.0


def test_confirm_clusters_splits_unconfirmed_members(tmp_path: Path) -> None:
    """A perceptual-hash merge that pixels do not confirm must be undone."""
    import cv2

    image_a = tmp_path / "a.jpg"
    image_b = tmp_path / "b.jpg"
    _write_grey_image(image_a, 3)
    _write_grey_image(image_b, 4)

    records = [
        ImageRecord(path=image_a, subset="Japan", split="train", stem="a", phash="ab" * 32),
        ImageRecord(path=image_b, subset="Japan", split="train", stem="b", phash="ab" * 32),
    ]
    assignments = {"a": "Japan/cluster/00000", "b": "Japan/cluster/00000"}

    confirmed = confirm_clusters_with_ncc(assignments, records, ncc_threshold=0.75)
    assert confirmed["a"] != confirmed["b"], "unconfirmed members must be split out"


def test_confirm_clusters_keeps_a_confirmed_same_scene_pair(tmp_path: Path) -> None:
    import cv2

    image_a = tmp_path / "a.jpg"
    image_b = tmp_path / "b.jpg"
    rng = np.random.default_rng(5)
    pixels = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    cv2.imwrite(str(image_a), pixels)
    cv2.imwrite(str(image_b), pixels)

    records = [
        ImageRecord(path=image_a, subset="Japan", split="train", stem="a", phash="cd" * 32),
        ImageRecord(path=image_b, subset="Japan", split="train", stem="b", phash="cd" * 32),
    ]
    assignments = {"a": "Japan/cluster/00000", "b": "Japan/cluster/00000"}
    confirmed = confirm_clusters_with_ncc(assignments, records, ncc_threshold=0.75)
    assert confirmed["a"] == confirmed["b"] == "Japan/cluster/00000"


# --- Augmentation ------------------------------------------------------------


def _sample_image(height: int = 120, width: int = 160) -> np.ndarray:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    return image


def test_selected_transforms_are_all_in_the_catalogue() -> None:
    assert set(SELECTED_TRANSFORMS) <= set(CANDIDATE_TRANSFORMS)
    assert set(SELECTED_TRANSFORMS) == set(CORRUPTION_FAMILIES)


def test_road_condition_pipeline_returns_a_valid_albumentations_pipeline() -> None:
    pipeline = build_road_condition_pipeline(seed=1)
    image = _sample_image()
    result = pipeline(image=image)
    assert result["image"].shape == image.shape
    assert result["image"].dtype == image.dtype


def test_road_condition_pipeline_keeps_clean_images_mostly_intact() -> None:
    """With a low apply probability most images must pass through unchanged."""
    pipeline = build_road_condition_pipeline(apply_probability=0.0, seed=3)
    image = _sample_image()
    result = pipeline(image=image)
    assert np.array_equal(result["image"], image)


def test_road_condition_pipeline_uses_configured_family_weights() -> None:
    """Family frequencies must follow the documented weights, not be uniform."""
    pipeline = build_road_condition_pipeline(apply_probability=1.0, seed=11)
    one_of = pipeline.transforms[0]
    assert isinstance(one_of, A.OneOf)

    # Albumentations normalises the member ``p`` values into the sampling
    # weights, so the resulting vector must match the documented weights.
    expected = [CANDIDATE_TRANSFORMS[name].probability for name in SELECTED_TRANSFORMS]
    expected_total = sum(expected)
    assert one_of.transforms_ps == pytest.approx(
        [weight / expected_total for weight in expected], abs=1e-6
    )

    # The documented weights are not uniform, so the bug this guards against
    # (every family treated as equally likely) would be caught.
    assert len(set(expected)) > 1


def test_road_condition_pipeline_applies_at_most_one_transform() -> None:
    """No image may receive two stacked corruptions."""
    pipeline = build_road_condition_pipeline(apply_probability=1.0, seed=13)
    # The whole stage is a single OneOf over the individual transforms, so
    # Albumentations samples exactly one branch (or none when p < 1).
    assert len(pipeline.transforms) == 1
    one_of = pipeline.transforms[0]
    assert isinstance(one_of, A.OneOf)
    assert len(one_of.transforms) == len(SELECTED_TRANSFORMS)
    assert all(not isinstance(branch, A.Compose) for branch in one_of.transforms)
    assert sum(float(branch.p) for branch in one_of.transforms) == pytest.approx(1.0, abs=1e-6)

    for _ in range(50):
        image = _sample_image(48, 48)
        result = pipeline(image=image)
        assert result["image"].shape == image.shape


def test_default_apply_probability_is_half() -> None:
    assert DEFAULT_APPLY_PROBABILITY == 0.5


def test_family_weights_are_normalised_before_clamping() -> None:
    """A large weight must not be clamped to 1.0 and flatten the family mix.

    Regression guard: clamping the *raw* weights before normalisation turned
    the mix uniform once a weight exceeded 1.0.
    """
    raw = [CANDIDATE_TRANSFORMS[name].probability for name in SELECTED_TRANSFORMS]
    expected = [weight / sum(raw) for weight in raw]

    pipeline = build_road_condition_pipeline(apply_probability=1.0, seed=17)
    one_of = pipeline.transforms[0]
    assert isinstance(one_of, A.OneOf)
    assert one_of.transforms_ps == pytest.approx(expected, abs=1e-6)

    # Raw weights above 1.0 must be normalised BEFORE the clamp. Clamping
    # first would pin every branch to 1.0 and flatten the mix to uniform.
    boosted = {
        "motion_blur": 10.0,
        "fog_haze": 5.0,
        "low_light": 5.0,
        "rain": 3.0,
        "brightness_contrast": 10.0,
    }
    boosted_total = sum(boosted.values())
    boosted_expected = [boosted[name] / boosted_total for name in SELECTED_TRANSFORMS]
    pipeline = build_road_condition_pipeline(
        apply_probability=1.0, weights=boosted, seed=17
    )
    one_of = pipeline.transforms[0]
    assert one_of.transforms_ps == pytest.approx(boosted_expected, abs=1e-6)
    # The mix must still be non-uniform — this is what the fix protects.
    assert len(set(one_of.transforms_ps)) > 1


def test_weight_overrides_can_reweight_a_single_family() -> None:
    """A zero weight must remove a family from the mix, not be clamped away."""
    overrides = {"rain": 0.0}
    pipeline = build_road_condition_pipeline(
        apply_probability=1.0, weights=overrides, seed=19
    )
    one_of = pipeline.transforms[0]
    assert isinstance(one_of, A.OneOf)
    assert len(one_of.transforms) == len(SELECTED_TRANSFORMS) - 1
    assert not any(isinstance(t, A.RandomRain) for t in one_of.transforms)
    # The remaining families must share the whole weight.
    assert sum(float(branch.p) for branch in one_of.transforms) == pytest.approx(
        1.0, abs=1e-6
    )


def test_excluded_transforms_are_the_geometric_family() -> None:
    """Geometric augmentation must stay out of the road-condition pipeline."""
    assert set(EXCLUDED_TRANSFORMS) == {"rotate", "shear", "scale", "mosaic"}
    assert not set(EXCLUDED_TRANSFORMS) & set(CANDIDATE_TRANSFORMS)


def test_corruption_pipeline_applies_exactly_one_family() -> None:
    for family in CORRUPTION_FAMILIES:
        pipeline = build_corruption_pipeline(family, severity="light", seed=5)
        image = _sample_image()
        result = pipeline(image=image)
        assert result["image"].shape == image.shape


def test_corruption_pipeline_is_reproducible_with_a_seed() -> None:
    image = _sample_image()
    first = build_corruption_pipeline("rain", severity="medium", seed=42)(image=image)
    second = build_corruption_pipeline("rain", severity="medium", seed=42)(image=image)
    assert np.array_equal(first["image"], second["image"])


def test_corruption_pipeline_rejects_unknown_family_and_severity() -> None:
    with pytest.raises(KeyError):
        build_corruption_pipeline("snow", severity="light")
    with pytest.raises(KeyError):
        build_corruption_pipeline("rain", severity="extreme")


def test_bounding_boxes_are_unchanged_by_photometric_transforms() -> None:
    """Photometric corruption must not move a label."""
    bbox = A.BboxParams(
        format="pascal_voc",
        label_fields=["class_labels"],
        min_visibility=0.0,
    )
    pipeline = build_corruption_pipeline("low_light", severity="heavy", seed=7)
    pipeline = A.Compose(
        [transform for transform in pipeline.transforms],  # type: ignore[attr-defined]
        bbox_params=bbox,
    )
    image = _sample_image()
    result = pipeline(
        image=image,
        bboxes=[(10.0, 12.0, 60.0, 70.0)],
        class_labels=["D20"],
    )
    xmin, ymin, xmax, ymax = result["bboxes"][0]
    assert xmin == pytest.approx(10.0)
    assert ymin == pytest.approx(12.0)
    assert xmax == pytest.approx(60.0)
    assert ymax == pytest.approx(70.0)


# --- Dataset audit on a synthetic tree ---------------------------------------


def _write_voc_xml(path: Path, *, filename: str, labels: list[str]) -> None:
    objects = "".join(
        f"<object><name>{label}</name><truncated>0</truncated><difficult>0</difficult>"
        "<bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox>"
        "</object>"
        for label in labels
    )
    path.write_text(
        f"<annotation><filename>{filename}</filename><size><width>32</width>"
        f"<height>32</height><depth>3</depth></size>{objects}</annotation>",
        encoding="utf-8",
    )


def test_audit_dataset_reports_counts_legacy_and_duplicate_paths(
    tmp_path: Path,
) -> None:
    import cv2

    root = tmp_path / "RDD2022"
    japan = root / "Japan" / "train"
    (japan / "images").mkdir(parents=True)
    (japan / "annotations" / "xmls").mkdir(parents=True)
    test_images = root / "Japan" / "test" / "images"
    test_images.mkdir(parents=True)
    norway = root / "Norway" / "train"
    (norway / "images").mkdir(parents=True)
    (norway / "annotations" / "xmls").mkdir(parents=True)

    rng = np.random.default_rng(11)
    a_pixels = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    b_pixels = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    c_pixels = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    cv2.imwrite(str(japan / "images" / "Japan_000000.jpg"), a_pixels)
    cv2.imwrite(str(japan / "images" / "Japan_000001.jpg"), a_pixels)
    cv2.imwrite(str(japan / "images" / "Japan_000002.jpg"), b_pixels)
    cv2.imwrite(str(test_images / "Japan_000003.jpg"), b_pixels)
    cv2.imwrite(str(norway / "images" / "Norway_000000.jpg"), c_pixels)

    _write_voc_xml(
        japan / "annotations" / "xmls" / "Japan_000000.xml",
        filename="Japan_000000.jpg",
        labels=["D00", "D44"],
    )
    _write_voc_xml(
        japan / "annotations" / "xmls" / "Japan_000001.xml",
        filename="Japan_000001.jpg",
        labels=["D10"],
    )
    _write_voc_xml(
        japan / "annotations" / "xmls" / "Japan_000002.xml",
        filename="Japan_000002.jpg",
        labels=["D50"],
    )

    audit = audit_dataset(root, hash_images=True, hash_size=8, include_test=False)

    assert audit["total_images"] == 4
    assert audit["total_target_instances"] == 2
    assert audit["total_legacy_instances"] == 2
    assert audit["subset_images_without_target_boxes"] == {
        "Japan/train": 1,
        "Norway/train": 1,
    }
    assert audit["subset_images_without_any_object"] == {"Norway/train": 1}
    assert audit["annotation_exporters"].get("LabelImg") == 3
    assert audit["class_totals"] == {"D00": 1, "D10": 1}
    assert audit["legacy_totals"] == {"D44": 1, "D50": 1}

    groups = audit["exact_duplicate_groups"]
    assert len(groups) == 1
    assert len(groups[0]) == 2
    assert all(path.endswith(".jpg") for path in groups[0])
    joined = " ".join(groups[0])
    assert "Japan_000000" in joined and "Japan_000001" in joined
    assert "Japan_000003" not in joined

    report = format_audit_report(audit)
    assert "byte-identical" in report.lower()
    assert groups[0][0] in report


def test_experiment_config_provides_at_least_three_training_seeds() -> None:
    config = ExperimentConfig()
    seeds = config.all_training_seeds()
    assert len(seeds) >= 3
    assert seeds[0] == config.seed
    assert len(set(seeds)) == len(seeds)
