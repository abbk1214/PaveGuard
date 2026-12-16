"""Central configuration for PaveGuard.

Every value that influences an experimental result lives here so that Week 2
baseline and Week 3 augmented runs are directly comparable.

Nothing in this module contains a trained model or a dataset copy; it only
describes *where* data lives and *how* the study is parameterised.

Dataset facts encoded here were verified against the **official RDD2022
release** (Figshare ``10.6084/m9.figshare.21431547.v1``) — see
``reports/research/dataset-assessment.md``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --- Paths ------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("PAVEGUARD_DATA_ROOT", REPO_ROOT / "data"))
RAW_ROOT = DATA_ROOT / "raw"
PROCESSED_ROOT = DATA_ROOT / "processed"
REPORTS_ROOT = REPO_ROOT / "reports"

#: RDD2022 challenge class codes and their official names.
#:
#: The *challenge* taxonomy is these four classes. The released Pascal VOC XML
#: files additionally contain legacy labels (D01, D11, D43, D44, D50, plus the
#: free-text ``Repair`` and ``Block crack``) which the organisers explicitly
#: instruct users to ignore. They are listed here so that the filtering step
#: is explicit rather than accidental.
RDD2022_CLASSES: dict[int, str] = {
    0: "D00_longitudinal_crack",
    1: "D10_transverse_crack",
    2: "D20_alligator_crack",
    3: "D40_pothole",
}

#: The only labels that may enter training or evaluation.
RDD2022_TARGET_LABELS: tuple[str, ...] = ("D00", "D10", "D20", "D40")

#: Legacy / out-of-taxonomy labels present in the released XML files, with the
#: number of boxes each contributes (verified by parsing all 38,385 official
#: train annotations).
RDD2022_LEGACY_LABELS: dict[str, int] = {
    "D44": 5057,  # white line blur
    "D50": 3581,  # other corruption
    "Repair": 1046,
    "D43": 793,  # crosswalk blur
    "D01": 179,
    "D11": 45,
    "Block crack": 3,
    "D0w0": 1,  # typo, almost certainly D00
}

#: The seven released sub-datasets. Six countries; China is split into a
#: motorbike-mounted subset and a drone (UAV) subset.
RDD2022_SUBSETS: tuple[str, ...] = (
    "China_Drone",
    "China_MotorBike",
    "Czech",
    "India",
    "Japan",
    "Norway",
    "United_States",
)

#: Capture mode per sub-dataset (from the RDD2022 data article).
RDD2022_CAPTURE_MODE: dict[str, str] = {
    "China_Drone": "UAV (DJI M600 Pro, top-down)",
    "China_MotorBike": "motorbike-mounted camera (~30 km/h)",
    "Czech": "vehicle-mounted smartphone",
    "India": "vehicle-mounted smartphone",
    "Japan": "vehicle-mounted smartphone",
    "Norway": "2x Basler on ViaPPS vehicle (stitched panorama)",
    "United_States": "Google Street View",
}

#: Official release counts (verified against the release file list).
RDD2022_RELEASE_COUNTS: dict[str, tuple[int, int]] = {
    # sub-dataset: (train images, test images)
    "China_Drone": (2401, 0),
    "China_MotorBike": (1977, 500),
    "Czech": (2829, 709),
    "India": (7706, 1959),
    "Japan": (10506, 2627),
    "Norway": (8161, 2040),
    "United_States": (4805, 1200),
}

#: The held-out country for the cross-country generalisation experiment.
#:
#: Decided **after** inspecting the released per-country counts (the brief
#: requires this). Norway is selected because it (a) is documented by the
#: RDD2022 data article (literature table row 1) as captured "without any
#: control over daytime/light", with "snow-covered areas, and conditions after
#: rain" and "overcast weather" — the adverse conditions the augmentation
#: targets; (b) uses the same vehicle-mounted capture paradigm as
#: the remaining training data, so the hold-out does not confound country
#: identity with capture mode; (c) has adequate support for all four classes
#: (D00 8,570 / D10 1,730 / D20 468 / D40 461 instances), unlike the
#: alternatives (India D10 = 68, US D40 = 135, Czech D20 = 161); and (d)
#: removes only 21 % of the training images while *improving* class balance
#: (D00 falls from 47.3 % to 39.9 % of the remaining instances).
#:
#: **China cannot be the held-out country in a clean way**: ``China_Drone`` is
#: train-only (no test images exist) and ``China_MotorBike`` is its sibling, so
#: holding out "China" would either leave drone imagery in training or
#: require holding out both subsets (4,378 images, 11.4 % of train).
HELD_OUT_COUNTRY = "Norway"

#: Sub-datasets excluded from the "held-out country" pool because they carry
#: no released test images.
TRAIN_ONLY_SUBSETS: tuple[str, ...] = ("China_Drone",)

#: Folders used when the released archive is extracted.
RDD2022_ARCHIVE_ROOT_NAME = "RDD2022"


@dataclass(frozen=True)
class SplitPolicy:
    """Description of the leakage-aware split used by every experiment.

    The official RDD2022 split is **not** usable: its test annotations are not
    public, and for Japan/India/Czech it is a per-image random draw in which
    ~95 % of test images have a training image with an adjacent filename index.
    RDD2022 also publishes no sequence identifiers, so "group by sequence"
    has to be reconstructed. This policy therefore groups by **perceptual
    hash cluster** (same-scene detection) rather than by filename, because the
    audit showed that adjacent filenames are **not** adjacent video frames.

    The split is applied **per sub-dataset**: every sub-dataset contributes to
    train, validation and internal test, so country-conditional metrics stay
    computable (rule R8 of the dataset assessment). The held-out country is
    removed from all three.
    """

    #: Target fraction of a sub-dataset's images assigned to validation.
    val_fraction: float = 0.15
    #: Target fraction of a sub-dataset's images assigned to the internal test.
    test_fraction: float = 0.15
    #: Country held out entirely for cross-country generalisation.
    held_out_country: str = HELD_OUT_COUNTRY
    #: Random seed for group assignment.
    seed: int = 20241208
    #: Optional extra seed used for the robustness/replicate runs.
    replicate_seeds: tuple[int, ...] = field(default=(7, 19, 41))
    #: Maximum Hamming distance between perceptual hashes for two images to be
    #: considered the same scene (0 = identical fingerprint).
    phash_cluster_threshold: int = 8
    #: Minimum cluster size; singleton clusters are kept as their own group.
    min_cluster_size: int = 2
    #: Minimum normalised cross-correlation for a perceptual-hash candidate
    #: pair to be accepted as the same physical scene (the same measure as
    #: the near-duplicate analysis in dataset-assessment.md §4.3).
    ncc_confirmation_threshold: float = 0.75
    #: Maximum tolerated deviation between a partition's negative-image
    #: fraction and the sub-dataset's negative-image fraction.
    negative_fraction_tolerance: float = 0.05
    #: Whether byte-identical images (same SHA-256) are scrubbed before the
    #: split is built. The audit found one train/train pair and one
    #: train/test pair in the United_States subset.
    remove_exact_duplicates: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    """Frozen experiment definition shared by baseline (A) and augmented (B)."""

    model: str = "yolov8n.pt"
    imgsz: int = 640
    epochs: int = 100
    batch: int = 16
    seed: int = 20241208
    #: Additional **training** seeds for the ≥ 3-seed reporting requirement.
    #: Training replicates are a separate axis from
    #: :attr:`SplitPolicy.replicate_seeds` (which varies only the
    #: cluster-to-partition assignment); both axes must be varied.
    replicate_training_seeds: tuple[int, ...] = field(default=(7, 19, 41))
    workers: int = 4
    device: str = "0"
    patience: int = 50
    split: SplitPolicy = field(default_factory=SplitPolicy)

    def all_training_seeds(self) -> tuple[int, ...]:
        """Every training seed required by the ≥ 3-seed rule (primary first)."""
        return (self.seed, *self.replicate_training_seeds)


#: Experiment A — standard pretrained YOLOv8n (Ultralytics defaults only).
BASELINE_EXPERIMENT = ExperimentConfig()

#: Experiment B — identical to A except for the targeted augmentation pipeline.
#: The concrete transforms are selected after the Week 1 research + dataset
#: audit and are listed in ``paveguard.augmentation.build_road_condition_pipeline``.
AUGMENTED_EXPERIMENT = ExperimentConfig()
