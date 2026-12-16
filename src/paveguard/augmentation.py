"""Targeted road-condition augmentation catalogue for PaveGuard.

Design rules for this module
----------------------------
1. **Only photometric / weather-style transforms.** Geometric transforms
   (rotation, shear, scale, mosaic) are left at the Ultralytics defaults for
   both experiments so that the *only* difference between Experiment A
   (standard) and Experiment B (augmented) is the road-condition pipeline.
2. **Transforms are not applied to labels.** Fog, rain, motion blur and
   exposure changes do not move the damage, so bounding boxes stay valid.
   The pipeline therefore only needs to touch the image.
3. **The catalogue is a superset; the selection is evidence-based.** Every
   candidate transform is registered here with its rationale, its severity
   range, and the corruption family it belongs to. The final selection was
   made **after** the Week 1 literature review and the Week 1 dataset
   inspection; it is recorded in :data:`SELECTED_TRANSFORMS` and justified
   transform by transform in ``reports/research/dataset-assessment.md`` §7.
4. **Severities are bounded.** The parameters are deliberately mild enough
   that a human annotator could still recognise the crack or pothole in the
   augmented image; anything that destroys the damage label is excluded.
5. **One corruption per image, family chosen by weight.** The training
   pipeline applies **at most one** road-condition corruption to an image,
   and the family is drawn with probability proportional to that family's
   configured weight. Applying a single family at a time keeps the
   per-corruption-family breakdown interpretable and prevents a stack of
   unrelated distortions from appearing in the training data.
6. **Clean images are retained.** Only a fraction of the training images is
   corrupted (:data:`DEFAULT_APPLY_PROBABILITY`); the rest stay clean. This
   keeps the comparison in Objective 2 honest — Arm B is Arm A *plus* a
   corruption mixture, not Arm A replaced by corrupted data.

The evaluation corruption set is generated with *fixed* seeds (Week 2) and is
applied to the *test* images only, so the same corrupted test set is used for
both Experiment A and Experiment B.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import albumentations as A

# --- Corruption families ----------------------------------------------------
#: Families used to build the synthetic corrupted-test benchmark.
CORRUPTION_FAMILIES: tuple[str, ...] = (
    "motion_blur",
    "fog_haze",
    "low_light",
    "rain",
    "brightness_contrast",
)

#: Default severity used when generating the corrupted test sets.
#: ``light`` is the default level for the headline metric; ``medium`` and
#: ``heavy`` are reported as a severity sweep.
SEVERITY_LEVELS: dict[str, dict[str, float]] = {
    "light": {"scale": 1.0},
    "medium": {"scale": 1.6},
    "heavy": {"scale": 2.2},
}

#: Probability that a training image receives **any** road-condition
#: corruption. The default keeps roughly half of the training images clean so
#: that Arm B is "Arm A plus a corruption mixture" rather than "Arm A
#: replaced by corrupted data" — this is what makes the clean-image control
#: in Objective 2 meaningful. It is a pre-registered hyper-parameter of the
#: experiment, not a claim about the dataset.
DEFAULT_APPLY_PROBABILITY = 0.5


@dataclass(frozen=True)
class TransformSpec:
    """A candidate road-condition transform."""

    name: str
    family: str
    rationale: str
    builder: Callable[[float], A.BasicTransform]
    #: **Relative weight** of this family when one corruption is drawn for a
    #: training image. The weights are normalised by Albumentations'
    #: :class:`~albumentations.OneOf`, so they define the family mix, not an
    #: independent Bernoulli probability.
    probability: float = 0.25


# --- Builders ---------------------------------------------------------------
# Each builder takes a severity ``scale`` multiplier so the same transform can
# be rendered at light / medium / heavy severity from one parameterisation.


def _motion_blur(scale: float) -> A.BasicTransform:
    # Albumentations requires an odd kernel size; a vehicle-mounted camera
    # produces directional streaks, so shifted kernels are allowed.
    max_blur = max(3, int(round(5 * scale)))
    if max_blur % 2 == 0:
        max_blur += 1
    return A.MotionBlur(blur_limit=(3, max_blur), p=1.0)


def _fog_haze(scale: float) -> A.BasicTransform:
    alpha = min(0.25, 0.05 * scale)
    return A.RandomFog(
        alpha_coef=alpha,
        fog_coef_range=(0.2, min(1.0, 0.4 * scale)),
        p=1.0,
    )


def _low_light(scale: float) -> A.BasicTransform:
    # Darken by reducing brightness and lifting contrast a little, mimicking
    # an under-exposed night/overcast capture without crushing the label.
    brightness = -min(0.6, 0.3 * scale)
    contrast = min(0.4, 0.2 * scale)
    return A.RandomBrightnessContrast(
        brightness_limit=(brightness, brightness),
        contrast_limit=(contrast, contrast),
        p=1.0,
    )


def _rain(scale: float) -> A.BasicTransform:
    drop_length = max(4, int(round(10 * scale)))
    return A.RandomRain(
        slant_range=(-8, 8),
        drop_length=drop_length,
        drop_width=1,
        blur_value=5,
        brightness_coefficient=0.85,
        rain_type="drizzle",
        p=1.0,
    )


def _brightness_contrast(scale: float) -> A.BasicTransform:
    limit = min(0.5, 0.25 * scale)
    return A.RandomBrightnessContrast(
        brightness_limit=(-limit, limit),
        contrast_limit=(-limit, limit),
        p=1.0,
    )


# --- Catalogue --------------------------------------------------------------
CANDIDATE_TRANSFORMS: dict[str, TransformSpec] = {
    "motion_blur": TransformSpec(
        name="motion_blur",
        family="motion_blur",
        rationale=(
            "Road imagery is captured from a moving vehicle; motion blur and "
            "defocus suppress fine crack texture and are a known failure mode "
            "for small-object detectors."
        ),
        builder=_motion_blur,
        probability=0.25,
    ),
    "fog_haze": TransformSpec(
        name="fog_haze",
        family="fog_haze",
        rationale=(
            "Haze and fog reduce contrast and add a bright veil, which is "
            "typical of winter/dusty conditions in several RDD2022 countries."
        ),
        builder=_fog_haze,
        probability=0.20,
    ),
    "low_light": TransformSpec(
        name="low_light",
        family="low_light",
        rationale=(
            "Night and tunnel captures are much darker; low-light frames hide "
            "shallow cracks that are the target of this study."
        ),
        builder=_low_light,
        probability=0.20,
    ),
    "rain": TransformSpec(
        name="rain",
        family="rain",
        rationale=(
            "Rain streaks add high-frequency texture and specular highlights "
            "that can be mistaken for damage features."
        ),
        builder=_rain,
        probability=0.15,
    ),
    "brightness_contrast": TransformSpec(
        name="brightness_contrast",
        family="brightness_contrast",
        rationale=(
            "Over/under-exposure across cameras and seasons shifts the global "
            "appearance; a mild jitter covers this residual variation."
        ),
        builder=_brightness_contrast,
        probability=0.25,
    ),
}

#: The transforms enabled for Experiment B.
#:
#: **Finalised after the Week 1 literature review and the Week 1 dataset
#: inspection.** The justification for each entry is in
#: ``reports/research/dataset-assessment.md`` §7 ("Selected augmentation set");
#: the summary is:
#:
#: * ``motion_blur`` (0.25) — every vehicle-mounted subset is captured from a
#:   moving platform and blur suppresses the fine crack texture that small
#:   potholes depend on.
#: * ``fog_haze`` (0.20) — haze is the mechanism that suppresses low-contrast
#:   cracks in the snowy/wet conditions documented for the held-out country.
#: * ``low_light`` (0.20) — night and tunnel captures; the published
#:   low-light road-defect literature shows this is the regime with the
#:   largest headroom.
#: * ``rain`` (0.15) — the lowest weight on purpose: rain streaks are
#:   visually confusable with cracks and are a false-positive risk for D00,
#:   not only a robustness challenge.
#: * ``brightness_contrast`` (0.25) — the dataset spans ten distinct image
#:   resolutions across twelve (sub-dataset, resolution) pairs, so global
#:   exposure variation is the largest uncontrolled nuisance variable.
#:
#: **Geometric augmentation is deliberately excluded from Arm B** and left at
#: the Ultralytics defaults for *both* arms, so that the road-condition
#: pipeline is the sole experimental variable. See :data:`EXCLUDED_TRANSFORMS`.
SELECTED_TRANSFORMS: tuple[str, ...] = (
    "motion_blur",
    "fog_haze",
    "low_light",
    "rain",
    "brightness_contrast",
)

#: Transforms that are **not** part of this module's catalogue and are left at
#: the Ultralytics defaults for **both** arms.
#:
#: Geometric transforms are deliberately kept out of the road-condition
#: pipeline so that the pipeline is the *sole* experimental variable between
#: Experiment A (standard) and Experiment B (augmented). Listing them
#: explicitly — rather than leaving the tuple empty — makes the exclusion
#: auditable instead of implicit.
EXCLUDED_TRANSFORMS: tuple[str, ...] = (
    "rotate",
    "shear",
    "scale",
    "mosaic",
)


def build_road_condition_pipeline(
    names: Sequence[str] | None = None,
    *,
    severity_scale: float = 1.0,
    weights: Mapping[str, float] | None = None,
    apply_probability: float = DEFAULT_APPLY_PROBABILITY,
    seed: int | None = None,
) -> A.Compose:
    """Build the Experiment-B augmentation pipeline.

    The pipeline applies **at most one** road-condition transform per image.
    The family is drawn with probability proportional to each transform's
    configured weight, and the whole stage is applied with probability
    ``apply_probability`` so that a documented fraction of the training images
    stays clean. Applying one transform at a time keeps the corruption
    interpretable, which matters because the study reports a
    per-corruption-family breakdown.

    Parameters
    ----------
    names:
        Names of transforms to enable. Defaults to :data:`SELECTED_TRANSFORMS`.
    severity_scale:
        Multiplier applied to every transform's severity parameters.
    weights:
        Optional per-family weight overrides, keyed by transform name. The
        weights are **normalised before** they are handed to Albumentations, so
        the documented family mix is preserved exactly (clamping a raw weight
        to 1.0 first would silently flatten the mix).
    apply_probability:
        Probability that a training image receives a corruption at all.
    seed:
        Optional seed making the pipeline reproducible.
    """
    enabled = list(names if names is not None else SELECTED_TRANSFORMS)
    unknown = [name for name in enabled if name not in CANDIDATE_TRANSFORMS]
    if unknown:
        raise KeyError(f"Unknown transform(s): {unknown}")

    overrides = dict(weights or {})
    unknown_weights = [name for name in overrides if name not in CANDIDATE_TRANSFORMS]
    if unknown_weights:
        raise KeyError(f"Unknown weight override(s): {unknown_weights}")

    raw_weights = [
        float(overrides.get(name, CANDIDATE_TRANSFORMS[name].probability))
        for name in enabled
    ]
    total_weight = sum(raw_weights)
    if total_weight <= 0:
        raise ValueError("The family weights must sum to a positive number.")

    # Normalise first, then clamp. Normalised weights sum to 1, so no single
    # weight can exceed 1.0 and the clamp only guards against a zero-weight
    # branch (which Albumentations would otherwise treat as never selectable).
    normalised = [weight / total_weight for weight in raw_weights]

    branches: list[A.BasicTransform] = []
    for name, weight in zip(enabled, normalised):
        if weight <= 0:
            # A zero weight removes the family from the mix entirely rather
            # than leaving it at a floor probability.
            continue
        spec = CANDIDATE_TRANSFORMS[name]
        branch = spec.builder(severity_scale)
        # Albumentations' OneOf normalises each member's ``p`` into a weight,
        # so the configured probability becomes the family mix.
        branch.p = weight
        branches.append(branch)

    if not branches:
        raise ValueError("At least one family must have a positive weight.")

    return A.Compose(
        [
            A.OneOf(branches, p=max(0.0, min(1.0, apply_probability))),
        ],
        seed=seed,
    )


def build_corruption_pipeline(
    family: str,
    *,
    severity: str = "light",
    seed: int | None = None,
) -> A.Compose:
    """Build a deterministic pipeline for one corruption family.

    Used to generate the corrupted *test* sets. A single family is applied at
    full probability so that the benchmark measures one corruption at a time.
    The ``seed`` makes the corrupted benchmark byte-identical between the two
    arms.
    """
    if family not in CANDIDATE_TRANSFORMS:
        raise KeyError(f"Unknown corruption family: {family}")
    if severity not in SEVERITY_LEVELS:
        raise KeyError(f"Unknown severity level: {severity}")
    scale = SEVERITY_LEVELS[severity]["scale"]
    spec = CANDIDATE_TRANSFORMS[family]
    branch = spec.builder(scale)
    branch.p = 1.0
    return A.Compose([branch], seed=seed)


def describe_catalogue() -> str:
    """Render the candidate catalogue as Markdown (used in the reports)."""
    lines = [
        "| Transform | Family | Weight | Selected for Arm B | Rationale |",
        "| --- | --- | ---: | :---: | --- |",
    ]
    for spec in CANDIDATE_TRANSFORMS.values():
        selected = "yes" if spec.name in SELECTED_TRANSFORMS else "no"
        lines.append(
            f"| `{spec.name}` | {spec.family} | {spec.probability:.2f} | {selected} "
            f"| {spec.rationale} |"
        )
    return "\n".join(lines)
