"""Train PaveGuard classifier **V2** — an improved, separately-versioned run.

Baseline V1 (`models/model.keras`, `models/thresholds.json`, the frozen
`predict.py` pipeline and the committed experiment runs) is never modified.
This script writes a new run directory in the same artefact format as
baseline runs, so the existing evaluation tooling works unchanged.

What V2 changes (and why — evidence in
``reports/model-improvement/baseline-error-analysis.md``):

* **Resolution 128 → 192** — thin transverse/alligator cracks lose detail at
  128 px; the baseline's confident misses are concentrated in thin-crack
  classes.
* **Class-balanced sample weights** — train images containing D40 are ~4x
  rarer than D00; BCE without weighting under-trains rare classes
  (baseline test recall: D40 0.540, D20 0.642).
* **Extended, label-safe augmentation** — horizontal flip (preserves the
  crack-vs-road geometry: a longitudinal crack stays longitudinal under
  mirroring), wider photometric jitter, gaussian noise, occasional blur and
  a mild random zoom. The baseline's held-out partition is darker and
  blurrier (mean brightness ~121 vs ~140), so photometric robustness is a
  targeted fix for the observed domain shift.
* **Two-phase training** — phase A trains the head at 1e-3 (as baseline);
  phase B fine-tunes the top third of the EfficientNetB0 base at 1e-4 with
  early stopping, so ImageNet features adapt to road imagery instead of
  staying frozen.

Thresholds are tuned **on the validation partition only** (same grid-search
protocol as baseline) and frozen before any test evaluation.

Usage
-----
    python scripts/train_classifier_v2.py \
        --root data/raw/RDD2022 \
        --index reports/experiments/classification-index.json \
        --out reports/experiments/runs/efficientnet_b0_v2_seed20241208
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.data import AUTOTUNE, CLASSES  # noqa: E402
from paveguard.classification.evaluate import evaluate_run  # noqa: E402
from paveguard.classification.labels import (  # noqa: E402
    PARTITIONS,
    records_from_index,
)
from paveguard.classification.models import (  # noqa: E402
    ARCHITECTURES,
    build_efficientnet_b0,
    compile_model,
    parameter_summary,
)
from paveguard.classification.train import (  # noqa: E402
    measure_latency,
    set_global_seed,
)

KERAS = tf.keras


@dataclass
class V2Config:
    """Hyperparameters for the V2 run."""

    architecture: str = "efficientnet_b0"
    seed: int = 20241208
    image_size: int = 192
    batch_size: int = 32
    phase_a_epochs: int = 12
    phase_b_epochs: int = 15
    head_learning_rate: float = 1e-3
    finetune_learning_rate: float = 1e-4
    dropout: float = 0.3
    patience: int = 6
    min_learning_rate: float = 1e-5
    # Host has 7 GB RAM; the 192px train cache alone would be ~1.3 GB, so the
    # cache is off by default here (decode cost is small vs. training time).
    cache_train: bool = False
    class_weight_cap: float = 10.0
    unfreeze_prefixes: tuple[str, ...] = ("block6", "block7", "top")
    augment: str = "v2-flip-photometric-noise-blur-zoom"
    model_version: str = "efficientnet-b0-v2-seed20241208"


# ---------------------------------------------------------------------------
# Label-safe augmentation (V2 only; baseline data.py is untouched)
# ---------------------------------------------------------------------------


def _gaussian_kernel() -> tf.Tensor:
    kernel = tf.constant(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]
    )
    kernel = kernel / tf.reduce_sum(kernel)
    return tf.tile(kernel[:, :, None, None], [1, 1, 3, 1])


def augment_v2(image: tf.Tensor, seed: int) -> tf.Tensor:
    """Label-safe augmentation for road-damage imagery.

    All transforms preserve the crack-vs-road relationship: mirroring keeps a
    longitudinal crack longitudinal, small rotations/zooms keep orientation
    classes intact, and photometric changes never alter labels. Hue jitter is
    deliberately mild (±0.05) because road/surface discrimination is partly
    colour-based.
    """
    image = tf.image.random_flip_left_right(image, seed=seed)
    image = tf.image.random_brightness(image, max_delta=25.0, seed=seed + 1)
    image = tf.image.random_contrast(image, 0.8, 1.25, seed=seed + 2)
    image = tf.image.random_saturation(image, 0.8, 1.25, seed=seed + 3)
    image = tf.image.random_hue(image, max_delta=0.05, seed=seed + 4)

    # Mild random zoom: crop a central window of 85-100% then resize back.
    zoom = tf.random.uniform([], 0.85, 1.0, seed=seed + 5)
    shape = tf.shape(image)
    crop_h = tf.cast(tf.cast(shape[0], tf.float32) * zoom, tf.int32)
    crop_w = tf.cast(tf.cast(shape[1], tf.float32) * zoom, tf.int32)
    max_off_h = shape[0] - crop_h
    max_off_w = shape[1] - crop_w
    off_h = tf.random.uniform([], 0, max_off_h + 1, dtype=tf.int32, seed=seed + 6)
    off_w = tf.random.uniform([], 0, max_off_w + 1, dtype=tf.int32, seed=seed + 7)
    image = tf.image.crop_to_bounding_box(image, off_h, off_w, crop_h, crop_w)
    image = tf.image.resize(image, shape[:2], method="bilinear")

    # Sensor noise (gaussian, sigma <= 8/255).
    noise = tf.random.normal(tf.shape(image), mean=0.0, stddev=8.0, seed=seed + 8)
    image = image + noise

    # Occasional slight blur (simulates motion/defocus).
    image = tf.cond(
        tf.random.uniform([], seed=seed + 9) < 0.25,
        lambda: tf.nn.depthwise_conv2d(
            image[None, ...], _gaussian_kernel(), strides=[1, 1, 1, 1],
            padding="SAME",
        )[0],
        lambda: image,
    )
    return tf.clip_by_value(image, 0.0, 255.0)


# ---------------------------------------------------------------------------
# Datasets with sample weights
# ---------------------------------------------------------------------------


def compute_class_weights(
    targets: np.ndarray, cap: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-class positive weights (neg/pos, capped) and per-sample weights."""
    positives = targets.sum(axis=0)
    negatives = targets.shape[0] - positives
    pos_weights = np.minimum(
        cap, negatives / np.maximum(positives, 1.0)
    ).astype(np.float32)
    sample_weights = np.ones(targets.shape[0], dtype=np.float32)
    for row in range(targets.shape[0]):
        present = targets[row] > 0.5
        if present.any():
            sample_weights[row] = float(np.mean(pos_weights[present]))
    return pos_weights, sample_weights


def make_v2_dataset(
    records: list[dict[str, Any]],
    *,
    image_size: int,
    batch_size: int,
    training: bool,
    seed: int,
    sample_weights: np.ndarray | None = None,
    cache: bool = True,
) -> tf.data.Dataset:
    """Dataset yielding ``(image, target, weight)`` with V2 augmentation."""
    paths = np.asarray([r["image_path"] for r in records], dtype=str)
    targets = np.asarray(
        [r["target"] for r in records], dtype=np.float32
    ).reshape(-1, len(CLASSES))
    if sample_weights is None:
        sample_weights = np.ones(len(records), dtype=np.float32)

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, targets, sample_weights)
    )

    def load(path, target, weight):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image = tf.image.resize(image, (image_size, image_size), method="bilinear")
        image = tf.cast(image, tf.uint8)  # cache compactly
        return image, target, weight

    ds = ds.map(load, num_parallel_calls=AUTOTUNE)
    if cache:
        ds = ds.cache()
    if training:
        def augment(image, target, weight):
            image = augment_v2(tf.cast(image, tf.float32), seed=seed)
            return image, target, weight

        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
        ds = ds.shuffle(2000, seed=seed, reshuffle_each_iteration=True)
    else:
        ds = ds.map(
            lambda image, target, weight: (
                tf.cast(image, tf.float32), target, weight
            ),
            num_parallel_calls=AUTOTUNE,
        )
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _history_merge(*histories: dict[str, list[float]]) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = {}
    for history in histories:
        for key, values in history.items():
            merged.setdefault(key, []).extend(values)
    return merged


def _unfreeze_base(model: tf.keras.Model, prefixes: tuple[str, ...]) -> int:
    """Unfreeze top-of-base layers whose names start with *prefixes*."""
    base = model.layers[0]
    base.trainable = True
    unfrozen = 0
    for layer in base.layers:
        if any(layer.name.startswith(p) for p in prefixes):
            layer.trainable = True
            unfrozen += 1
        else:
            layer.trainable = False
    return unfrozen


def train_v2(config: V2Config, dataset_root: Path, index_path: Path, run_dir: Path) -> dict:
    if config.architecture != "efficientnet_b0":
        raise ValueError("V2 training currently supports efficientnet_b0 only")
    run_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(config.seed)

    records = records_from_index(index_path, dataset_root)
    train_targets = np.asarray(
        [r["target"] for r in records["train"]], dtype=np.float32
    ).reshape(-1, len(CLASSES))
    pos_weights, sample_weights = compute_class_weights(
        train_targets, config.class_weight_cap
    )
    print("Class positive weights:", dict(zip(CLASSES, pos_weights.round(2))))

    train_ds = make_v2_dataset(
        records["train"], image_size=config.image_size,
        batch_size=config.batch_size, training=True, seed=config.seed,
        sample_weights=sample_weights, cache=config.cache_train,
    )
    val_ds = make_v2_dataset(
        records["val"], image_size=config.image_size,
        batch_size=config.batch_size, training=False, seed=config.seed,
        cache=True,
    )

    model = build_efficientnet_b0(
        image_size=config.image_size, dropout=config.dropout
    )
    compile_model(model, learning_rate=config.head_learning_rate)
    model_path = run_dir / "model.keras"
    common_callbacks = lambda: [  # noqa: E731
        KERAS.callbacks.ModelCheckpoint(
            filepath=str(model_path), monitor="val_loss", mode="min",
            save_best_only=True, verbose=1,
        ),
        KERAS.callbacks.ReduceLROnPlateau(
            monitor="val_loss", mode="min", factor=0.5,
            patience=max(1, config.patience // 2),
            min_lr=config.min_learning_rate, verbose=1,
        ),
    ]

    print(f"=== Phase A: head only, {config.phase_a_epochs} epochs ===")
    t0 = time.perf_counter()
    history_a = model.fit(
        train_ds, validation_data=val_ds, epochs=config.phase_a_epochs,
        callbacks=common_callbacks() + [
            KERAS.callbacks.EarlyStopping(
                monitor="val_loss", mode="min", patience=config.patience,
                restore_best_weights=True, verbose=1,
            ),
            KERAS.callbacks.CSVLogger(str(run_dir / "history_phase_a.csv")),
        ],
        verbose=2,
    )
    phase_a_seconds = time.perf_counter() - t0

    # Reload the best phase-A checkpoint before fine-tuning.
    if model_path.exists():
        model = KERAS.models.load_model(str(model_path), compile=False)

    unfrozen = _unfreeze_base(model, config.unfreeze_prefixes)
    compile_model(model, learning_rate=config.finetune_learning_rate)
    print(
        f"=== Phase B: fine-tune ({unfrozen} base layers unfrozen), "
        f"up to {config.phase_b_epochs} epochs ==="
    )
    t0 = time.perf_counter()
    history_b = model.fit(
        train_ds, validation_data=val_ds, epochs=config.phase_b_epochs,
        callbacks=common_callbacks() + [
            KERAS.callbacks.EarlyStopping(
                monitor="val_loss", mode="min", patience=config.patience,
                restore_best_weights=True, verbose=1,
            ),
            KERAS.callbacks.CSVLogger(str(run_dir / "history_phase_b.csv")),
        ],
        verbose=2,
    )
    phase_b_seconds = time.perf_counter() - t0

    # Persist the best-validation model and its metadata.
    if model_path.exists():
        model = KERAS.models.load_model(str(model_path), compile=False)
    else:  # pragma: no cover - checkpoint always written by fit
        model.save(model_path)
    compile_model(model, learning_rate=config.finetune_learning_rate)

    params = parameter_summary(model)
    latency_batch1 = measure_latency(
        model, records["test"], config.image_size, sample_size=32, batch_size=1
    )
    latency_batch32 = measure_latency(
        model, records["test"], config.image_size, sample_size=64, batch_size=32
    )
    run_info = {
        "config": {**asdict(config), "unfreeze_prefixes": list(config.unfreeze_prefixes)},
        "architecture_spec": asdict(ARCHITECTURES[config.architecture]),
        "dataset_sizes": {p: len(records[p]) for p in PARTITIONS},
        "class_positive_weights": {
            name: float(pos_weights[i]) for i, name in enumerate(CLASSES)
        },
        "parameters": params,
        "training_seconds": float(phase_a_seconds + phase_b_seconds),
        "phase_seconds": {
            "phase_a_head": float(phase_a_seconds),
            "phase_b_finetune": float(phase_b_seconds),
        },
        "epochs_completed": len(history_a.history.get("loss", []))
        + len(history_b.history.get("loss", [])),
        "inference_latency": {
            "batch_1": latency_batch1,
            "batch_32": latency_batch32,
        },
        "model_path": str(model_path),
        "model_size_bytes": int(model_path.stat().st_size),
        "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
        "history": _history_merge(history_a.history, history_b.history),
        "tensorflow_version": tf.__version__,
        "keras_version": KERAS.__version__,
        "model_version": config.model_version,
        "baseline_preserved": "models/model.keras (Baseline V1) untouched",
    }
    (run_dir / "run.json").write_text(
        json.dumps(run_info, indent=2), encoding="utf-8"
    )
    print(
        f"Trained in {(phase_a_seconds + phase_b_seconds) / 60:.1f} min "
        f"(A {phase_a_seconds / 60:.1f} + B {phase_b_seconds / 60:.1f}), "
        f"model {run_info['model_size_mb']:.2f} MB"
    )

    # Evaluate with validation-only threshold tuning (frozen before test).
    results = evaluate_run(run_dir, dataset_root=dataset_root, index_path=index_path)
    (run_dir / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    # Record the tuned thresholds in run.json (same convention as baseline).
    run_info["thresholds"] = results["thresholds"]
    run_info["threshold_source"] = results["threshold_source"]
    (run_dir / "run.json").write_text(
        json.dumps(run_info, indent=2), encoding="utf-8"
    )
    for partition in ("val", "test", "held_out"):
        tuned = results["partitions"][partition]["thresholds_tuned"]
        print(
            f"{partition:8s}: macro_f1={tuned['macro_f1']:.4f} "
            + " ".join(
                f"{n}(F1={tuned['per_class'][n]['f1']:.3f})"
                for n in CLASSES
            )
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--phase-a-epochs", type=int, default=12)
    parser.add_argument("--phase-b-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    config = V2Config(
        image_size=args.image_size,
        phase_a_epochs=args.phase_a_epochs,
        phase_b_epochs=args.phase_b_epochs,
        batch_size=args.batch_size,
        model_version=f"efficientnet-b0-v2-seed20241208-{args.image_size}px",
    )
    train_v2(config, args.root, args.index, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
