"""Training entry points for PaveGuard classification candidates.

Run one candidate from the command line::

    python scripts/train_classifier.py \
        --architecture mobilenet_v2 --seed 20241208 \
        --root data/raw/RDD2022 \
        --index reports/experiments/classification-index.json \
        --out reports/experiments/runs/mobilenet_v2_seed20241208

The training function is deterministic for a fixed seed (Python, NumPy and
TensorFlow seeds are set together) and saves the best validation-loss model,
history, timing and configuration in one run directory.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import tensorflow as tf

from .data import BATCH_SIZE, CLASSES, IMAGE_SIZE, make_dataset
from .labels import PARTITIONS, records_from_index
from .models import ARCHITECTURES, build_model, compile_model, parameter_summary

KERAS = tf.keras


@dataclass
class TrainConfig:
    """All hyperparameters that define one training run."""

    architecture: str
    seed: int = 20241208
    image_size: int = IMAGE_SIZE
    batch_size: int = BATCH_SIZE
    epochs: int = 20
    learning_rate: float = 1e-3
    dropout: float = 0.3
    augment: bool = True
    patience: int = 5
    min_learning_rate: float = 1e-5
    cache_train: bool = True


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _history_to_dict(history: Any) -> dict[str, list[float]]:
    return {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }


def measure_latency(
    model: KERAS.Model,
    records: Sequence[dict[str, Any]],
    image_size: int,
    sample_size: int = 64,
    batch_size: int = 1,
) -> dict[str, float]:
    """Measure average wall-clock inference latency per image on CPU/GPU.

    Uses already-decoded numpy images so the number reflects model forward
    time rather than JPEG decoding. Runs one warm-up batch, then times
    ``ceil(sample_size / batch_size)`` batches in eager mode.
    """
    if not records:
        return {"ms_per_image": float("nan")}
    count = min(sample_size, len(records))
    chunk = records[:count]
    images = []
    for record in chunk:
        raw = tf.io.read_file(record["image_path"])
        image = tf.image.decode_jpeg(raw, channels=3)
        image = tf.image.resize(
            image, (image_size, image_size), method="bilinear"
        )
        images.append(tf.cast(image, tf.float32).numpy())
    batch_count = max(1, int(np.ceil(count / batch_size)))
    padded: list[np.ndarray] = []
    for index in range(batch_count):
        start = index * batch_size
        stop = start + batch_size
        selected = images[start:stop]
        if len(selected) < batch_size:
            selected = selected + [selected[-1]] * (batch_size - len(selected))
        padded.append(np.stack(selected))

    # Warm up graph tracing and caches.
    _ = model.predict_on_batch(padded[0])
    t0 = time.perf_counter()
    for batch in padded:
        _ = model.predict_on_batch(batch)
    elapsed = time.perf_counter() - t0
    return {
        "ms_per_image": float(elapsed / (batch_count * batch_size) * 1000.0),
        "batch_size": int(batch_size),
        "images_timed": int(batch_count * batch_size),
        "warmup_batches": 1,
    }


def train_candidate(
    config: TrainConfig,
    *,
    dataset_root: Path,
    index_path: Path,
    run_dir: Path,
    verbose: int = 2,
) -> dict[str, Any]:
    """Train one candidate on the committed split and persist all artefacts."""
    if config.architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {config.architecture}")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(config.seed)

    records = records_from_index(index_path, dataset_root)
    train_records = records["train"]
    val_records = records["val"]
    test_records = records["test"]
    held_out_records = records["held_out"]

    train_ds = make_dataset(
        train_records,
        image_size=config.image_size,
        batch_size=config.batch_size,
        training=True,
        seed=config.seed,
        augment=config.augment,
        cache=config.cache_train,
    )
    val_ds = make_dataset(
        val_records,
        image_size=config.image_size,
        batch_size=config.batch_size,
        training=False,
        seed=config.seed,
        cache=True,
    )

    model = build_model(
        config.architecture,
        image_size=config.image_size,
        dropout=config.dropout,
    )
    compile_model(model, learning_rate=config.learning_rate)
    params = parameter_summary(model)

    model_path = run_dir / "model.keras"
    callbacks = [
        KERAS.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        KERAS.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=config.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        KERAS.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=max(1, config.patience // 2),
            min_lr=config.min_learning_rate,
            verbose=1,
        ),
        KERAS.callbacks.CSVLogger(str(run_dir / "history.csv")),
    ]

    print(
        f"Training {config.architecture} seed={config.seed}: "
        f"{len(train_records)} train / {len(val_records)} val / "
        f"{len(test_records)} test / {len(held_out_records)} held-out images"
    )
    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.epochs,
        callbacks=callbacks,
        verbose=verbose,
    )
    training_seconds = time.perf_counter() - t0

    # If early stopping restored weights that precede the best checkpoint,
    # prefer the checkpoint file when it exists (it is the best val-loss model).
    if model_path.exists():
        model = KERAS.models.load_model(model_path, compile=False)
        compile_model(model, learning_rate=config.learning_rate)

    latency_batch1 = measure_latency(
        model, test_records, config.image_size, sample_size=32, batch_size=1
    )
    latency_batch32 = measure_latency(
        model, test_records, config.image_size, sample_size=64, batch_size=32
    )
    if model_path.exists():
        model_bytes = model_path.stat().st_size
    else:
        model.save(model_path)
        model_bytes = model_path.stat().st_size

    run_info = {
        "config": asdict(config),
        "architecture_spec": asdict(ARCHITECTURES[config.architecture]),
        "dataset_sizes": {partition: len(records[partition]) for partition in PARTITIONS},
        "parameters": params,
        "training_seconds": float(training_seconds),
        "epochs_completed": len(history.history.get("loss", [])),
        "inference_latency": {
            "batch_1": latency_batch1,
            "batch_32": latency_batch32,
        },
        "model_path": str(model_path),
        "model_size_bytes": int(model_bytes),
        "model_size_mb": round(model_bytes / (1024 * 1024), 3),
        "history": _history_to_dict(history),
        "tensorflow_version": tf.__version__,
        "keras_version": KERAS.__version__,
    }
    (run_dir / "run.json").write_text(
        json.dumps(run_info, indent=2), encoding="utf-8"
    )
    print(
        f"Done: {training_seconds / 60:.1f} min, "
        f"{params['total_parameters']:,} params, "
        f"model {run_info['model_size_mb']:.2f} MB, "
        f"batch-1 latency {latency_batch1['ms_per_image']:.1f} ms/image"
    )
    return run_info


def describe_environment() -> dict[str, Any]:
    """Record CPU/GPU availability and versions for the experiment log."""
    return {
        "tensorflow": tf.__version__,
        "keras": KERAS.__version__,
        "python": os.sys.version,
        "cpu_cores": os.cpu_count(),
        "gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "cpus": [device.name for device in tf.config.list_physical_devices("CPU")],
    }
