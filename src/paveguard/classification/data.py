"""Deterministic ``tf.data`` input pipelines for PaveGuard classification.

Design decisions
----------------
* Images are decoded as RGB, resized to a fixed square (default 128 x 128)
  and passed as float32 in ``[0, 255]``. Each candidate model starts with its
  own normalisation layer, so the saved Keras model accepts raw pixels and the
  same data pipeline is used for every candidate.
* Training augmentation is **photometric only** (brightness/contrast jitter).
  Horizontal/vertical flips are deliberately excluded because they swap the
  meaning of longitudinal (D00) and transverse (D10) cracks, which would
  corrupt the labels.
* Validation, in-country test and held-out-country data are never shuffled or
  augmented.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
import tensorflow as tf

IMAGE_SIZE = 128
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE
CLASSES: tuple[str, ...] = ("D00", "D10", "D20", "D40")


def decode_image(path: tf.Tensor, image_size: int = IMAGE_SIZE) -> tf.Tensor:
    """Read, decode and resize one JPEG to float32 RGB in ``[0, 255]``."""
    raw = tf.io.read_file(path)
    image = tf.io.decode_jpeg(raw, channels=3)
    image = tf.image.resize(image, (image_size, image_size), method="bilinear")
    return tf.cast(image, tf.float32)


def photometric_augment(
    image: tf.Tensor,
    seed: int = 0,
    brightness_delta: float = 20.0,
    contrast_low: float = 0.85,
    contrast_high: float = 1.15,
) -> tf.Tensor:
    """Apply label-preserving brightness/contrast jitter.

    The delta is +-20 intensity levels out of 255, and contrast is scaled in
    [0.85, 1.15]. No geometric transform is applied (see module docstring).
    """
    image = tf.image.random_brightness(image, max_delta=brightness_delta, seed=seed)
    image = tf.image.random_contrast(
        image, lower=contrast_low, upper=contrast_high, seed=seed + 1
    )
    return tf.clip_by_value(image, 0.0, 255.0)


def make_dataset(
    records: Sequence[dict[str, Any]],
    *,
    image_size: int = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
    training: bool,
    seed: int = 0,
    shuffle_buffer: int = 1000,
    augment: bool = True,
    cache: bool = True,
) -> tf.data.Dataset:
    """Build a batched ``(image, multi_label_target)`` dataset.

    Parameters
    ----------
    records:
        List of index rows containing ``image_path`` and ``target``.
    training:
        Whether to shuffle and (optionally) augment.
    augment:
        Apply photometric augmentation when ``training`` is true. Disabled
        for validation/test/held-out partitions.
    cache:
        Cache the decoded, resized uint8 images in memory. On the training
        partition this avoids re-decoding the same JPEG every epoch while the
        augmentation still runs freshly each epoch.
    """
    if not records:
        raise ValueError("Cannot build a dataset from zero records")
    paths = np.asarray([record["image_path"] for record in records], dtype=str)
    targets = np.asarray(
        [record["target"] for record in records], dtype=np.float32
    ).reshape(-1, len(CLASSES))

    ds = tf.data.Dataset.from_tensor_slices((paths, targets))

    def load(path: tf.Tensor, target: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        # Cache uint8 rasters (half the memory of float32) then cast back.
        image = tf.cast(decode_image(path, image_size), tf.uint8)
        return image, target

    ds = ds.map(load, num_parallel_calls=AUTOTUNE)
    if cache:
        ds = ds.cache()
    if training:
        if augment:
            ds = ds.map(
                lambda image, target: (
                    photometric_augment(tf.cast(image, tf.float32), seed=seed),
                    target,
                ),
                num_parallel_calls=AUTOTUNE,
            )
        else:
            ds = ds.map(
                lambda image, target: (tf.cast(image, tf.float32), target),
                num_parallel_calls=AUTOTUNE,
            )
        ds = ds.shuffle(shuffle_buffer, seed=seed, reshuffle_each_iteration=True)
    else:
        ds = ds.map(
            lambda image, target: (tf.cast(image, tf.float32), target),
            num_parallel_calls=AUTOTUNE,
        )
    ds = ds.batch(batch_size, drop_remainder=False)
    return ds.prefetch(AUTOTUNE)


def dataset_cardinality(
    records: Sequence[dict[str, Any]], batch_size: int = BATCH_SIZE
) -> int:
    """Number of batches for a record list."""
    return int(np.ceil(len(records) / batch_size))
