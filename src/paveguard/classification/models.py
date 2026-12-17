"""Three TensorFlow/Keras Sequential candidates for multi-label classification.

All models are built with ``tf.keras.Sequential`` and end in a 4-unit sigmoid
layer trained with binary cross-entropy, so one photo can carry several
damage classes at once.

Preprocessing is embedded as the first layer(s) of each Sequential model, so
every saved model accepts raw RGB pixels in ``[0, 255]``:

* Custom CNN: ``Rescaling(1/255)``.
* MobileNetV2: ``Rescaling(1/127.5, offset=-1)`` matching ImageNet
  ``mobilenet_v2.preprocess_input`` (inputs scaled to ``[-1, 1]``).
* EfficientNetB0: Keras 3's application backbone always includes its own
  Rescaling(1/255) + ImageNet Normalization layers, so it expects raw
  ``[0, 255]`` input.

Transfer-learning backbones are frozen (``trainable=False``) for these
experiments; only the classification head is fitted on the study split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import tensorflow as tf

from .data import CLASSES, IMAGE_SIZE

KERAS = tf.keras


@dataclass(frozen=True)
class ArchitectureSpec:
    """Description of one candidate architecture."""

    name: str
    display_name: str
    family: str
    pretrained: str
    rationale: str


ARCHITECTURES: dict[str, ArchitectureSpec] = {
    "custom_cnn": ArchitectureSpec(
        name="custom_cnn",
        display_name="Custom CNN (from scratch)",
        family="custom convolutional neural network",
        pretrained="none",
        rationale=(
            "Small four-block CNN trained from scratch; low parameter count, "
            "no external weights, but expected to overfit / underperform "
            "relative to ImageNet-pretrained backbones on limited data."
        ),
    ),
    "mobilenet_v2": ArchitectureSpec(
        name="mobilenet_v2",
        display_name="MobileNetV2 (ImageNet transfer)",
        family="lightweight depthwise-separable CNN",
        pretrained="ImageNet (Keras Applications, frozen base)",
        rationale=(
            "Lightweight inverted-residual CNN with about 2.3M parameters "
            "frozen as a feature extractor, followed by a small regularised "
            "classification head."
        ),
    ),
    "efficientnet_b0": ArchitectureSpec(
        name="efficientnet_b0",
        display_name="EfficientNetB0 (ImageNet transfer)",
        family="compound-scaled CNN",
        pretrained="ImageNet (Keras Applications, frozen base)",
        rationale=(
            "Compound-scaled CNN with about 4.1M parameters frozen as a "
            "feature extractor; stronger ImageNet accuracy but larger model "
            "and slower inference than MobileNetV2."
        ),
    ),
}


def build_custom_cnn(
    image_size: int = IMAGE_SIZE,
    dropout: float = 0.3,
) -> KERAS.Model:
    """Build the small from-scratch CNN using the Sequential API."""
    return KERAS.Sequential(
        [
            KERAS.layers.Input(shape=(image_size, image_size, 3), name="rgb_input"),
            KERAS.layers.Rescaling(1.0 / 255.0, name="rescale_0_1"),
            KERAS.layers.Conv2D(
                16, 3, padding="same", activation="relu", name="conv1"
            ),
            KERAS.layers.BatchNormalization(name="bn1"),
            KERAS.layers.MaxPooling2D(name="pool1"),
            KERAS.layers.Conv2D(
                32, 3, padding="same", activation="relu", name="conv2"
            ),
            KERAS.layers.BatchNormalization(name="bn2"),
            KERAS.layers.MaxPooling2D(name="pool2"),
            KERAS.layers.Conv2D(
                64, 3, padding="same", activation="relu", name="conv3"
            ),
            KERAS.layers.BatchNormalization(name="bn3"),
            KERAS.layers.MaxPooling2D(name="pool3"),
            KERAS.layers.Conv2D(
                128, 3, padding="same", activation="relu", name="conv4"
            ),
            KERAS.layers.BatchNormalization(name="bn4"),
            KERAS.layers.GlobalAveragePooling2D(name="gap"),
            KERAS.layers.Dropout(dropout, name="dropout1"),
            KERAS.layers.Dense(64, activation="relu", name="dense_features"),
            KERAS.layers.Dropout(dropout / 2.0, name="dropout2"),
            KERAS.layers.Dense(
                len(CLASSES), activation="sigmoid", name="damage_presence"
            ),
        ],
        name="paveguard_custom_cnn",
    )


def build_mobilenet_v2(
    image_size: int = IMAGE_SIZE,
    dropout: float = 0.3,
) -> KERAS.Model:
    """Build MobileNetV2 transfer model as one Sequential."""
    base = KERAS.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(image_size, image_size, 3),
        pooling=None,
    )
    base.trainable = False
    return KERAS.Sequential(
        [
            KERAS.layers.Input(shape=(image_size, image_size, 3), name="rgb_input"),
            # mobilenet_v2.preprocess_input maps [0, 255] -> [-1, 1].
            KERAS.layers.Rescaling(
                scale=1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess"
            ),
            base,
            KERAS.layers.GlobalAveragePooling2D(name="gap"),
            KERAS.layers.Dropout(dropout, name="dropout"),
            KERAS.layers.Dense(
                len(CLASSES), activation="sigmoid", name="damage_presence"
            ),
        ],
        name="paveguard_mobilenet_v2",
    )


def build_efficientnet_b0(
    image_size: int = IMAGE_SIZE,
    dropout: float = 0.3,
) -> KERAS.Model:
    """Build EfficientNetB0 transfer model as one Sequential.

    Keras 3's EfficientNetB0 application embeds its own ``Rescaling(1/255)``
    and ImageNet ``Normalization`` layers, so raw ``[0, 255]`` pixels are
    passed straight to the base (no extra preprocessing layer is added).
    """
    base = KERAS.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(image_size, image_size, 3),
        pooling=None,
    )
    base.trainable = False
    return KERAS.Sequential(
        [
            KERAS.layers.Input(shape=(image_size, image_size, 3), name="rgb_input"),
            base,
            KERAS.layers.GlobalAveragePooling2D(name="gap"),
            KERAS.layers.Dropout(dropout, name="dropout"),
            KERAS.layers.Dense(
                len(CLASSES), activation="sigmoid", name="damage_presence"
            ),
        ],
        name="paveguard_efficientnet_b0",
    )


def build_model(
    architecture: str,
    image_size: int = IMAGE_SIZE,
    dropout: float = 0.3,
) -> KERAS.Model:
    """Build an uncompiled Sequential candidate by architecture name."""
    if architecture == "custom_cnn":
        return build_custom_cnn(image_size=image_size, dropout=dropout)
    if architecture == "mobilenet_v2":
        return build_mobilenet_v2(image_size=image_size, dropout=dropout)
    if architecture == "efficientnet_b0":
        return build_efficientnet_b0(image_size=image_size, dropout=dropout)
    raise ValueError(
        f"Unknown architecture {architecture!r}; choose from {sorted(ARCHITECTURES)}"
    )


def compile_model(
    model: KERAS.Model,
    learning_rate: float = 1e-3,
) -> KERAS.Model:
    """Compile with binary cross-entropy for multi-label targets."""
    model.compile(
        optimizer=KERAS.optimizers.Adam(learning_rate=learning_rate),
        loss=KERAS.losses.BinaryCrossentropy(),
        metrics=[
            KERAS.metrics.BinaryAccuracy(name="binary_accuracy"),
            KERAS.metrics.Precision(name="precision"),
            KERAS.metrics.Recall(name="recall"),
            KERAS.metrics.AUC(multi_label=True, name="auc"),
        ],
    )
    return model


def parameter_summary(model: KERAS.Model) -> dict[str, int]:
    """Return total, trainable and non-trainable parameter counts."""
    total = int(model.count_params())
    trainable = int(
        sum(
            int(tf.size(v).numpy())
            for v in _flatten_variables(model.trainable_variables)
        )
    )
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "non_trainable_parameters": total - trainable,
    }


def _flatten_variables(nested: Any) -> list[tf.Variable]:
    """Flatten a possibly nested list/tuple of tf.Variable objects."""
    flat: list[tf.Variable] = []
    for item in nested:
        if isinstance(item, (list, tuple)):
            flat.extend(_flatten_variables(item))
        else:
            flat.append(item)
    return flat
