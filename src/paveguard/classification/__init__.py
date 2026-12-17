"""TensorFlow/Keras image-level classification route for PaveGuard.

This package is intentionally separate from the original YOLOv8/PyTorch
detection utilities in :mod:`paveguard`. The course framework requirement is
TensorFlow/Keras with the Sequential API, so the compliant experiments frame
RDD2022 as **image-level multi-label classification**: a photo is labelled
with the set of damage classes whose boxes appear in its official Pascal VOC
annotation. It does *not* predict bounding boxes.

Modules
-------
labels
    Parse VOC XML into 4-bit class-presence targets and audit class balance.
data
    Deterministic ``tf.data`` input pipelines and photometric augmentation.
models
    Three Sequential candidates: Custom CNN, MobileNetV2, EfficientNetB0.
train
    Seed-controlled training loop with overfitting controls and timing.
evaluate
    Threshold-calibrated metrics, curves, error analysis and failure cases.
predict
    Single-image inference used by the demo application and notebook.
"""
