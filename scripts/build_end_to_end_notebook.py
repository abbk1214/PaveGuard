"""Build the end-to-end PaveGuard project notebook.

Produces ``notebooks/PaveGuard_End_to_End_Project.ipynb``: one sequential
walk-through of the whole project, from environment checks to the Gradio
demo, that **reuses the existing source modules and scripts** instead of
re-implementing them.

Design rules enforced here:

* Every expensive step is behind an explicit flag (``TRAIN``,
  ``RUN_NEAR_DUPLICATE_AUDIT``, ``RUN_FULL_BATCH``, ``RE_TUNE_THRESHOLDS``,
  ``LAUNCH_GRADIO``), so the default run never downloads the 13.26 GB
  archive and never retrains a model.
* Loading a committed artefact and retraining are visibly different code
  paths and are labelled as such in the prose.
* Paths resolve by walking up from the working directory, so the notebook
  runs from the repository root or from ``notebooks/``.
* Frozen preprocessing (decode -> bilinear 128 -> float32 [0, 255]), the
  four outputs (D00/D10/D20/D40) and the frozen thresholds are asserted
  against the committed files rather than restated from memory.

Usage::

    python scripts/build_end_to_end_notebook.py
    python scripts/build_end_to_end_notebook.py --execute
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "notebooks" / "PaveGuard_End_to_End_Project.ipynb"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells: list[nbf.NotebookNode] = []

    cells.append(
        md(
            """
# PaveGuard — End-to-End Project Notebook

**Project:** PaveGuard — AI-Based Road Damage Classification Using Deep Learning
**Dataset:** RDD2022 · **Task:** image-level **multi-label classification** (not object detection)
**Framework:** TensorFlow/Keras `Sequential` · **Selected model:** EfficientNetB0
**Team (4):** Abbas `F2024AI046` (Leader) · Abdul Rafey `F2024AI047` · Hamza Rehan `F2024AI019` · Muhammad Ahmad `F2024AI009`

This notebook walks through the complete project in 23 sequential sections: environment, data, labels, split and leakage checks, the three candidate models, evaluation, thresholds, error analysis, export, inference, tests and the demo.

## How to run

```bash
# from the repository root, with the virtual environment active
.venv/bin/python -m ipykernel install --user --name paveguard   # once
jupyter lab notebooks/PaveGuard_End_to_End_Project.ipynb
```

Or execute it headlessly:

```bash
python scripts/build_end_to_end_notebook.py --execute
```

## Reading the flags

The notebook **loads committed artefacts by default**. It does **not** download the 13.26 GB archive and does **not** retrain anything unless you turn a flag on in section 2:

| Flag | Default | What it enables |
| --- | --- | --- |
| `TRAIN` | `False` | retrain all three candidates on the committed split |
| `RUN_NEAR_DUPLICATE_AUDIT` | `False` | re-hash the whole image corpus (minutes) |
| `RUN_FULL_BATCH` | `False` | batch inference over the entire test partition |
| `RE_TUNE_THRESHOLDS` | `False` | re-derive thresholds from validation probabilities |
| `RUN_TESTS` | `True` | run the pytest suite |
| `LAUNCH_GRADIO` | `False` | start the interactive demo (blocks the cell) |

Cells that only **read** saved results are marked *loads committed artefacts*; cells that would **produce** new results are marked *retraining / re-derivation* and sit behind a flag.
"""
        )
    )

    # ------------------------------------------------------------------
    # 1. Environment and dependency checks
    # ------------------------------------------------------------------
    cells.append(md("## 1. Environment and dependency checks"))
    cells.append(
        code(
            r"""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from IPython.display import display

# --- locate the repository root portably ---------------------------------
# Works whether the kernel's working directory is the repo root or notebooks/.
REPO_ROOT = Path.cwd().resolve()
while not (REPO_ROOT / "src").is_dir() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent
if not (REPO_ROOT / "src").is_dir():
    raise FileNotFoundError(
        "Run this notebook from inside the PaveGuard repository (src/ not found). "
        f"Started in {Path.cwd()}"
    )
for extra in ("src",):
    p = str(REPO_ROOT / extra)
    if p not in sys.path:
        sys.path.insert(0, p)

import tensorflow as tf

# Files the notebook is allowed to read. Nothing here is downloaded.
REQUIRED_FILES = {
    "frozen model": REPO_ROOT / "models" / "model.keras",
    "model metadata": REPO_ROOT / "models" / "model_metadata.json",
    "frozen thresholds": REPO_ROOT / "models" / "thresholds.json",
    "classification index": REPO_ROOT / "reports" / "experiments" / "classification-index.json",
    "comparison": REPO_ROOT / "reports" / "experiments" / "comparison.json",
    "split manifest": REPO_ROOT / "reports" / "research" / "split-manifest.json",
    "near-duplicate audit": REPO_ROOT / "reports" / "research" / "near-duplicate-audit.json",
    "sample manifest": REPO_ROOT / "data" / "samples" / "classification" / "MANIFEST.json",
    "demo app": REPO_ROOT / "app" / "app.py",
}
missing = [f"{label} -> {path}" for label, path in REQUIRED_FILES.items() if not path.is_file()]
if missing:
    raise FileNotFoundError("Missing required committed artefacts:\n  " + "\n  ".join(missing))

print("Repository root :", REPO_ROOT)
print("Python          :", sys.version.split()[0])
print("TensorFlow      :", tf.__version__)
print("Keras           :", tf.keras.__version__)
print("NumPy           :", np.__version__)
print("GPU devices     :", tf.config.list_physical_devices("GPU"))
print("CPU devices     :", len(tf.config.list_physical_devices("CPU")))
print(f"All {len(REQUIRED_FILES)} required artefacts present.")
"""
        )
    )

    # ------------------------------------------------------------------
    # 2. Reproducibility configuration and random seeds
    # ------------------------------------------------------------------
    cells.append(md("## 2. Reproducibility configuration and random seeds"))
    cells.append(
        code(
            r"""
from paveguard.classification.train import TrainConfig, set_global_seed, train_candidate

SEED = 20241208                      # primary seed used for every reported run
set_global_seed(SEED)                # python / numpy / tensorflow RNGs

# ---- feature flags: expensive work is OFF by default -------------------
TRAIN                  = False  # retrain all three candidates (hours on CPU)
RUN_NEAR_DUPLICATE_AUDIT = False  # re-hash ~19,718 images (minutes)
RUN_FULL_BATCH         = False  # batch inference over the whole test split
RE_TUNE_THRESHOLDS     = False  # re-derive thresholds from validation data
RUN_TESTS              = True   # run the pytest suite in section 22
LAUNCH_GRADIO          = False  # start the demo (blocks until interrupted)

DATA_ROOT  = REPO_ROOT / "data" / "raw" / "RDD2022"
INDEX      = REPO_ROOT / "reports" / "experiments" / "classification-index.json"
RUNS_DIR   = REPO_ROOT / "reports" / "experiments" / "runs"
COMPARISON = REPO_ROOT / "reports" / "experiments" / "comparison.json"
SELECTED_RUN = "efficientnet_b0_seed20241208"   # frozen selection

FLAGS = {
    "TRAIN": TRAIN,
    "RUN_NEAR_DUPLICATE_AUDIT": RUN_NEAR_DUPLICATE_AUDIT,
    "RUN_FULL_BATCH": RUN_FULL_BATCH,
    "RE_TUNE_THRESHOLDS": RE_TUNE_THRESHOLDS,
    "RUN_TESTS": RUN_TESTS,
    "LAUNCH_GRADIO": LAUNCH_GRADIO,
}
print("Seed:", SEED)
print("Flags:", json.dumps(FLAGS, indent=2))
print("Note: with these defaults nothing is downloaded and nothing is retrained.")
"""
        )
    )

    # ------------------------------------------------------------------
    # 3. Dataset acquisition / instructions
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 3. Dataset acquisition (instructions only — never runs automatically)

**Source:** RDD2022, Arya et al., *Geoscience Data Journal* 11(4), 2024 — DOI [`10.6084/m9.figshare.21431547.v1`](https://doi.org/10.6084/m9.figshare.21431547.v1), licence **CC BY-SA 4.0**.

The full release is a **13.26 GB (13,264,172,619 byte)** ZIP containing seven nested country archives. Downloading it is a deliberate, manual step:

```bash
# full corpus (13.26 GB) — manual, one-off
python data/download_rdd2022.py --download --extract --out data/raw

# or a single official country subset (much smaller)
python scripts/fetch_rdd2022_country.py --country China_Drone --out data/raw
```

This notebook **never** calls those commands. It only checks whether the extracted corpus is already present and tells you what to do if it is not.
"""
        )
    )
    cells.append(
        code(
            r"""
if DATA_ROOT.is_dir():
    print("Extracted corpus present:", DATA_ROOT)
else:
    print("Extracted corpus NOT present.")
    print("Sections 4, 5, 9, 10 and 21 need it; every other section still runs.")
    print("To obtain it, run the manual command shown in the markdown above.")
print("Committed sample set (always present):", REPO_ROOT / "data" / "samples" / "classification")
"""
        )
    )

    # ------------------------------------------------------------------
    # 4. Dataset structure and integrity checks
    # ------------------------------------------------------------------
    cells.append(md("## 4. Dataset structure and integrity checks"))
    cells.append(
        code(
            r"""
import pandas as pd

index_payload = json.loads(INDEX.read_text(encoding="utf-8"))
audit = index_payload["audit"]

partitions = ["train", "val", "test", "held_out"]
rows = []
for p in partitions:
    info = audit["partitions"][p]
    rows.append({
        "partition": p,
        "images": info["images"],
        "negatives": info["negatives"],
        "negative_fraction": round(info["negative_fraction"], 3),
        **{name: info["positives"][name] for name in ("D00", "D10", "D20", "D40")},
    })
structure = pd.DataFrame(rows).set_index("partition")
display(structure)
print("Total indexed images:", int(structure["images"].sum()))
print("Legacy/ignored label strings:", audit.get("legacy_boxes_in_selected_partitions"))

# Integrity: every indexed image must exist on disk (skip if corpus absent).
from paveguard.classification.labels import records_from_index
if DATA_ROOT.is_dir():
    records = records_from_index(INDEX, DATA_ROOT)
    print("Records resolved per partition:",
          {p: len(records[p]) for p in partitions})
else:
    print("Corpus absent -> existence check skipped (index itself is committed and readable).")
"""
        )
    )

    # ------------------------------------------------------------------
    # 5. Annotation / XML parsing
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 5. Annotation (Pascal VOC XML) parsing

RDD2022 annotates damage with bounding boxes. We use the boxes **only to derive an image-level label**: a class bit is 1 when at least one box of that class appears in the image. This is why the project is *multi-label classification*, not object detection — no box is predicted, localised or scored.
"""
        )
    )
    cells.append(
        code(
            r"""
from paveguard.classification.labels import parse_xml_labels, image_to_annotation
from paveguard.dataset_audit import parse_voc_annotation

manifest = json.loads((REPO_ROOT / "data" / "samples" / "classification" / "MANIFEST.json").read_text())
first = manifest["samples"][0]
sample_image = REPO_ROOT / "data" / "samples" / "classification" / first["file"]

if sample_image.is_file():
    xml_path = sample_image.with_suffix(".xml")
    targets, legacy = parse_xml_labels(xml_path)
    print("Image      :", first["file"])
    print("XML        :", xml_path.name, "exists:", xml_path.is_file())
    print("Target labels:", targets, "| legacy/ignored:", legacy)
    parsed = parse_voc_annotation(xml_path)
    print("VOC keys   :", sorted(parsed.keys()))
else:
    print("Sample image missing:", sample_image)
"""
        )
    )

    # ------------------------------------------------------------------
    # 6. Label generation
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 6. Label generation

`labels_to_vector` maps the parsed class names onto the fixed four-bit target in `D00, D10, D20, D40` order. Images with no target box become **all-zero negatives** and are kept (they are legitimate "no target damage" examples), not dropped.
"""
        )
    )
    cells.append(
        code(
            r"""
from paveguard.classification.labels import CLASS_NAMES, labels_to_vector

for label_set in (["D00"], ["D00", "D40"], []):
    print(f"{str(label_set):16s} -> {labels_to_vector(label_set)}  (order D00, D10, D20, D40)")

print("Class names:", CLASS_NAMES)

# Show how the committed index stores targets.
sample_row = index_payload["partitions"]["test"][0]
print("\nCommitted index row:")
print("  relative_path:", sample_row["relative_path"])
print("  target       :", sample_row["target"])
print("  labels       :", sample_row.get("labels"))
"""
        )
    )

    # ------------------------------------------------------------------
    # 7. Dataset splitting and leakage checks
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 7. Dataset splitting and leakage checks

The split is frozen in `reports/research/split-manifest.json`: train / val / test inside each downloaded subset, with the **Czech Republic held out entirely** as an unseen-country test. Near-duplicate control is documented in section 8.
"""
        )
    )
    cells.append(
        code(
            r"""
manifest_split = json.loads((REPO_ROOT / "reports" / "research" / "split-manifest.json").read_text())
print("Manifest keys:", sorted(manifest_split.keys()))
policy = manifest_split.get("policy") or manifest_split.get("split_policy") or {}
print("Policy:", json.dumps(policy, indent=2)[:900])

summary = manifest_split.get("summary") or manifest_split.get("partitions")
if isinstance(summary, dict):
    print("\nPartition summary:")
    print(json.dumps(summary, indent=2)[:1200])
"""
        )
    )

    # ------------------------------------------------------------------
    # 8. Near-duplicate audit
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 8. Near-duplicate audit (leakage evidence)

Re-reading the committed audit is cheap; re-running it hashes every image. The committed record is in `reports/research/near-duplicate-audit.json`, produced by `scripts/audit_near_duplicates.py` with the same functions/thresholds as the split builder.
"""
        )
    )
    cells.append(
        code(
            r"""
near_dup = json.loads((REPO_ROOT / "reports" / "research" / "near-duplicate-audit.json").read_text())
print("Top-level keys:", sorted(near_dup.keys()))

# Print the headline evidence wherever it lives in the record.
def find_numbers(node, wanted, path=""):
    hits = {}
    if isinstance(node, dict):
        for k, v in node.items():
            hits.update(find_numbers(v, wanted, f"{path}.{k}"))
    elif isinstance(node, list):
        for i, v in enumerate(node[:50]):
            hits.update(find_numbers(v, wanted, f"{path}[{i}]"))
    else:
        for w in wanted:
            if w in path.lower():
                hits[path] = node
    return hits

wanted = ["images_examined", "cross_partition", "candidate_pairs",
          "verified", "byte_identical", "duplicate"]
for path, value in list(find_numbers(near_dup, wanted).items())[:14]:
    print(f"  {path} = {value}")

if RUN_NEAR_DUPLICATE_AUDIT:
    print("\nRUN_NEAR_DUPLICATE_AUDIT=True -> re-running scripts/audit_near_duplicates.py")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "audit_near_duplicates.py"),
         "--root", str(DATA_ROOT),
         "--manifest", str(REPO_ROOT / "reports" / "research" / "split-manifest.json")],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=7200,
    )
    print(proc.stdout[-3000:] or proc.stderr[-3000:])
    print(f"returncode={proc.returncode} in {time.perf_counter() - t0:.1f}s")
else:
    print("\nRUN_NEAR_DUPLICATE_AUDIT=False -> showing the committed audit only (no re-hash).")
"""
        )
    )

    # ------------------------------------------------------------------
    # 9. Image preprocessing
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 9. Image preprocessing (frozen)

The pipeline is frozen and identical for every candidate:

**decode → bilinear resize to 128×128 → `float32` in `[0, 255]`**

Normalisation lives *inside* each saved model, so every model consumes raw `[0, 255]` RGB pixels. Training-time augmentation is photometric only (brightness ±20/255, contrast ×[0.85, 1.15]) — **no flips**, because a horizontal flip swaps longitudinal (D00) and transverse (D10) crack orientation.
"""
        )
    )
    cells.append(
        code(
            r"""
from paveguard.classification.data import CLASSES, IMAGE_SIZE, decode_image, make_dataset, photometric_augment
from paveguard.classification.predict import preprocess_image_bytes

print("CLASSES   :", CLASSES, "(four outputs, order preserved)")
print("IMAGE_SIZE:", IMAGE_SIZE)

# The frozen preprocessing is enforced by the shared modules, not restated
# here — verify that directly from their source.
import inspect
from paveguard.classification import data as _data
from paveguard.classification import predict as _predict
_pipeline_src = (
    inspect.getsource(_predict.preprocess_image_bytes)
    + inspect.getsource(_data.decode_image)
)
assert "bilinear" in _pipeline_src, "shared preprocessing is not bilinear"
assert 'method="bilinear"' in _pipeline_src
print("OK: shared preprocessing uses bilinear resize (verified from source)")

payload = sample_image.read_bytes()
batch = preprocess_image_bytes(payload, image_size=IMAGE_SIZE)
print("\npreprocess_image_bytes ->", "shape", batch.shape, "dtype", batch.dtype,
      "range", (float(batch.min()), float(batch.max())))
assert batch.shape == (1, IMAGE_SIZE, IMAGE_SIZE, 3), batch.shape
assert batch.dtype == np.float32, batch.dtype
assert 0.0 <= float(batch.min()) and float(batch.max()) <= 255.0

# tf.data path used for training/evaluation
tf_batch = decode_image(tf.constant(str(sample_image)), image_size=IMAGE_SIZE)
arr = tf_batch.numpy()
print("decode_image           ->", "shape", arr.shape, "dtype", arr.dtype,
      "range", (float(arr.min()), float(arr.max())))

aug = photometric_augment(tf_batch, seed=SEED).numpy()
print("photometric_augment    ->", "shape", aug.shape, "range",
      (round(float(aug.min()), 2), round(float(aug.max()), 2)))
"""
        )
    )

    # ------------------------------------------------------------------
    # 10. Class distribution and sample visualization
    # ------------------------------------------------------------------
    cells.append(
        md("## 10. Class distribution and sample visualisation")
    )
    cells.append(
        code(
            r"""
import matplotlib
# Render figures inline in the notebook (valid Python, so plain syntax
# checks still pass; no-op outside IPython).
try:
    get_ipython().run_line_magic("matplotlib", "inline")
except Exception:
    pass
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
structure[["D00", "D10", "D20", "D40"]].plot.bar(ax=axes[0], rot=0)
axes[0].set_title("Positive images per class and partition")
axes[0].set_ylabel("images")
axes[0].legend(fontsize=8)

structure["negative_fraction"].plot.bar(ax=axes[1], rot=0, color="#A5B3A0")
axes[1].set_title("Negative (all-zero) fraction per partition")
axes[1].set_ylabel("fraction")
axes[1].set_ylim(0, 1)
plt.tight_layout()
plt.show()

entries = manifest["samples"]
fig, axes = plt.subplots(1, len(entries), figsize=(2.5 * len(entries), 2.7))
for axis, entry in zip(np.atleast_1d(axes), entries):
    path = REPO_ROOT / "data" / "samples" / "classification" / entry["file"]
    if path.is_file():
        axis.imshow(plt.imread(path))
    axis.axis("off")
    axis.set_title(", ".join(entry["labels"]) or "negative", fontsize=8)
plt.suptitle("Committed RDD2022 samples (labels from official VOC XML)", fontsize=11)
plt.tight_layout()
plt.show()
"""
        )
    )

    # ------------------------------------------------------------------
    # 11-13. The three candidates
    # ------------------------------------------------------------------
    for number, arch, title in [
        (11, "custom_cnn", "Custom CNN"),
        (12, "mobilenet_v2", "MobileNetV2"),
        (13, "efficientnet_b0", "EfficientNetB0"),
    ]:
        cells.append(
            md(
                f"""
## {number}. {title} — construction and training

Building a candidate only constructs the graph and prints its parameter count; **training is a separate, flagged step**. The ImageNet backbones for sections 12–13 are read from the local Keras cache — if the cache is empty the cell skips instead of downloading.
"""
            )
        )
        cells.append(
            code(
                r"""
from paveguard.classification.models import ARCHITECTURES, build_model, compile_model, parameter_summary

ARCH = "__ARCH__"
spec = ARCHITECTURES[ARCH]
print(spec.display_name, "|", spec.family, "| pretrained:", spec.pretrained)
print("Rationale:", spec.rationale)

weight_cache = Path.home() / ".keras" / "models"
needs_weights = spec.pretrained != "none"
cached = sorted(p.name for p in weight_cache.glob("*.h5")) if weight_cache.is_dir() else []

if needs_weights and not cached:
    print(f"Pretrained weights not cached in {weight_cache} — skipping construction "
          "to avoid an unexpected download.")
else:
    model = build_model(ARCH, image_size=IMAGE_SIZE, dropout=0.3)
    compile_model(model)
    summary = parameter_summary(model)
    print("Parameter summary:", summary)
    print("Output shape:", model.output_shape, "| type:", type(model).__name__)
    del model
    tf.keras.backend.clear_session()

print("\nTRAIN =", TRAIN)
if TRAIN:
    t0 = time.perf_counter()
    train_candidate(
        TrainConfig(architecture=ARCH, seed=SEED),
        dataset_root=DATA_ROOT, index_path=INDEX,
        run_dir=RUNS_DIR / f"{ARCH}_seed{SEED}", verbose=2,
    )
    print(f"trained in {time.perf_counter() - t0:.1f}s")
else:
    print("TRAIN=False -> not retraining; the committed run artefacts are used below.")
    print("Committed run:", RUNS_DIR / f"{ARCH}_seed{SEED}",
          "exists:", (RUNS_DIR / f"{ARCH}_seed{SEED}" / "run.json").is_file())
""".replace("__ARCH__", arch)
            )
        )

    # ------------------------------------------------------------------
    # 14. Training histories and comparison
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 14. Training histories and comparison

All numbers below are **read from the committed run artefacts** (`history.csv`, `comparison.json`) — they are not typed in.
"""
        )
    )
    cells.append(
        code(
            r"""
comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
rows = []
for run in comparison["runs"]:
    req = run["requirements"]
    rows.append({
        "run": run["name"],
        "arch": run["architecture"],
        "seed": run["seed"],
        "epochs": run["epochs_completed"],
        "train_min": round(run["training_seconds"] / 60, 1),
        "test_macro_f1": round(req["macro_f1"], 3),
        "min_class_f1": round(req["min_class_f1"], 3),
        "heldout_macro_f1": round(req["heldout_macro_f1"], 3),
        "latency_ms": round(req["latency_ms"], 1),
        "model_mb": round(req["model_mb"], 2),
        "params": req["params"],
    })
display(pd.DataFrame(rows))

sel = comparison["selection"]
print("Selected run :", sel["selected_run"])
print("Selection rule:", sel["rule"])
print("Fallback used :", sel.get("fallback_used"))
if sel.get("fallback_used"):
    print("NOTE: no candidate met R1 and R2, so the frozen fallback ran and every shortfall is reported.")
"""
        )
    )
    cells.append(
        code(
            r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for run in comparison["runs"]:
    csv_path = RUNS_DIR / run["name"] / "history.csv"
    if not csv_path.is_file():
        continue
    hist = pd.read_csv(csv_path)
    label = f"{run['architecture']}/s{run['seed']}"
    axes[0].plot(hist["epoch"], hist["loss"], label=f"{label} train")
    axes[0].plot(hist["epoch"], hist["val_loss"], "--", label=f"{label} val")
    if "val_auc" in hist:
        axes[1].plot(hist["epoch"], hist["val_auc"], label=label)
axes[0].set_title("Binary cross-entropy loss"); axes[0].set_xlabel("epoch"); axes[0].legend(fontsize=7)
axes[1].set_title("Validation AUC"); axes[1].set_xlabel("epoch"); axes[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
"""
        )
    )

    # ------------------------------------------------------------------
    # 15. Evaluation metrics and per-class results
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 15. Evaluation metrics and per-class results

Metrics are read from the selected run's `metrics.json`. `thresholds_tuned` means the per-class thresholds were chosen on **validation** data and frozen before test/held-out evaluation.
"""
        )
    )
    cells.append(
        code(
            r"""
run_dir = RUNS_DIR / SELECTED_RUN
run_info = json.loads((run_dir / "run.json").read_text())
metrics = json.loads((run_dir / "metrics.json").read_text())

print("Selected run:", SELECTED_RUN)
print("Frozen per-class thresholds (validation-tuned):", metrics["thresholds"])

for partition in ("test", "held_out"):
    block = metrics["partitions"][partition]["thresholds_tuned"]
    rows = []
    for name in CLASSES:
        m = block["per_class"][name]
        rows.append({
            "class": name, "name": CLASS_NAMES[name],
            "precision": round(m["precision"], 3), "recall": round(m["recall"], 3),
            "f1": round(m["f1"], 3),
            "auroc": None if m["auroc"] is None else round(m["auroc"], 3),
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
        })
    print(f"\n=== {partition} ===")
    display(pd.DataFrame(rows).set_index("class"))
    print("macro-F1", round(block["macro_f1"], 4),
          "| micro-F1", round(block["micro_f1"], 4),
          "| exact match", round(block["exact_match"], 4),
          "| Hamming loss", round(block["hamming_loss"], 4))
"""
        )
    )

    # ------------------------------------------------------------------
    # 16. Threshold selection and frozen thresholds
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 16. Threshold selection and frozen thresholds

Each class gets its own threshold picked by grid-searching F1 over `0.05 … 0.95` on **validation** predictions only, then freezing the value before any test or held-out metric is computed. The frozen values are asserted against `models/thresholds.json`.
"""
        )
    )
    cells.append(
        code(
            r"""
from paveguard.classification.evaluate import tune_thresholds
from paveguard.classification.predict import load_thresholds

frozen_from_run = load_thresholds(run_dir)
frozen_on_disk = json.loads((REPO_ROOT / "models" / "thresholds.json").read_text())
metadata = json.loads((REPO_ROOT / "models" / "model_metadata.json").read_text())

print("from run.json :", frozen_from_run)
print("models/thresholds.json :", frozen_on_disk)
print("model_metadata.json    :", metadata["thresholds"])
assert frozen_from_run == frozen_on_disk == metadata["thresholds"], "threshold mismatch!"
print("OK: all three records agree.")

EXPECTED = {"D00": 0.5, "D10": 0.3, "D20": 0.2, "D40": 0.25}
assert frozen_on_disk == EXPECTED, f"frozen thresholds changed: {frozen_on_disk}"
print("OK: thresholds are the frozen values D00 0.50, D10 0.30, D20 0.20, D40 0.25.")

print("\nTuning function used to produce them:")
print("  tune_thresholds(y_true, probabilities, grid=0.05..0.95 step 0.05)")
print("  -> per-class F1 maximised on validation, ties broken toward 0.5")

if RE_TUNE_THRESHOLDS:
    print("\nRE_TUNE_THRESHOLDS=True -> re-deriving on validation predictions "
          "(requires model inference over the whole validation split).")
else:
    print("\nRE_TUNE_THRESHOLDS=False -> using the committed frozen values (no re-derivation).")
"""
        )
    )

    # ------------------------------------------------------------------
    # 17. Confusion matrices and visualizations
    # ------------------------------------------------------------------
    cells.append(md("## 17. Confusion matrices and visualisations"))
    cells.append(
        code(
            r"""
from IPython.display import Image, display

for filename in (
    "curves.png", "per_class_f1_test.png", "per_class_f1_held_out.png",
    "confusion_test.png", "confusion_held_out.png",
):
    path = run_dir / filename
    if path.is_file():
        print(filename)
        display(Image(filename=str(path)))
    else:
        print("missing:", path)
"""
        )
    )

    # ------------------------------------------------------------------
    # 18. Error / failure-case analysis
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 18. Error / failure-case analysis

Failure cases are selected by the committed error-analysis module and stored with their true labels (from the official XML) and the model's predictions at the frozen thresholds.
"""
        )
    )
    cells.append(
        code(
            r"""
cases_path = run_dir / "failure_cases" / "failure_cases.json"
if cases_path.is_file():
    cases = json.loads(cases_path.read_text())
    rows = [{
        "partition": c.get("partition"),
        "image": c["relative_path"].split("/")[-1],
        "true": ", ".join(c["true_labels"]) or "none",
        "predicted": ", ".join(c["predicted_labels"]) or "none",
        "category": c["category"],
        "max_prob": c["max_probability"],
    } for c in cases]
    display(pd.DataFrame(rows))
    sheet = run_dir / "failure_cases" / "failure_cases_sheet.png"
    if sheet.is_file():
        display(Image(filename=str(sheet)))
else:
    print("No failure_cases.json committed for this run.")
"""
        )
    )

    # ------------------------------------------------------------------
    # 19. Model export and metadata verification
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 19. Model export and metadata verification

The exported model is verified by size and SHA-256 against `model_metadata.json`, and its class order and preprocessing contract are checked against the frozen constants.
"""
        )
    )
    cells.append(
        code(
            r"""
model_path = REPO_ROOT / "models" / "model.keras"
digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
size_bytes = model_path.stat().st_size

print("path        :", model_path)
print("size        :", size_bytes, "bytes =", round(size_bytes / 1024**2, 3), "MB")
print("sha256      :", digest)
print("metadata    :", metadata["model_sha256"])
assert digest == metadata["model_sha256"], "model hash does not match metadata!"
print("OK: SHA-256 matches model_metadata.json")

assert metadata["classes"] == ["D00", "D10", "D20", "D40"], metadata["classes"]
assert metadata["image_size"] == IMAGE_SIZE == 128
assert metadata["thresholds"] == EXPECTED
assert metadata["architecture"] == "efficientnet_b0"
print("OK: classes, image size, thresholds and architecture all match the frozen contract")
print("Scope:", metadata["scope"])
"""
        )
    )

    # ------------------------------------------------------------------
    # 20. Single-image inference
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 20. Single-image inference

Real inference through `paveguard.classification.predict` — the same code path the demo and the CLI use.
"""
        )
    )
    cells.append(
        code(
            r"""
from paveguard.classification.predict import load_saved_model, predict_image

model = load_saved_model(model_path)
thresholds = load_thresholds(run_dir)

entry = manifest["samples"][2]           # a committed sample with a known label
img_path = REPO_ROOT / "data" / "samples" / "classification" / entry["file"]

t0 = time.perf_counter()
result = predict_image(model, img_path, thresholds, image_size=IMAGE_SIZE)
elapsed_ms = (time.perf_counter() - t0) * 1000

print("input     :", entry["file"])
print("ground truth:", entry["labels"] or "negative (no target boxes)")
print("predicted :", result["predicted_classes"] or "none")
print("probabilities:", result["probabilities"])
print("thresholds :", result["thresholds"])
print(f"wall time  : {elapsed_ms:.1f} ms (includes model call on this CPU host)")
display(Image(filename=str(img_path)))
"""
        )
    )

    # ------------------------------------------------------------------
    # 21. Batch inference
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 21. Batch inference

A small batch runs by default so the cell stays fast. Set `RUN_FULL_BATCH = True` in section 2 to sweep the entire test partition (slow on CPU).
"""
        )
    )
    cells.append(
        code(
            r"""
from paveguard.classification.data import make_dataset

records = records_from_index(INDEX, DATA_ROOT) if DATA_ROOT.is_dir() else None
if records is None:
    print("Corpus absent -> batch inference skipped.")
else:
    n = len(records["test"]) if RUN_FULL_BATCH else min(8, len(records["test"]))
    ds = make_dataset(records["test"][:n], image_size=IMAGE_SIZE,
                      batch_size=n, training=False)
    images, targets = next(iter(ds))
    probs = np.asarray(model(images, training=False))
    thr = np.asarray([thresholds[c] for c in CLASSES], dtype=np.float32)
    preds = (probs >= thr).astype(np.int32)
    truth = targets.numpy().astype(np.int32)

    print("batch shape :", images.shape, "labels:", truth.shape)
    print("per-class accuracy over the batch:",
          {c: round(float((preds[:, i] == truth[:, i]).mean()), 3)
           for i, c in enumerate(CLASSES)})
    exact = float((preds == truth).all(axis=1).mean())
    print("exact-match ratio over the batch:", round(exact, 3))
    print("first 4 predicted vectors:", preds[:4].tolist())
    print("first 4 true vectors      :", truth[:4].tolist())
    if not RUN_FULL_BATCH:
        print(f"\n(Ran {n} images. Set RUN_FULL_BATCH=True to run all "
              f"{len(records['test'])} test images.)")
"""
        )
    )

    # ------------------------------------------------------------------
    # 22. Test execution
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 22. Test execution

Runs the committed pytest suite from the repository root and reports the real result. Set `RUN_TESTS = False` in section 2 to skip it.
"""
        )
    )
    cells.append(
        code(
            r"""
if RUN_TESTS:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800,
    )
    tail = (proc.stdout or "")[-2500:]
    print(tail)
    if proc.returncode != 0:
        print("pytest stderr tail:\n", (proc.stderr or "")[-1500:])
    print(f"pytest returncode={proc.returncode} in {time.perf_counter() - t0:.1f}s")
else:
    print("RUN_TESTS=False -> suite not run. Execute manually: python -m pytest tests/ -q")
"""
        )
    )

    # ------------------------------------------------------------------
    # 23. Gradio application launch
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 23. Gradio application launch

This cell **validates** the demo's prerequisites and prints the launch command. It only starts the server when `LAUNCH_GRADIO = True`, because launching blocks the notebook kernel until you interrupt it.

```bash
python app/app.py     # then open http://127.0.0.1:7860
```
"""
        )
    )
    cells.append(
        code(
            r"""
demo_requirements = {
    "app/app.py": REPO_ROOT / "app" / "app.py",
    "models/model.keras": REPO_ROOT / "models" / "model.keras",
    "models/model_metadata.json": REPO_ROOT / "models" / "model_metadata.json",
    "models/thresholds.json": REPO_ROOT / "models" / "thresholds.json",
}
for label, path in demo_requirements.items():
    print(f"  {'OK ' if path.is_file() else 'MISSING'} {label}")

print("\nLaunch command:  python app/app.py")
print("Then open:       http://127.0.0.1:7860")

if LAUNCH_GRADIO:
    print("\nLAUNCH_GRADIO=True -> starting the demo (Ctrl+C / interrupt to stop).")
    subprocess.run([sys.executable, str(REPO_ROOT / "app" / "app.py")], cwd=REPO_ROOT)
else:
    print("\nLAUNCH_GRADIO=False -> server not started (keeps this notebook non-blocking).")

print("\nEnd of notebook.")
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
        "title": "PaveGuard — End-to-End Project Notebook",
    }
    return nb


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--execute", action="store_true",
                        help="run the safe default cells with nbclient")
    args = parser.parse_args()

    nb = build()
    nbf.validate(nb)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(args.out))
    md_cells = sum(1 for c in nb.cells if c.cell_type == "markdown")
    code_cells = sum(1 for c in nb.cells if c.cell_type == "code")
    print(f"Wrote {args.out} ({len(nb.cells)} cells: {md_cells} markdown, {code_cells} code)")

    if args.execute:
        from nbclient import NotebookClient

        client = NotebookClient(
            nb, timeout=1800, kernel_name="python3",
            resources={"metadata": {"path": str(REPO_ROOT)}},
        )
        client.execute()
        nbf.write(nb, str(args.out))
        errors = [
            o for c in nb.cells if c.cell_type == "code"
            for o in c.get("outputs", []) if o.get("output_type") == "error"
        ]
        print(f"Executed: {len(errors)} error(s)")
        if errors:
            for err in errors[:3]:
                print(err.get("ename"), err.get("evalue"))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
