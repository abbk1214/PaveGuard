"""Build and optionally execute the reproducible PaveGuard notebooks.

The notebook loads the committed classification index and saved experiment
artefacts, verifies candidate models, displays the recorded metrics/plots,
reviews failure cases and runs single-image inference. Training is guarded by
``TRAIN = False`` so the notebook runs in under a minute; set it to True (or
run ``scripts/train_classifier.py``) to retrain the candidates from scratch.

Usage::

    python scripts/build_notebooks.py --execute
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[1]


def markdown(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def build(audience: str, selected_run: dict | None = None) -> nbf.NotebookNode:
    selected_name = (selected_run or {}).get("selected_run") or "mobilenet_v2_seed20241208"
    title = (
        "PaveGuard — AI335 Complex Computing Problem (CCP): Road-Damage Image Classification with TensorFlow/Keras"
        if audience == "ccp"
        else "PaveGuard — AI335L Semester Project: Road-Damage Image Classification with TensorFlow/Keras"
    )
    nb = nbf.v4.new_notebook()
    cells = [
        markdown(
            f"""
# {title}

**Status:** executed artefact with recorded results — prose/analysis cells must be reviewed and finalised by the team before submission.  
**Task:** image-level multi-label classification of RDD2022 road images (D00, D10, D20, D40) using **tf.keras.Sequential**. The model reports which supported classes are present in a photo; it does **not** localise damage boxes.  
**Team (4 members):** Abbas (F2024AI046, Group Leader; sole developer and committer) · Abdul Rafey (F2024AI047) · Hamza Rehan (F2024AI019) · Muhammad Ahmad (F2024AI009). **LeaderRegID:** F2024AI046. All repository commits are authored by Abbas alone; the team reports an instructor clarification that one member may perform the implementation and make the commits (user-reported approval, no written evidence held here). Teammate contributions are unverified in repository history and must be confirmed by the team.

This notebook uses the committed split index and saved runs. Training is guarded by `TRAIN = False`; set `TRAIN = True` to retrain every candidate (requires the extracted RDD2022 corpus). All reported numbers come from saved artefacts, not typed-in values.
"""
        ),
        markdown("## 1. Environment, imports and fixed seed"),
        code(
            """
import json, os, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from IPython.display import Image, display, Markdown

REPO_ROOT = Path.cwd().resolve()
while not (REPO_ROOT / "src").is_dir() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent
if not (REPO_ROOT / "src").is_dir():
    raise FileNotFoundError("Run this notebook from inside the PaveGuard repository (src/ not found).")
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.data import CLASSES, IMAGE_SIZE, make_dataset, photometric_augment
from paveguard.classification.labels import CLASS_NAMES, records_from_index
from paveguard.classification.models import ARCHITECTURES, build_model, compile_model, parameter_summary
from paveguard.classification.predict import load_saved_model, load_thresholds, predict_image
from paveguard.classification.train import TrainConfig, set_global_seed, train_candidate

SEED = 20241208
set_global_seed(SEED)
DATA_ROOT = REPO_ROOT / "data" / "raw" / "RDD2022"
INDEX = REPO_ROOT / "reports" / "experiments" / "classification-index.json"
RUNS_DIR = REPO_ROOT / "reports" / "experiments" / "runs"
COMPARISON = REPO_ROOT / "reports" / "experiments" / "comparison.json"
TRAIN = False  # set True to retrain all candidates on the committed split

print("TensorFlow:", tf.__version__)
print("Keras:", tf.keras.__version__)
print("Seed:", SEED)
print("GPUs visible to TensorFlow:", tf.config.list_physical_devices("GPU"))
print("CPUs visible to TensorFlow:", tf.config.list_physical_devices("CPU"))
if not INDEX.is_file():
    raise FileNotFoundError(f"Classification index missing: {INDEX}")
print("Index found:", INDEX)
"""
        ),
        markdown("## 2. Data loading, label construction and class balance"),
        code(
            """
payload = json.loads(INDEX.read_text(encoding="utf-8"))
audit = payload["audit"]
rows = []
for partition in ("train", "val", "test", "held_out"):
    p = audit["partitions"][partition]
    rows.append({
        "partition": partition,
        "images": p["images"],
        "negatives": p["negatives"],
        "negative_fraction": p["negative_fraction"],
        **{name: p["positives"][name] for name in CLASSES},
    })
display(pd.DataFrame(rows).set_index("partition"))
print("Legacy labels ignored during label construction:", audit["legacy_boxes_in_selected_partitions"])
print("Class names:", CLASS_NAMES)
"""
        ),
        markdown(
            """
Targets are built from the official Pascal VOC XML: bit *k* is 1 when at least one box of class *k* occurs in the image. Images with no target boxes are kept as all-zero negative examples. The split is the committed leakage-aware split from `reports/research/split-manifest.json`, with **Czech Republic held out entirely**.
"""
        ),
        code(
            """
records = records_from_index(INDEX, DATA_ROOT)
print({p: len(records[p]) for p in ("train", "val", "test", "held_out")})
sample_records = records["val"][:2]
pb = next(iter(make_dataset(sample_records, image_size=IMAGE_SIZE, batch_size=2, training=False)))
images, targets = pb
print("Decoded batch shape:", images.shape, "dtype:", images.dtype, "range:", float(tf.reduce_min(images)), float(tf.reduce_max(images)))
print("Target shape:", targets.shape, "targets:", targets.numpy().tolist())
aug = photometric_augment(images[0], seed=SEED)
print("Augmented sample shape:", aug.shape, "range:", float(tf.reduce_min(aug)), float(tf.reduce_max(aug)))
"""
        ),
        code(
            """
# Show one committed illustrative sample (CC BY-SA 4.0) per class/negative.
manifest = json.loads((REPO_ROOT / "data" / "samples" / "classification" / "MANIFEST.json").read_text())
import matplotlib.pyplot as plt
entries = manifest["samples"]
fig, axes = plt.subplots(1, len(entries), figsize=(2.6 * len(entries), 2.8))
for axis, entry in zip(np.atleast_1d(axes), entries):
    image = plt.imread(REPO_ROOT / "data" / "samples" / "classification" / entry["file"])
    axis.imshow(image)
    axis.axis("off")
    axis.set_title(", ".join(entry["labels"]) or "negative", fontsize=9)
plt.suptitle("Committed RDD2022 sample (labels from official VOC XML)", fontsize=11)
plt.tight_layout()
plt.show()
"""
        ),
        markdown("## 3. Candidate architectures (TensorFlow/Keras Sequential)"),
        code(
            """
for name in ("custom_cnn", "mobilenet_v2", "efficientnet_b0"):
    model = build_model(name, image_size=IMAGE_SIZE, dropout=0.3)
    compile_model(model)
    print(f"{name:15s} {parameter_summary(model)}")
    # Free memory before the next candidate.
    del model
    tf.keras.backend.clear_session()
"""
        ),
        markdown(
            """
All three candidates are `tf.keras.Sequential` models ending in a 4-unit sigmoid layer trained with binary cross-entropy. Normalisation/preprocessing is embedded in the model so each saved model accepts raw `[0, 255]` RGB pixels. Pretrained bases are frozen for the reported transfer-learning runs. The protocol (R1–R5) and selection rule were frozen before training in `reports/research/ccp-protocol.md`.
"""
        ),
        markdown("## 4. Training protocol and recorded runs"),
        code(
            """
config = TrainConfig(architecture="mobilenet_v2", seed=SEED)
print("Primary configuration:", config)
if TRAIN:
    for name in ("custom_cnn", "mobilenet_v2", "efficientnet_b0"):
        run_dir = RUNS_DIR / f"{name}_seed{SEED}"
        train_candidate(TrainConfig(architecture=name, seed=SEED), dataset_root=DATA_ROOT, index_path=INDEX, run_dir=run_dir, verbose=2)
else:
    print("TRAIN is False: using the saved run artefacts in", RUNS_DIR)
"""
        ),
        code(
            """
comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
rows = []
for run in comparison["runs"]:
    req = run["requirements"]
    rows.append({
        "run": run["name"], "architecture": run["architecture"], "seed": run["seed"],
        "epochs": run["epochs_completed"], "train_min": round(run["training_seconds"] / 60, 1),
        "in_country_macro_f1": round(req["macro_f1"], 3),
        "in_country_min_class_f1": round(req["min_class_f1"], 3),
        "held_out_macro_f1": round(req["heldout_macro_f1"], 3),
        "latency_ms": round(req["latency_ms"], 1), "model_mb": round(req["model_mb"], 2),
        "params": req["params"],
    })
display(pd.DataFrame(rows))
print("Selected run:", comparison["selection"]["selected_run"])
print("Selection rule:", comparison["selection"]["rule"])
if comparison["selection"].get("fallback_used"):
    print("NOTE: no candidate met both R1 and R2; frozen fallback used and shortfalls are reported.")
"""
        ),
        markdown("## 5. Evaluation: per-class metrics, thresholds and curves"),
        code(
            """
selected = comparison["selection"]["selected_run"]
run_info = json.loads((RUNS_DIR / selected / "run.json").read_text())
metrics = json.loads((RUNS_DIR / selected / "metrics.json").read_text())
print("Selected run:", selected)
print("Validation-tuned per-class thresholds (frozen before test):", metrics["thresholds"])
for partition in ("test", "held_out"):
    print(f"\\n=== {partition} (validation-tuned thresholds) ===")
    rows = []
    for name in CLASSES:
        m = metrics["partitions"][partition]["thresholds_tuned"]["per_class"][name]
        rows.append({"class": name, "name": CLASS_NAMES[name], "precision": round(m["precision"], 3),
                     "recall": round(m["recall"], 3), "f1": round(m["f1"], 3),
                     "auroc": None if m["auroc"] is None else round(m["auroc"], 3),
                     "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"]})
    display(pd.DataFrame(rows).set_index("class"))
    agg = metrics["partitions"][partition]["thresholds_tuned"]
    print("macro-F1:", round(agg["macro_f1"], 4), "micro-F1:", round(agg["micro_f1"], 4),
          "exact match:", round(agg["exact_match"], 4), "Hamming loss:", round(agg["hamming_loss"], 4))
"""
        ),
        code(
            """
run_dir = RUNS_DIR / selected
for filename in ("curves.png", "comparison.png", "per_class_f1_test.png", "confusion_test.png", "confusion_held_out.png"):
    path = REPO_ROOT / "reports" / "experiments" / filename if filename == "comparison.png" else run_dir / filename
    if path.is_file():
        print(filename)
        display(Image(filename=str(path)))
"""
        ),
        markdown("## 6. Failure-case analysis"),
        code(
            """
cases_path = run_dir / "failure_cases" / "failure_cases.json"
if cases_path.is_file():
    cases = json.loads(cases_path.read_text())
    rows = []
    for c in cases[:12]:
        rows.append({"partition": c.get("partition"), "image": c["relative_path"].split("/")[-1],
                     "true": ", ".join(c["true_labels"]) or "none",
                     "predicted": ", ".join(c["predicted_labels"]) or "none",
                     "category": c["category"], "max_prob": c["max_probability"]})
    display(pd.DataFrame(rows))
    sheet = run_dir / "failure_cases" / "failure_cases_sheet.png"
    if sheet.is_file():
        display(Image(filename=str(sheet)))
else:
    print("No failure_cases.json found for this run; run scripts/evaluate_classifier.py --failures")
"""
        ),
        markdown("## 7. Single-image inference (unseen/sample input)"),
        code(
            """
model = load_saved_model(run_dir / "model.keras")
thresholds = load_thresholds(run_dir)
entry = manifest["samples"][0]
sample_path = REPO_ROOT / "data" / "samples" / "classification" / entry["file"]
start = time.perf_counter()
result = predict_image(model, sample_path, thresholds, image_size=IMAGE_SIZE)
result["inference_ms"] = round((time.perf_counter() - start) * 1000, 2)
print("Input:", entry["file"], "| ground-truth labels:", entry["labels"])
print(json.dumps(result, indent=2))
display(Image(filename=str(sample_path)))
"""
        ),
        markdown(
            """
## 8. Interpretation and limitations
"""
        ),
        code(
            """
print("Selected run:", selected)
print("Rule:", comparison["selection"]["rule"])
print("NOTE: This section is a results summary; the report discussion must be reviewed/authored by the team.")
print("Limitations (frozen protocol): classification only (no boxes/severity/cost); subset of RDD2022 countries downloaded;")
print("single held-out country Czech has many negatives; CPU-trained frozen-base models for limited epochs;")
print("labels are derived from boxes and may miss very small boxes; CC BY-SA 4.0 applies to derived data.")
"""
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "title": title,
    }
    return nb


def execute_notebook(nb: nbf.NotebookNode, path: Path) -> None:
    from nbclient import NotebookClient

    client = NotebookClient(
        nb,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(REPO_ROOT)}},
    )
    client.execute()
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "submission")
    args = parser.parse_args()

    comparison_path = REPO_ROOT / "reports" / "experiments" / "comparison.json"
    if not comparison_path.is_file():
        print(f"Missing {comparison_path}; run scripts/compare_classifiers.py first")
        return 1
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    selected = comparison["selection"]

    targets = {
        "ccp": args.out_dir / "F2024AI046_CCP_AI335.ipynb",
        "l": REPO_ROOT / "notebooks" / "PaveGuard_AI335L_Project.ipynb",
    }
    for audience, path in targets.items():
        nb = build(audience, selected)
        if args.execute:
            execute_notebook(nb, path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            nbf.write(nb, str(path))
        print(f"Wrote {path} ({len(nb['cells'])} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
