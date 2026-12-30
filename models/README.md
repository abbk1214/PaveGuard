# models/ — exported selected classifier

This directory contains the **selected trained TensorFlow/Keras Sequential model** used by the demo, notebook and reports. It is a derived artefact of RDD2022 data (CC BY-SA 4.0).

| File | Description |
| --- | --- |
| `model.keras` | Selected EfficientNetB0 classifier, 16.32 MB (16,317,xxx bytes; well below the 50 MB AI335L limit), 4,054,695 parameters (5,124 trainable head, 4,049,571 frozen base) |
| `model_metadata.json` | Selected run, architecture, seed, thresholds, metrics, SHA-256, TF/Keras versions, scope |
| `thresholds.json` | Validation-tuned per-class thresholds: D00 0.50, D10 0.30, D20 0.20, D40 0.25 |
| `model-card.md` | Intended use, metrics, data/licence, limitations and misuse |

* **Selected run:** `efficientnet_b0_seed20241208` — chosen by the frozen fallback rule (best held-out-country macro-F1 among R4-compliant candidates) after no candidate satisfied R1/R2 jointly or R3.
* **Model SHA-256:** `f5b3032121173c5d0cdaf1a72f85e95478abb09b5e2fd76005f070921d93fb93`
* **Framework:** TensorFlow 2.22.0 (CPU), Keras 3.16.0, Python 3.12.
* **Metrics (validation-tuned thresholds):** in-country test macro-F1 0.624 (micro-F1 0.666, exact match 0.422, Hamming loss 0.193); held-out Czech macro-F1 0.185. Batch-1 CPU latency measured during training/evaluation: 21.6 ms/image at 128×128. Demo first-call latency includes TensorFlow tracing and is reported live by the app.
* **Scope:** image-level multi-label presence only — no boxes, localisation, severity, repair cost or road-safety judgement. Not deployable across countries without adaptation.

## Reproducing this export

```bash
python scripts/export_selected_model.py
```

This copies `reports/experiments/runs/<selected>/model.keras` to `models/model.keras` and regenerates `thresholds.json`, `model_metadata.json` and `model-card.md` from `reports/experiments/comparison.json` and the saved per-run metrics.

Per-run model checkpoints inside `reports/experiments/runs/**/model.keras` are **git-ignored** because they are large and reproducible from the committed index and scripts; the single selected export in `models/` is committed so the deliverable includes the trained model.

---

## `models/v2/` — optional improved classifier (separately versioned)

| File | Description |
| --- | --- |
| `model.keras` | EfficientNetB0 at 192 px with class-balanced fine-tuning — **40.43 MB**, exported verbatim from `reports/experiments/runs/efficientnet_b0_v2_seed20241208/` |
| `model_metadata.json` | thresholds, metrics, training config, SHA-256 and an explicit `baseline_comparison` block |
| `thresholds.json` | validation-only grid search: D00 0.50, D10 0.40, D20 0.65, D40 0.50 |

* **The baseline in `models/` is never modified by the V2 export** — `scripts/export_v2_model.py` refuses to write into `models/` and prints `baseline untouched: True` after verifying the SHA-256.
* V2 beats the baseline in-country (test macro-F1 **0.675** vs 0.624) but fails the pre-registered size budget (40.43 MB > 25 MB) and the held-out-country requirement (0.211 < 0.45), so **Baseline V1 remains the default** and V2 is offered as an explicit opt-in in the app's model selector.
* Evidence: `reports/model-improvement/v2-comparison.md`, `reports/experiments/comparison.md`.
* Export: `python scripts/export_v2_model.py` (refuses to overwrite `models/`).

## `models/yolo/` — object detector (Ultralytics YOLO11n)

| File | Description |
| --- | --- |
| `best.pt` | yolo11n weights, 5.23 MB, trained 16 epochs at 512 px on the leakage-audited YOLO split |

* **`*.pt` is git-ignored by this repository's policy** — the weights exist in this working tree but are *not committed*; regenerate them with `scripts/train_yolo.py` (command in `reports/experiments/yolo/yolo11n-report.md`).
* SHA-256 of the shipped copy: `657cbe1e013ea490811fe21d1e6574ec22d508e40167e6ac4e7f39cf46fb1514`.
* The detector is **object detection** (boxes + class + confidence), evaluated independently of the classifier; its results are analysis-only and are never written to the observation database.
* Test-split metrics: mAP50 0.398, mAP50-95 0.201, P 0.516, R 0.367; held-out country mAP50 0.042. Full report: `reports/experiments/yolo/yolo11n-report.md`.

---

## Licence

Derived from the official RDD2022 release (DOI `10.6084/m9.figshare.21431547.v1`), licence **CC BY-SA 4.0**. Retain attribution and share-alike terms when redistributing the model or derived data.
