# YOLO11 object-detection pipeline — training, evaluation and comparison

**Date:** 29 December 2026
**Status:** trained, evaluated on three splits, wired into the app as a **separate** model from the classifier.

This pipeline performs **object detection** (bounding boxes + class label + confidence).
It is *not* classification, it is *not* a replacement for the image-level classifier, and the
two are never described as the same thing anywhere in the product.

---

## 1. What was built

| Piece | File | Purpose |
| --- | --- | --- |
| VOC → YOLO conversion | `scripts/voc_to_yolo.py` | Reads the RDD2022 XML annotations, writes YOLO txt labels + `data/yolo/data.yaml` |
| Training | `scripts/train_yolo.py` | Trains one or more ultralytics models, then scores them |
| Evaluation | `scripts/evaluate_yolo.py` | Standalone, read-only three-split scoring → `summary.json` |
| Shared scoring | `src/paveguard/detection/evaluation.py` | **One** implementation of the metrics used by both scripts |
| Inference | `src/paveguard/detection/predict.py` | `detect_bytes()` → boxes, confidences, annotated JPEG |
| App integration | `app/app.py` → `analyze_selected()` | Model dropdown chooses classifier **or** detector |

## 2. Dataset

```
.venv/bin/python scripts/voc_to_yolo.py --root data/raw/RDD2022 --out data/yolo
```

| Split | Images | Notes |
| --- | ---: | --- |
| train | 11 820 | in-country training images |
| val | 2 534 | in-country validation (model selection) |
| test | 2 534 | in-country test (unseen images) |
| held_out | 2 829 | **Czech Republic** — held-out country, domain shift |

Box instances: D00 13 394 · D10 6 120 · D20 3 950 · D40 3 840. 6 765 images contain no
target-class box and act as background.

`data/yolo/` holds hard links to `data/raw/` images (no extra disk) and is git-ignored by the
existing `data/**/*.jpg` rule. The labels were spot-checked against an independent re-derivation
from the original XML (exact match).

Two ultralytics quirks were found and fixed during conversion:

1. a **relative** `project` gets prefixed with `runs/detect/` by ultralytics → the trainer now
   passes an absolute path;
2. ultralytics only path-joins `train/val/test/minival`, so `held_out` must be an
   **absolute** path in `data.yaml` (fixed in `voc_to_yolo.py` and patched into
   `data/yolo/data.yaml`).

## 3. Training run

```
.venv/bin/python scripts/train_yolo.py \
  --data data/yolo/data.yaml \
  --models yolo11n \
  --epochs 16 --imgsz 512 --fraction 0.6 --batch 16 \
  --project reports/experiments/yolo
```

* Run directory: `reports/experiments/yolo/yolo11n_rdd2022_16ep512f060/`
* Wall time ≈ 63 min (~4 min/epoch) on the GTX 1650 (4 GB)
* Recipe note: the first attempt at 60 epochs × 640 px measured ~62 min/epoch and was
  diagnosed as **swap thrashing**, not an AMP problem (AMP is disabled in both runs). The
  restarted 16 ep × 512 run was an order of magnitude faster for the same reason.
* Ultralytics validation plots are written under `<run>/eval/eval_<split>` because `project`
  is passed explicitly.

Weights: `models/yolo/best.pt` (copied from `<run>/weights/best.pt`),
SHA-256 `657cbe1e013ea490811fe21d1e6574ec22d508e40167e6ac4e7f39cf46fb1514`.
`*.pt` is git-ignored by this repository's policy, so the weights exist in this working tree
but are **not committed** — regenerate them with the training command above.

## 4. Evaluation (three splits, no tuning)

```
.venv/bin/python scripts/evaluate_yolo.py \
  --weights models/yolo/best.pt \
  --data data/yolo/data.yaml \
  --imgsz 512 --batch 16 \
  --out reports/experiments/yolo/yolo11n_rdd2022_16ep512f060/summary.json
```

`summary.json` records: model size, device, image count per split, mAP50, mAP50-95, mean P/R,
per-class P/R/F1, and the timing basis.

### Headline numbers — yolo11n, 16 ep, 512 px

| Split | Images | mAP50 | mAP50-95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| val | 2 534 | 0.396 | 0.193 | 0.544 | 0.357 |
| **test** | 2 534 | **0.398** | **0.201** | 0.516 | 0.367 |
| held_out (Czech) | 2 829 | 0.042 | 0.014 | 0.096 | 0.121 |

### Per-class F1

| Split | D00 | D10 | D20 | D40 |
| --- | ---: | ---: | ---: | ---: |
| val | 0.470 | 0.435 | 0.450 | 0.363 |
| test | 0.449 | 0.420 | 0.511 | 0.329 |
| held_out | 0.150 | 0.059 | 0.085 | 0.040 |

Per-class test precision / recall:

| Class | P | R |
| --- | ---: | ---: |
| D00 | 0.511 | 0.400 |
| D10 | 0.573 | 0.331 |
| D20 | 0.561 | 0.470 |
| D40 | 0.422 | 0.269 |

### Inference speed (this host, GTX 1650, 512 px)

**19.51 ms per image** — warm, single image, **in-memory BGR array**, disk I/O excluded,
5 warm-up runs discarded (`timing_basis` is recorded in `summary.json`).
An earlier figure of 57.87 ms was measured *including* disk reads and is superseded.

## 5. Size / speed comparison across every model in the product

| Model | Kind | Size | Batch-1 latency | Headline quality |
| --- | --- | ---: | ---: | --- |
| **YOLO11n** (detector) | object detection | **5.23 MB** | **19.5 ms** | test mAP50 0.398, mAP50-95 0.201 |
| Baseline V1 EfficientNetB0 (128 px) | image classification | 16.32 MB | 21.6 ms | test macro-F1 0.624 |
| V2 EfficientNetB0 (192 px) | image classification | 40.43 MB | 66.6 ms | test macro-F1 0.675 |

Latency figures are all measured on this host with the same warm/in-memory discipline where the
measurement is available (classifier figures are the batch-1 numbers recorded in each run's
`run.json`). They are **host measurements, not benchmarks of any other machine**, and the two
kinds of model are not comparable on "accuracy" — a detector's mAP and a classifier's macro-F1
answer different questions.

## 6. Honest limitations

1. **Domain shift is severe.** Held-out (Czech) mAP50 collapses from 0.398 → 0.042. This
   mirrors the classifier's held-out drop (0.675 → 0.211). Neither model is validated outside
   its training countries.
2. **16 epochs at 512 px with 60 % of the training data is a budget-limited recipe**, chosen
   because the original 60 ep × 640 estimate was ~62 h/model on this hardware. The numbers
   above are what that budget produced; they are not a claim of a state-of-the-art detector.
3. Confidence threshold 0.25 / IoU 0.7 are ultralytics defaults and were **not** tuned.
4. Recall is the weak axis (test R 0.367): most damage instances are *not* localised. The UI
   therefore never presents "no boxes" as "no damage".
5. Nothing is written to the observation database from the detector — a detector result is
   analysis only, so the `probabilities` column of the field log keeps its meaning.

## 7. How it appears in the product

* **AI Analysis → Analysis model → "Object detector · YOLO11"** selects the detector.
* Outputs: annotated image (boxes + class labels + confidences drawn), a detections table
  (class id, class, confidence, box), and a one-line box state.
* Classifier outputs (four probability bars, thresholds, report) are replaced — not mixed —
  and an explicit note says which of the two happened:
  * classifier selected → *"_Not applicable:_ the selected model is an image classifier…"*
  * detector, boxes found → *"**N box(es)** drawn on the annotated image…"*
  * detector, nothing above threshold → *"**No box drawn** — …this is not evidence that the
    road is undamaged."*
* If `models/yolo/` has no weights, the model is **not offered** in the dropdown at all.

## 8. Reproduce end to end

```bash
.venv/bin/python scripts/voc_to_yolo.py --root data/raw/RDD2022 --out data/yolo
.venv/bin/python scripts/train_yolo.py --data data/yolo/data.yaml \
    --models yolo11n --epochs 16 --imgsz 512 --fraction 0.6 --batch 16 \
    --project reports/experiments/yolo
cp reports/experiments/yolo/yolo11n_rdd2022_16ep512f060/weights/best.pt models/yolo/best.pt
.venv/bin/python scripts/evaluate_yolo.py --weights models/yolo/best.pt \
    --data data/yolo/data.yaml --imgsz 512 --batch 16 \
    --out reports/experiments/yolo/yolo11n_rdd2022_16ep512f060/summary.json
.venv/bin/python -m pytest -q
```

Evidence: `reports/experiments/yolo/yolo11n_rdd2022_16ep512f060/{summary.json,results.csv,args.yaml,plots}`.
