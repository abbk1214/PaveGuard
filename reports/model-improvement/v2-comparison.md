# Baseline V1 vs classifier V2 — measurable-improvement comparison

**Date:** 29 December 2026
**Question:** did the improved training recipe actually beat the frozen baseline, and by how much?

## 1. Rules this comparison obeys

| Rule | How it was honoured |
| --- | --- |
| Baseline is preserved, never retrained | `models/model.keras` (SHA-256 `f5b30321…93fb93`), `models/thresholds.json` and `src/paveguard/classification/predict.py` are untouched. Verified by `scripts/export_v2_model.py`, which refuses to write into `models/`. |
| Thresholds tuned on **validation only** | Both runs record `"threshold_source": "validation F1 grid search (frozen before test evaluation)"` in `metrics.json`. The test and held-out partitions were scored once, after the thresholds were frozen. |
| No threshold tuning to make images trigger | V2's thresholds (D00 0.50, D10 0.40, D20 0.65, D40 0.50) come from the val grid search, not from any individual image. |
| Baseline metrics reproduced independently | `scripts/audit_false_negatives.py` recomputed baseline val 0.616 / test 0.624 / held-out 0.185 and matched the committed figures exactly (see `baseline-error-analysis.md`). |
| New model versioned separately | `models/v2/` — never written over `models/`. |
| No fabricated numbers | Every figure below is read from `metrics.json` / `run.json` of the two run directories. |

## 2. What changed in training (V2)

| | Baseline V1 | V2 |
| --- | --- | --- |
| Architecture | EfficientNetB0 | EfficientNetB0 (same family, more training) |
| Input size | 128 px | 192 px |
| Epochs | 20 (single phase) | 27 (12 head + 15 fine-tune, early stopping) |
| Class balance | unweighted | class-balanced sample weights (D00 1.29 · D10 3.06 · D20 4.34 · D40 8.08) |
| Augmentation | light | label-safe flip + photometric + noise + blur + zoom |
| Fine-tuning | head only | head → top third of the backbone (`block6`, `block7`, `top`) |
| Learning rate | single schedule | 1e-3 head → 1e-4 fine-tune, plateau decay, patience 6 |
| Train time | 44 min | 200.8 min (85.5 + 115.3) |
| Model size | 16.317 MB | 40.432 MB |
| Batch-1 latency | 21.62 ms | 66.6 ms |

## 3. In-country **test** split (2 534 images, unseen)

Thresholds frozen; multi-label one-vs-rest scoring.

### Per-class precision / recall / F1

| Class | Baseline P | **V2 P** | Baseline R | **V2 R** | Baseline F1 | **V2 F1** | Δ F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D00 longitudinal crack | 0.777 | 0.756 | 0.798 | 0.826 | 0.788 | **0.790** | +0.002 |
| D10 transverse crack | 0.541 | 0.619 | 0.856 | 0.830 | 0.663 | **0.709** | +0.046 |
| D20 alligator crack | 0.439 | 0.584 | 0.642 | 0.698 | 0.521 | **0.636** | +0.115 |
| D40 pothole | 0.507 | 0.530 | 0.540 | 0.606 | 0.523 | **0.566** | +0.043 |
| **Macro average** | 0.566 | **0.622** | 0.709 | **0.740** | 0.624 | **0.675** | **+0.051** |

Every class improves on F1, and macro precision, macro recall *and* macro F1 all rise — the gain is not a precision-for-recall swap.

### Confusion counts (test, per class)

Counts are `tp / fp / fn / tn` over 2 534 images.

| Class | Baseline | V2 | Change |
| --- | --- | --- | --- |
| D00 | 894 / 256 / 226 / 1158 | 925 / 298 / 195 / 1116 | +31 tp, −31 fn |
| D10 | 555 / 470 / 93 / 1416 | 538 / 331 / 110 / 1555 | −17 tp, **−139 fp** |
| D20 | 340 / 434 / 190 / 1570 | 370 / 264 / 160 / 1740 | +30 tp, **−170 fp** |
| D40 | 155 / 151 / 132 / 2096 | 174 / 154 / 113 / 2093 | +19 tp, −19 fn |

Plotted confusion matrices (one-vs-rest, per class) are committed next to each run:

* Baseline — `reports/experiments/runs/efficientnet_b0_seed20241208/`
* V2 — `reports/experiments/runs/efficientnet_b0_v2_seed20241208/confusion_test.png`, `confusion_held_out.png`

### All three partitions

| Partition | Baseline macro-F1 | V2 macro-F1 | Δ |
| --- | ---: | ---: | ---: |
| val (2 534) | 0.616 | 0.670 | +0.054 |
| **test (2 534)** | **0.624** | **0.675** | **+0.051** |
| held-out country, Czech (2 829) | 0.185 | 0.211 | +0.026 |

Held-out per-class F1 (V2): D00 0.353 · D10 0.147 · D20 0.201 · D40 0.143.
Baseline held-out macro-F1 0.185 → V2 0.211. **Cross-country generalisation is still poor and is not claimed to be solved** — this is the single biggest outstanding weakness of both classifiers.

## 4. Decision — what ships

**V2 is measurably better in-country, so it ships as an optional, separately versioned model. The baseline stays frozen and remains the default.**

* `models/v2/model.keras` + `model_metadata.json` + `thresholds.json`, exported by `scripts/export_v2_model.py` (refuses to touch `models/`).
* The app's model selector offers **Baseline V1** and **V2**; neither replaces the other silently, and both state their own metrics.
* Baseline remains the default selection because it satisfies the pre-registered CCP size/latency budget (R4: ≤ 25 MB, ≤ 150 ms) and V2 does not (40.43 MB).

Against the pre-registered protocol in `reports/research/ccp-protocol.md`:

| Run | R1 macro-F1 ≥0.65 | R1 min class F1 ≥0.45 | R2 min recall ≥0.50 | R3 held-out ≥0.45 | R4 size ≤25 MB | R4 latency ≤150 ms |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline `efficientnet_b0_seed20241208` | FAIL | PASS | FAIL | FAIL | PASS | PASS |
| **V2 `efficientnet_b0_v2_seed20241208`** | **PASS** | **PASS** | **PASS** | FAIL | FAIL | PASS |

V2 is the **only** run in the experiment set that clears R1 and R2. It still fails R3 (held-out) and R4 (size), so the protocol's own selection rule — which is frozen and must not be re-cut after the fact — continues to select the baseline for the compact-model slot. Both statements are true and both are reported.

## 5. Honest limitations

1. Held-out-country macro-F1 0.211 is far below the in-country 0.675 — domain shift (Czech imagery) is unsolved.
2. V2 is 2.5× larger and ~3× slower than baseline. It is still comfortably interactive (66.6 ms/image on this host), but it is not the compact option.
3. Both models are **image-level multi-label classifiers**: no boxes, no severity, no cost, no safety assessment.
4. The training set remains imbalanced (D00 8 233 / D10 4 463 / D20 3 376 / D40 2 028); class weights reduce but do not remove the effect.
5. 1 082 damaged-but-non-target images are still treated as negatives for the four target classes — unchanged by this work.

## 6. Reproduce

```bash
# 1. train V2 (GPU, ~3.4 h on a GTX 1650)
.venv/bin/python scripts/train_classifier_v2.py

# 2. compare every run against the frozen protocol
.venv/bin/python scripts/compare_classifiers.py
#    -> reports/experiments/comparison.md

# 3. export V2 into models/v2/ (never into models/)
.venv/bin/python scripts/export_v2_model.py

# 4. verify nothing else moved
.venv/bin/python -m pytest -q
```

Evidence files:

* `reports/experiments/runs/efficientnet_b0_seed20241208/{run.json,metrics.json}`
* `reports/experiments/runs/efficientnet_b0_v2_seed20241208/{run.json,metrics.json,history_phase_a.csv,history_phase_b.csv,curves.png,confusion_test.png,confusion_held_out.png,per_class_f1_test.png}`
* `reports/experiments/comparison.md`
* `reports/model-improvement/baseline-error-analysis.md`
