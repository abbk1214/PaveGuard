# PaveGuard CCP protocol — requirements, conflicts and success thresholds

**Status:** frozen before any model training (16 Dec 2026, before training runs)
**Course:** AI335 Complex Computing Problem (Fall 2026)
**Scope:** image-level multi-label classification of RDD2022 road damage
**Framework:** TensorFlow/Keras Sequential API

This document records the problem framing, four requirements/constraints,
explicit conflicts, candidate architectures and measurable success thresholds
**before** experiments were run. Thresholds are team-defined operational
targets informed by the verified literature; they are **not** standards
reported by those papers. Test data is only used after thresholds and
validation-tuned decision thresholds are fixed.

---

## 1. Problem

Road-maintenance teams need a low-cost first-pass screen that flags **which
kinds of road damage appear in a street-level photograph** before sending a
crew or a more expensive localisation system. The four supported RDD2022
classes are longitudinal cracks (D00), transverse cracks (D10), alligator
cracks (D20) and potholes (D40) [1]. A photograph can contain several classes
at once or none (negative image).

The compliant solution is **image-level multi-label classification**, not
bounding-box detection: it says which supported classes are present, not
where they are. Detection remains a separate extension (the Week 1 YOLOv8n /
PyTorch utilities are preserved but are not presented as TensorFlow/Keras
compliance).

### Stakeholders and consequences

| Stakeholder | Need | Consequence of failure |
|---|---|---|
| Road-maintenance planner | Cheap first-pass screening of road imagery | Missed damage (false negative) delays inspection; false alarms waste crew time |
| Field survey operator | Small, fast model usable on ordinary hardware | A large/slow model is impractical for routine screening |
| Public road users | Road defects not overlooked | Pothole/alligator cracks that go unreported can contribute to vehicle damage or hazards |
| Team / course assessor | Reproducible, honestly evaluated comparison | Unsupported claims or non-compliant framework invalidate the analysis |

---

## 2. Dataset and preprocessing (planned, verified counts from RDD2022)

* **Source:** RDD2022 Figshare release, DOI `10.6084/m9.figshare.21431547.v1`,
  licence **CC BY-SA 4.0**; described by Arya et al. [1].
* **Full released corpus:** 47,420 images across seven sub-datasets /
  six countries; the 38,385 training images have Pascal VOC XML annotations.
  Official test annotations are not public, so they are **not** used as
  supervised ground truth.
* **Targets:** 4-bit multi-label vector derived from the XML: bit is 1 iff
  at least one box of D00/D10/D20/D40 is present. Legacy labels (D44, D50,
  D43, D01, D11, Repair, Block crack, D0w0) are ignored as instructed by the
  organisers. Images with no target box are kept as all-zero negative samples.
* **Feasibility scope:** the complete 13.26 GB archive is too slow to fetch
  for this deadline. The study extracts the training portions of the
  available official country ZIPs via HTTP range requests. **Held-out country:
  Czech Republic** — the pre-registered fallback to Norway, chosen because
  the Norway archive alone is ~10.6 GB while Czech is fully obtainable and
  still has support for all four classes (verified from the 2,829 XMLs).
* **Leakage-aware split:** cluster images by perceptual hash, confirm clusters
  by 64×64 grayscale normalised cross-correlation, scrub byte-identical
  SHA-256 duplicates, balance negative-image fractions per sub-dataset, and
  hold Czech entirely out of train/val/test. No official test images are used.
* **Preprocessing:** RGB JPEG decode, resize to 128×128, float32 [0, 255];
  model-specific normalisation embedded as the first layer(s) of each
  Sequential model. Training augmentation is photometric only (brightness
  ±20/255, contrast ×[0.85, 1.15]); flips are excluded because they swap
  longitudinal and transverse crack orientation labels. Validation, test and
  held-out data are unaugmented.

---

## 3. Requirements and constraints (R1–R5)

| ID | Requirement / constraint | Measurable criterion | Evidence / basis |
|---|---|---|---|
| **R1** | **Correct multi-label identification** of supported damage classes, including multi-damage and negative images | In-country test **macro-F1 ≥ 0.65** over the four classes at validation-tuned thresholds; **no class F1 < 0.45** | Operational target; metric choice follows multi-label error analysis and the class-imbalance concerns in [1], [16], [20] |
| **R2** | **Sensitivity to damage classes** so damage is not silently missed | Per-class **recall ≥ 0.50 for every class** (validation-tuned thresholds) | Operational target; pothole / crack recall is repeatedly the weak point in RDD studies [3], [10], [16] |
| **R3** | **Generalisation to an unseen country / capture domain** | Held-out **Czech macro-F1 ≥ 0.45** and **≤ 20 percentage points below** in-country test macro-F1 | Operational target; cross-country degradation documented in [17], [20], [21], [22] |
| **R4** | **Low inference cost** for routine screening | Model size **≤ 25 MB**; **batch-1 CPU latency ≤ 150 ms/image** at 128×128; total parameters ≤ 5 M | Operational target; lightweight deployment evidence in [3], [13], [15]; also satisfies AI335L's ≤ 50 MB model requirement |
| **R5** | **Reproducibility and honest evaluation** | Same committed split for every candidate; fixed seeds; thresholds tuned on validation only then frozen; all metrics, curves, timings and failure cases saved | Course requirement; leakage-aware protocol recommended by [20] and single-run caveat raised by [17] |

---

## 4. Explicit conflicts between requirements

1. **R1/R2 accuracy vs R4 efficiency (accuracy vs model size / latency).**
   Pre-trained backbones are consistently stronger than a custom CNN trained
   from scratch on crack imagery [16], while lightweight architectures are
   deliberately designed to cut parameters and FLOPs [13], [15], [3].
   Larger/high-capacity candidates can improve accuracy but increase model
   size and inference time; the custom CNN is smallest and fastest but risks
   underfitting/overfitting. Candidate comparison must measure both sides,
   with R4 as a hard feasibility filter and R1/R2 as accuracy objectives.
2. **R1 in-country accuracy vs R3 held-out-country generalisation.**
   RDD2022 spans countries and capture platforms, and transfer tests show
   severe cross-domain degradation without adaptation [17]; domain gaps
   between public crack datasets and field UAV imagery are also measured
   [22], and geographic/acquisition domain shift is explicitly quantified in
   [21]. A model tuned to one country's road texture, lighting or camera may
   score higher in-country but lose more on Czech. Leakage-aware splits can
   also lower optimistic in-country scores [20]. The study therefore reports
   both in-country test and held-out-country results separately rather than
   averaging them away.
3. **R2 recall vs precision trade-off (secondary conflict).**
   Thresholding a sigmoid multi-label output lower raises recall but adds
   false positives, particularly for rare classes such as D40 (potholes are
   the smallest/imbalanced class in RDD2022 [1] and weak in YOLOv8n reports
   [3], [10]). Per-class decision thresholds are tuned on validation to
   balance this conflict and are frozen before test evaluation.

---

## 5. Candidate architectures (≥ 3)

All candidates use `tf.keras.Sequential` and end with a 4-unit sigmoid head
trained with binary cross-entropy.

| Candidate | Expected strengths | Expected weaknesses / risks | Research support |
|---|---|---|---|
| **Custom CNN** (4 conv blocks, GAP, dropout) | Tiny (~0.1M params), no pretrained dependency, low latency | Weakest expected accuracy; trained from scratch on limited labelled data risks overfitting | [16] reports pre-trained CNNs consistently beat the custom CNN; [20] notes leakage-aware evaluation changes rankings |
| **MobileNetV2** (ImageNet base frozen + regularised head) | Small (~2.3M params), fast, strong transfer features; good efficiency | Domain shift from ImageNet/road imagery; frozen features may miss fine crack texture | [16] (pre-trained CNN group), [13] (2.2M-param lightweight road model), MobileNetV2 paper [27] |
| **EfficientNetB0** (ImageNet base frozen + regularised head) | Strong ImageNet transfer accuracy; compound scaling | Larger/slower than MobileNetV2; higher memory; domain-shift risk | [16] (EfficientNet-B0 among >98% pre-trained models), [3], EfficientNet paper [28] |

**Selection rule (frozen):** discard candidates that violate R4 (size,
latency or parameter ceiling). Among candidates meeting R4, select the one
with the highest **held-out-country macro-F1** that also meets R1/R2; if no
candidate meets R1/R2, select the best held-out-country macro-F1 among
R4-compliant candidates and report the shortfall against every threshold
without changing thresholds. If the held-out evaluation is unavailable due to
time, selection falls back to in-country test macro-F1 subject to R4 and this
is stated explicitly.

---

## 6. Training and evaluation protocol

* **Candidates:** Custom CNN, MobileNetV2, EfficientNetB0.
* **Seeds:** primary seed `20241208`; replicate training seeds `7`, `19`,
  `41` run as compute permits. Each run uses the same committed split index.
* **Optimisation:** Adam, initial learning rate 1e-3, batch size 32, up to 20
  epochs, early stopping on validation loss (patience 5, restore best
  weights), `ReduceLROnPlateau` (factor 0.5), best-checkpoint saving,
  dropout 0.3 in the head, frozen pretrained bases.
* **Loss:** binary cross-entropy (multi-label).
* **Thresholds:** per-class grid 0.05–0.95 tuned on validation F1 and frozen;
  metrics at default 0.5 also reported for transparency.
* **Reported metrics:** per-class precision, recall, F1, AUROC (where
  defined), average precision, counts (TP/FP/FN/TN); macro-F1, micro-F1,
  exact match, Hamming loss; parameter count, model size, training time,
  batch-1 and batch-32 inference latency; training/validation curves.
* **Error analysis:** at least 5 genuine failure cases selected from test and
  held-out partitions, saved with probabilities, labels and image copies.
* **Limitations / risks (≥ 2):** (i) classification gives class presence only,
  not location/severity/cost; (ii) the downloaded subset and single held-out
  country limit geographic coverage, and Czech's large negative fraction
  makes its macro-F1 sensitive to threshold calibration; (iii) CPU training
  and limited epochs may understate what longer schedule / fine-tuning
  achieves; (iv) dataset labels are bounding-box-derived weak image labels,
  so small/occluded boxes can be missed by the label itself; (v) licence
  CC BY-SA 4.0 requires attribution/share-alike for derived data.

---

## 7. References used in this protocol

Numbered references follow the project IEEE list. Core entries:
[1] RDD2022 data article; [3] YOLOv8-PD; [10] YOLO-RD; [13] CrackLite-Net;
[15] YOLOv8n-SBP; [16] Omoniyi et al. (custom CNN vs pre-trained CNNs and
augmentation); [17] Babawarun et al. (cross-domain transfer, single-run
caveat); [20] Wang et al. (leakage-aware protocol); [21] Dwivedi et al.
(domain shift across countries); [22] Lim et al. (public crack domain gap);
[27] Sandler et al. MobileNetV2; [28] Tan & Le EfficientNet.
