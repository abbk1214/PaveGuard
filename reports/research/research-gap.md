# PaveGuard — Research Gap and Specification

**Date:** 2026-12-08 (updated 2026-12-09)
**Course:** AI335L / CS455L — Week 1
**Inputs:** `reports/research/literature-table.md` (26 verified rows),
`reports/research/dataset-assessment.md` (dataset audit), `dll pr.pdf` (course brief).

---

## 1. Is the research question defensible?

### 1.1 The question, stated precisely

> Does **targeted road-condition augmentation** improve **YOLOv8n** detection
> performance on **synthetic-corrupted images** and on a **held-out-country**
> subset of RDD2022, compared with standard training, **while preserving
> clean-image accuracy** and **computational efficiency**?

### 1.2 Verdict

**Yes — defensible, provided it is framed as a controlled empirical study with
a falsifiable, two-sided hypothesis.** The reasoning, with each claim tied to a
verified source:

| Element of the question | Is it supported by the verified literature? | Source rows |
|---|---|---|
| A **controlled A/B comparison** of one variable (augmentation) on one architecture (YOLOv8n) | **Yes.** This is the standard design used in row 6 (augmentation before/after on the same models) and row 16 (one augmentation per arm, held-out clean test set). | 6, 16 |
| **Targeted weather/corruption augmentation helps** | **Yes, with precedent.** Synthetic weather augmentation raised mAP@0.5 by **+11 % (evening) / +19 % (night)** across the tested detectors; synthetic crack data improved target-domain segmentation by **+16.55 % mFscore**. | 6, 24 |
| **Corruption robustness is a real, measured problem for detectors** | **Yes.** A named 7-corruption suite at escalating severity over 8 detectors found YOLO-family detectors most robust and Faster R-CNN extremely vulnerable; a 19-corruption aerial-image benchmark was built for the same reason. | 7, 9, 19 |
| **Cross-country generalisation is a real problem** | **Yes.** Cross-domain YOLOv8s showed "severe degradation or complete detection failure" (row 17); public-dataset evaluation "can overestimate real-world" performance (row 22); the RDD2022 challenge itself exists because the cross-country problem is unsolved (rows 1, 25, 26). | 1, 17, 22, 25, 26 |
| **Leakage-aware evaluation is necessary** | **Yes, and quantified.** Sequence-aware splitting plus dHash duplicate screening found that visual duplicates **overestimate performance by 0.4–1.0 percentage points**. | 20 |
| **Efficiency must be measured alongside accuracy** | **Yes.** Published YOLO road-damage work reports parameters/FLOPs/FPS as first-class results, and explicitly links large models to deployability problems. | 2, 3, 8, 15 |
| **That augmentation will also help on the held-out country** | **No — this must be treated as an open hypothesis, not a premise.** Federated multi-country YOLOv8 found synthetic augmentation **"yields negative gains when inter-domain feature alignment is limited"**, and row 17 shows cross-domain collapse even with in-domain strength. | 21, 17 |

### 1.3 What we explicitly do **not** claim

* **We do not claim this is the first study** to evaluate augmentation for road-damage detection. Row 19 (2026, RDD2022 + YOLOv8 + "hybrid data augmentation"), row 6 (2024, potholes + weather augmentation) and row 16 (2025, five augmentation strategies) already do pieces of it.
* **We do not claim novelty of architecture.** PaveGuard proposes **no new network**. It is a controlled empirical study of a training-data intervention on a fixed, standard, pretrained YOLOv8n.
* **We do not claim a new dataset.** RDD2022 is an existing, published dataset (row 1).
* **We do not claim that augmentation will improve cross-country generalisation.** Row 21 gives published evidence that it can do the opposite. We therefore report the held-out-country result as a **separate, two-sided hypothesis** with its own success/failure criterion, and we report a feature-alignment diagnostic that could explain the outcome.
* **We do not claim numbers before they are measured.** Every target in §4 is a hypothesis, not a prediction.

### 1.4 The gap, stated as a gap in the *literature*, not a claim of priority

> Recent work on RDD2022 has established accuracy/efficiency baselines
> (mAP@0.5 ≈ 62–66 % for YOLOv8-family detectors; 2.3 M params / 6.1 GFLOPs
> for a YOLOv8n variant), and recent work has shown that targeted weather
> augmentation helps on *adverse-condition pothole* datasets and that
> synthetic data helps *segmentation* transfer. What the verified literature
> does **not** contain is a **single controlled study** that holds the detector
> fixed at YOLOv8n, applies **road-condition augmentation as the sole
> intervention**, and evaluates the result **simultaneously** on
> (a) clean images, (b) a **fixed, severity-controlled synthetic-corruption
> benchmark**, and (c) a **held-out country**, using a **leakage-aware split**
> and reporting **accuracy and compute together**.

This gap statement is a **description of what the 26 verified rows do and do
not contain**, not a claim that no such study exists anywhere. It is stated in
a form the reviewer can falsify by reading the table.

---

## 2. Why the gap matters (interpretation)

The practical setting makes each missing piece consequential:

1. **Road inspection happens in the weather it happens.** A detector trained
   only on clear daytime imagery and evaluated only on clear daytime imagery
   says nothing about a night inspection run. Row 1's own framing — a dataset
   "for municipalities and road agencies" enabling "low-cost, automatic
   monitoring" — implies deployment conditions, not benchmark conditions.
2. **RDD2022's own value proposition is cross-country.** The dataset exists to
   expose models to six countries' capture conditions. A study that reports a
   pooled six-country number without a country breakdown, or that lets
   near-duplicate frames straddle the split, cannot tell a reader whether the
   model generalises or memorises.
3. **The efficiency constraint is real for the intended use case.** Row 2's
   authors state outright that a large YOLOv8 variant is "challenging to
   deploy on resource-constrained, high real-time demand mobile endpoint
   devices". A robustness intervention that quietly doubles the model is not
   a usable answer.
4. **Negative results are informative.** Row 21 shows augmentation helping for
   class imbalance and hurting for feature misalignment. A study that measures
   both axes, with a diagnostic for the mechanism, produces a reusable
   decision rule ("augment for exposure variation; do not expect augmentation
   alone to bridge a geographic domain gap").

---

## 3. Proposed design

### 3.1 Arms

| Arm | Definition | What changes vs. the other arm |
| --- | --- | --- |
| **A — Standard** | Pretrained `yolov8n.pt`, Ultralytics default augmentation, leakage-aware RDD2022 split. | — |
| **B — Augmented** | Identical pretrained `yolov8n.pt`, identical split, identical schedule/seed. **Only** the targeted road-condition pipeline is added. | One training-time image pipeline |

**Controls built into the design.**
* Geometric augmentation, image size, epochs, optimiser, batch size, seed and
  split manifest are **identical** across arms.
* The corruption benchmark is generated **once** with fixed seeds and applied to
  the **test** images only, so both arms are scored on byte-identical corrupted
  inputs.
* The held-out country is removed from training **entirely** in both arms.
* A **clean-image control** is scored separately and never pooled into the
  corrupted average.

### 3.2 Evaluation matrix

| | Clean test | Corrupted test (5 families × 3 severities) | Held-out country (clean) | Held-out country (corrupted) |
|---|:---:|:---:|:---:|:---:|
| Arm A (standard) | ✓ | ✓ | ✓ | ✓ |
| Arm B (augmented) | ✓ | ✓ | ✓ | ✓ |

### 3.3 Metrics

**Detection:** mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class AP for
D00 / D10 / D20 / D40, and country-wise breakdowns.
**Robustness:** per-corruption-family and per-severity mAP@0.5; a
**clean-vs-corrupted stability** statistic in the spirit of row 18
(performance *fluctuation* across conditions, not just the degraded absolute
value); relative degradation `ΔmAP = mAP_corrupted − mAP_clean` per family.
**Generalisation:** mAP@0.5 on the held-out country, reported as an absolute
value and as a relative drop versus the in-domain test set.
**Efficiency:** parameter count, model file size on disk, GFLOPs, and
**inference latency** (mean and p95, warm-up excluded, fixed batch size,
CPU and GPU recorded separately).
**Statistical reporting:** ≥ 3 seeds per arm; mean ± standard deviation, and
bootstrap 95 % confidence intervals over scene clusters for the headline
comparison (the multi-seed requirement is imposed by row 17's own stated
limitation).

### 3.4 Leakage control

1. **Scene-clustered split.** RDD2022 publishes no sequence identifiers, and
   the audit showed that adjacent filenames are **not** adjacent video frames
   (max consecutive-ID NCC 0.603), so the split unit is a **reconstructed
   scene cluster** — perceptual-hash clusters confirmed on the actual pixels
   by normalised cross-correlation — rather than the image or the filename.
   Splitting at the cluster level prevents repeated views of one road surface
   from straddling train and test.
   *Honest limitation:* the perceptual-hash radius (8 of 256 bits) is a
   **pre-registered hyper-parameter, not a calibrated value** — no ground
   truth for "same scene" is published with the dataset, so it cannot be
   calibrated. The Week 1 NCC analysis (27.9 % of Czech and 17.8 % of India
   pairs in a 24-ID window exceed NCC 0.75) is the only empirical anchor
   available. The confirmation stage is implemented and unit-tested, but has
   **not** yet been run over the full 38,385-image corpus; that run is a
   Week 2 task.
2. **Duplicate screening.** Perceptual-hash duplicate screening plus SHA-256
   exact-duplicate scrubbing of the training set, following row 20's
   protocol, with the reported **0.4–1.0 pp** leakage effect treated as the
   expected size of the bias being removed.
3. **Country hold-out.** One country is excluded from training in both arms
   and used only as the cross-country test set.
4. **Manifest committed.** The exact train/val/test file lists and the seed
   are written to a JSON manifest by `scripts/build_split_manifest.py` and
   **will be committed in Week 2**, so every reported number can be traced
   to a partition.

---

## 4. Exactly three measurable objectives

> These are **hypotheses with pre-specified success criteria**. They are not
> predictions, and they are not guaranteed results. Each is written so that it
> can be **failed**.

### Objective 1 — Establish a reproducible, leakage-aware YOLOv8n baseline on RDD2022

Train pretrained **YOLOv8n** (Arm A) on the leakage-aware RDD2022 split and
**record and publish** mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class
AP for D00/D10/D20/D40, **country-wise results**, and the efficiency metrics
(parameter count, file size, GFLOPs, mean and p95 inference latency) — for
**at least 3 random seeds**, reporting mean ± standard deviation.

* **Success criterion:** a complete, reproducible baseline record exists:
  every metric above is present for ≥ 3 seeds, and the split manifest is
  written and committed (Week 2) so a second run reproduces the same
  partition.
* **Failure criterion:** the baseline cannot be produced, or the protocol
  cannot be made reproducible — in which case the study reports that instead
  of reporting a comparison.
* **Expected context (from the literature, not a prediction of our result):**
  published YOLOv8-family RDD2022 mAP@0.5 values are 62.5 %, 63.2 % and
  65.7 % (rows 2, 12, 5). **Our baseline is expected to be in that region but
  is not assumed to be**, because our split is scene-clustered and may differ
  from the published 7:3 image-level split.

### Objective 2 — Test whether targeted road-condition augmentation improves corrupted-image detection without harming clean-image detection

Train the **same** pretrained YOLOv8n with the targeted road-condition
augmentation pipeline (Arm B), on the **same** split, with the **same**
schedule and seeds, changing **only** the augmentation.

* **Target (hypothesis):** mean mAP@0.5 on the corrupted test sets improves by
  **at least +3 percentage points** over Arm A, **while** clean-test mAP@0.5
  stays **within 2 percentage points** of Arm A.
* **Success criterion:** the +3 pp corrupted-image gain is met **and** the
  clean-image regression is ≤ 2 pp, on the mean over ≥ 3 seeds, with the
  per-corruption-family breakdown reported.
* **Failure criterion:** the corrupted gain is < +3 pp, **or** the clean-image
  regression exceeds 2 pp, **or** the gain does not hold across seeds. Any of
  these is a valid, publishable negative result — the value of the study is
  the controlled measurement, not the direction of the outcome.
* **Explicitly sub-hypothesis (falsifiable, and reported separately):**
  augmentation will improve **corrupted-image** accuracy more than it improves
  **held-out-country** accuracy. Row 21 gives published reason to expect this.
  * **Sub-hypothesis success criterion:** the mean corrupted-test mAP@0.5 gain
    (Arm B − Arm A) exceeds the mean held-out-country mAP@0.5 gain by at
    least **1 percentage point**, on the mean over ≥ 3 seeds.
  * **Sub-hypothesis failure criterion:** the held-out-country gain is absent
    or negative, or the two gains are indistinguishable. Either way it is
    reported as a finding consistent with row 21, not as a project failure.

### Objective 3 — Evaluate clean, corrupted and held-out-country performance, measure efficiency, and deploy the selected model through Gradio

Evaluate the selected model (Arm B, or Arm A if Arm B fails the Objective 2
criterion — **selection is by the pre-registered rule, not by preference**)
across the full evaluation matrix in §3.2, report mAP/precision/recall/F1 per
condition and per country, report **model size and inference latency**,
and deploy the selected checkpoint through a **Gradio** web application that
returns the detected damage class, bounding box and confidence for an uploaded
road image.

* **Success criterion:** the Gradio app runs from a clean checkout with the
  documented commands, detects the four RDD2022 classes on uploaded images,
  displays the result and per-class confidence, and reports the measured
  latency of the deployed model.
* **Efficiency reporting requirement (latency).** Mean and p95 inference
  latency are measured at the documented input size (640 px), with warm-up
  excluded and a fixed batch size of 1, on **both** CPU and GPU, and both are
  reported. **No latency target is claimed in advance**: none of the verified
  papers reports a directly comparable end-to-end latency measurement for an
  identical deployment configuration, so any pre-declared number would be
  invented rather than pre-registered. The published YOLOv8-PD figure
  (row 3: 111.9 FPS) is reported as literature context only, and is not
  treated as a threshold this study must meet.
* **Failure criterion:** the app does not run or does not produce correct class
  labels on the sample images — in which case the failure is documented.
* **Timing note:** the Gradio app is a **Week 4** deliverable per the course
  brief. It is *specified* here because it is an objective of the project, but
  it is **not built during Week 1**. Week 1 stops at the specification and
  repository scaffold.

---

## 5. Feasibility review

| Aspect | Assessment | Evidence / mitigation |
| --- | --- | --- |
| **Dataset availability** | **Feasible.** RDD2022 is **free and ungated** via Figshare (CC BY-SA 4.0) — verified, no registration or payment required. The 38,385 released **train** annotations are usable; the 9,035 official **test** annotations were never released. | The study is defined on a **leakage-aware re-split of the released train data**, so it does not depend on hidden test labels. See `dataset-assessment.md` §1 for the exact access status observed. |
| **Compute** | **Feasible.** YOLOv8n at 640 px is a small model; published RDD2022 YOLO-family work trains on a single consumer GPU within a typical semester-project budget (rows 2, 5 and 12 report RDD2022 training results but do not all state an epoch budget, so no specific epoch count is claimed here). | CPU wheels are installed and verified locally; training is planned on Colab or a GPU host. Latency is measured on both CPU and GPU and both are reported. |
| **Augmentation implementation** | **Feasible and already implemented.** Albumentations 2.0.8 provides fog, rain, motion blur and brightness/contrast with bounded severity parameters. | `src/paveguard/augmentation.py` builds and runs the pipeline; the family weights, the one-corruption-per-image rule and the clean-image retention rule are implemented and unit-tested. |
| **Split implementation** | **Feasible and already implemented.** Two-stage scene grouping (vectorised perceptual-hash single-linkage, then pixel-level NCC confirmation), deterministic hash-based assignment, per-sub-dataset negative-fraction balancing, duplicate scrubbing and manifest writing are in `src/paveguard/splits.py`, `src/paveguard/dataset_audit.py` and `scripts/build_split_manifest.py`. | Deterministic under a fixed seed (unit-tested); the manifest will be committed in Week 2. The full 38,385-image clustering + confirmation run is a Week 2 task. |
| **Statistical power** | **Feasible.** ≥ 3 seeds plus bootstrap CIs is affordable for a nano model. | Mandated by row 17's stated limitation on single-run estimates. |
| **Scope risk** | **Contained.** PaveGuard proposes no architecture change, so there is no risk of an unfinished custom network. | The comparison is a data intervention, which is fully specified by Week 3. |
| **Deployment risk** | **Deferred to Week 4** as the brief requires. | Gradio version pinned in `requirements.txt`; app directory scaffolded. |

### 5.1 Revisions made to the originally proposed objectives

| Original | Revision | Reason |
| --- | --- | --- |
| "+3 pp mean mAP@0.5 on corrupted test images" | **Kept**, but with the comparison defined as "mean over the corruption benchmark" and with per-family and per-severity breakdowns mandated. | A single pooled number hides which corruption family is helped. Row 18 and row 7 both argue for severity-resolved reporting. |
| "clean-set mAP@0.5 within 2 pp of baseline" | **Kept**, and clean accuracy is now an **explicit control arm** scored on the identical clean test set, reported separately. | Row 22 shows clean public-dataset numbers can be optimistic proxies; a clean control is required to detect silent degradation. |
| "Record mAP, precision, recall and country-wise results" | **Expanded** to add F1, per-class AP for all four classes, GFLOPs, parameter count, model size, mean/p95 latency, and ≥ 3 seeds with bootstrap CIs. | Rows 3, 8, 15 and 17 show these are the standard, and row 17 shows single-run numbers are considered weak. |
| "Deploy selected model through Gradio" | **Kept as an objective**, with an explicit statement that it is a Week 4 activity and is specified, not built, in Week 1. | The course brief assigns deployment to Week 4; the stop condition forbids building it now. |
| "held-out country" | **Changed from a fixed choice to a decision rule**: the country is selected **after** the dataset audit reports per-country counts, using the criteria in `dataset-assessment.md`. | The brief explicitly says not to finalise the held-out country before inspecting actual counts. |

---

## 6. Threats to validity and how they are handled

| Threat | Handling |
| --- | --- |
| **Near-duplicate leakage inflates scores** | Scene-clustered split + perceptual-hash duplicate screening and SHA-256 scrubbing (row 20 protocol, adapted to the fact that filenames are not frame indices); the 0.4–1.0 pp effect is quoted as the size of the bias being removed. |
| **Single-run results overstate reliability** | ≥ 3 seeds, mean ± std, bootstrap CIs (row 17). |
| **Corruption benchmark is too easy or too hard** | Three severity levels per family, reported individually (row 18's stability statistic). |
| **Augmentation simply acts as extra generic regularisation** | Only photometric/weather transforms are used; geometric augmentation is identical across arms; the per-family ablation (row 16 design) isolates which family does the work. |
| **Arm B loses clean-image coverage** | The road-condition stage corrupts only half of the training images (pre-registered `apply_probability = 0.5`), so Arm B is "Arm A plus a corruption mixture" rather than "Arm A replaced by corrupted data"; the clean-image control detects any residual harm. |
| **Held-out country differs in class mix, so the comparison is confounded** | Country-wise and per-class results are reported alongside the pooled number; the held-out country's class distribution is documented from the audit. |
| **Augmentation helps class imbalance rather than corruption** | Class distribution is reported; row 21's mechanism (feature alignment) is recorded as an interpretation to check, and the class balance of the augmented arm is inspected. |
| **Results depend on the split** | The split manifest and seed will be committed in Week 2; split-assignment replicate seeds are pre-specified in `SplitPolicy.replicate_seeds` and applied by `build_replicate_manifests`, and the separate **training** seeds by `ExperimentConfig.all_training_seeds()` (`seed` + `replicate_training_seeds`) — both axes are required for the ≥ 3-seed rule. |
| **Negative result gets buried** | Objective 2's failure criterion is written explicitly; the selection rule in Objective 3 can select Arm A. |

---

## 7. Week 1 stopping point

Per the course brief and the project stop conditions, this session produced:
the verified literature table, this gap and specification document, the dataset
assessment, the repository scaffold, and the ≤ 2-page proposal. **No model was
trained, no Gradio app was built, and nothing was deployed.** The next
activity is Week 2: prepare the data (download, audit, split) and build the
Arm A baseline notebook with results.
