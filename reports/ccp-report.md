# PaveGuard: A Requirements-Driven Comparison of TensorFlow/Keras Sequential Classifiers for Multi-Label Road-Damage Classification on RDD2022

**Course:** AI335 Complex Computing Problem (CCP) | **Group (4 members):** Abbas (F2024AI046, Group Leader); Abdul Rafey (F2024AI047); Hamza Rehan (F2024AI019); Muhammad Ahmad (F2024AI009) | **LeaderRegID:** F2024AI046

> **DRAFT — student review and rewrite required before submission.** This document was assembled from committed experiment artefacts; all numbers must be checked against `reports/experiments/` and the prose rewritten in the team's own words. Team member names and registration IDs are confirmed; the contribution rows below reflect only verified repository evidence (Abbas is the sole developer and committer) and must be reviewed and confirmed by the team.

## Abstract

Road-maintenance teams need a low-cost first pass over street imagery that flags which kinds of road damage appear in a photograph. This study addresses that problem as **image-level multi-label classification** of RDD2022 road images into four damage classes (D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole) using the **TensorFlow/Keras Sequential API**, because the course mandates that framework and an existing YOLOv8n/PyTorch detector is not compliant. Four measurable requirements (R1 in-country macro-F1 and minimum class F1, R2 recall, R3 held-out-country generalisation, R4 model size/latency/parameters) with three explicit conflicts were frozen before training. Five official RDD2022 subsets (19,717 images) were assembled into a leakage-aware split with the Czech Republic held out entirely. Three Sequential candidates were trained on the same split with fixed seeds: a Custom CNN (0.11 M parameters), MobileNetV2 (2.26 M) and EfficientNetB0 (4.05 M). All candidates satisfied R4 (size <= 25 MB, batch-1 CPU latency <= 150 ms), but none met R1's 0.65 macro-F1 target (best 0.624) and none met R3 on held-out Czech data (best 0.185 macro-F1; a 43.9 percentage-point drop). Applying the pre-registered fallback rule selected EfficientNetB0 on its R4 compliance and highest held-out macro-F1, with every shortfall reported. The study demonstrates that transfer-learned Sequential classifiers can screen in-country imagery reasonably, but cross-country deployment is not supported without adaptation; it also illustrates that a rigorous negative result is preferable to threshold tuning after seeing test data.

## 1. Introduction

Road surface deterioration such as cracks and potholes raises vehicle wear, repair cost and safety risk, and maintenance agencies must inspect far more road images than field crews can review manually [1], [25]. A cheap automated first pass that indicates which damage types are present in an image can help prioritise where human inspection and measurement are spent. PaveGuard asks whether small, reproducible TensorFlow/Keras classifiers can perform this screening reliably in-country and across an unseen country, under explicit cost constraints.

The course requires a real-world problem, a public dataset, at least four requirements or constraints with at least two conflicts, at least three candidate deep-learning architectures grounded in research, and a working implementation in TensorFlow/Keras Sequential. The existing repository also contains earlier YOLOv8n/PyTorch utilities; those are preserved but are **not** presented as compliant with the framework requirement. The compliant route taken here is therefore image-level multi-label classification with `tf.keras.Sequential`. This changes the output scope: the model reports **which supported classes occur in a photo**, not where boxes are, and it does not estimate severity, repair cost or road safety.

The main contributions of the work are: (i) a leakage-aware, held-out-country split built from five official RDD2022 subsets with documented label derivation and class balance; (ii) a protocol of measurable requirements, conflicts and a selection rule frozen before any training; (iii) an identical-split comparison of three Sequential architectures with parameter counts, training and inference timings, curves, per-class metrics and threshold calibration; (iv) an honest negative domain-shift result with failure-case analysis; and (v) a reproducible artefact set (notebook, application and draft report) that the team can verify and extend.

## 2. Related Work

The evidence base for this study is **26 scholarly literature entries, including at least 21 conservative qualifying research papers** from the 2024-2026 window, plus three foundational or companion references (MobileNetV2 [27], EfficientNet [28], CRDDC'2022 [29]) kept outside that window and not counted toward the minimum; the full annotated catalogue is in `reports/research/verified-references.md`, and no paper PDFs are bundled — DOI or stable publisher links only.

**Benchmark and crowdsourced inspection.** Arya et al. [1] document RDD2022, a six-country, seven-sub-dataset collection of 47,420 road images with more than 55,000 annotated damage instances, released under CC BY-SA 4.0. Its companion challenge paper [29] and review/perspective articles [25], [26] describe how the crowdsensing-based Road Damage Detection Challenge series standardised multi-country training and hidden-test evaluation. These sources establish the problem, label taxonomy and cross-country setting used here.

**Detection models and efficiency evidence.** Most recent RDD2022 research improves bounding-box detectors, typically YOLO variants with attention, re-parameterisation or lightweight necks and heads [2]-[4], [8], [10]-[15], [18], [19]. Reported gains are in mAP@0.5, mAP@0.5:0.95, parameters or throughput. For example, [3] reports a lightweight YOLOv8n-based road-damage detector with about 2.3 M parameters, [13] targets real-time crack detection on UAV imagery at about 2.2 M parameters, and [15] reports parameter/FLOP reductions with minimal mAP change. These papers motivate efficiency constraint R4 and the search for small models, but they evaluate localisation metrics from different detector families and therefore **cannot validate our classification results**. They are used only as architectural and problem context.

**Transfer learning versus custom CNNs.** Omoniyi et al. [16] compare custom and pre-trained CNN models for crack detection under several augmentation strategies and report that pre-trained networks outperform the custom model; pre-trained EfficientNet-B0 is among their evaluated architectures. That study is binary concrete-crack classification, not four-class multi-label RDD2022 classification, but it directly supports the expectation that frozen ImageNet backbones should beat a small scratch CNN under limited labels. The original MobileNetV2 [27] and EfficientNet [28] papers provide architectural justification for the two transfer candidates; they are 2018-2019 foundational references outside the strict 2024-2026 research window and are not counted toward that minimum.

**Domain shift, robustness and leakage.** Babawarun et al. [17] measure transfer of a YOLOv8s road-defect model between South Africa and RDD2022-India and report severe cross-domain degradation with wide variation across test scenarios. Dwivedi et al. [21] quantify multi-country domain shift in federated road-damage detection, and Lim et al. [22] assess the gap between public crack datasets and UAV field imagery. Weather and illumination robustness are studied in [6]-[9], [18] and [23]; synthetic-data or unsupervised adaptation is explored in [24]. Wang et al. [20] show that leakage can inflate RDD2022-China results and recommend duplicate screening and leakage-aware splitting. Together these papers predict exactly the main risk tested here (held-out-country drop) and justify the split and evaluation design.

**Research gap.** The verified papers largely evaluate detectors with mAP, often on single-country or non-leakage-aware splits, and none evaluated in this study's verified set compares TensorFlow/Keras Sequential image-level classifiers under a pre-registered, leakage-aware, held-out-country protocol with joint accuracy and efficiency thresholds. PaveGuard addresses that evaluation and reproducibility gap rather than claiming a new architecture.

## 3. Problem Statement, Requirements and Dataset

### 3.1 Problem and scope

Given a road image, predict a four-element binary vector indicating the presence of D00 longitudinal crack, D10 transverse crack, D20 alligator crack and D40 pothole. Images can contain several classes or none; images with no target-class bounding box in the official annotation are kept as all-zero negatives. The outputs are four independent sigmoid probabilities. Stakeholders include maintenance planners who need a cheap first-pass screen, survey operators who need fast inference on ordinary hardware, and road users who bear the consequence of missed damage. False negatives defer inspection; false positives waste crew time.

### 3.2 Dataset, labels and provenance

RDD2022 was downloaded from the official Figshare release (DOI 10.6084/m9.figshare.21431547.v1, licence CC BY-SA 4.0) [1]. Because the full 13.26 GB archive was impractical to fetch, five official country/device archives were extracted: China_MotorBike, China_Drone, United_States, India and Czech Republic. Japan and Norway were not downloaded. China_MotorBike accounts for 10% of the downloaded corpus, and no motorcycle-specific evaluation was run — the model is not proven motorcycle-specific; subset results are reported only where the split statistics allow it. Table 1 summarises the resulting corpus; the full released corpus has 47,420 images and 38,385 annotated training images [1].

**Table 1.** Official RDD2022 subsets extracted for this study, their split roles and image counts after SHA-256 deduplication.

| Subset | Role | Images after dedup |
| --- | --- | ---: |
| China_MotorBike | train / val / test | 1,977 |
| China_Drone | train / val / test | 2,401 |
| United_States | train / val / test | 4,804 |
| India | train / val / test | 7,706 |
| Czech Republic | held-out country only | 2,829 |
| **Total** | | **19,717** |

Labels are derived from the official Pascal VOC XML: a class bit is 1 if at least one bounding box of that class appears in the image. Non-target legacy labels (e.g., D44, Repair, D50, D43, D11, D01, Block crack, D0w0) are ignored as instructed by the organisers; their occurrences in the selected partitions are recorded in the index audit. One byte-identical duplicate was removed by SHA-256; perceptual-hash clustering with normalised cross-correlation confirmation grouped near-duplicates so that they stay within one partition. Negative-image fractions were matched across partitions within each subset. The Czech subset is held out entirely and was never used for training, threshold tuning or model selection. Table 2 reports class balance.

**Table 2.** Class balance per partition: image counts, negative fractions and per-class positive counts.

| Partition | Images | Negatives (%) | D00 pos. | D10 pos. | D20 pos. | D40 pos. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train (in-country) | 11,820 | 3,568 (30.2%) | 5167 | 2908 | 2213 | 1302 |
| Validation (in-country) | 2,534 | 721 (28.4%) | 1181 | 606 | 504 | 285 |
| Test (in-country) | 2,534 | 719 (28.4%) | 1120 | 648 | 530 | 287 |
| Held-out Czech | 2,829 | 1,757 (62.1%) | 764 | 300 | 129 | 154 |

### 3.3 Requirements and constraints (frozen before training)

The following targets were registered in `reports/research/ccp-protocol.md` on 16 December 2026 before any model was trained. They are team-defined operational targets informed by the literature, not thresholds reported by those papers.

**Table 3.** Requirements and measurable criteria, frozen before training.

| ID | Requirement | Measurable criterion |
| --- | --- | --- |
| R1 | Correct multi-label identification in-country | Test macro-F1 >= 0.65 and no class F1 < 0.45 at validation-tuned thresholds |
| R2 | Sensitivity so damage is not silently missed | Per-class recall >= 0.50 for every class |
| R3 | Generalisation to an unseen country | Held-out Czech macro-F1 >= 0.45 and <= 20 percentage points drop vs test |
| R4 | Low inference cost | Size <= 25 MB, total params <= 5 M, batch-1 CPU latency <= 150 ms at 128x128 |
| R5 | Reproducibility and honest evaluation | Identical committed split, fixed seeds, validation-only threshold tuning, saved artefacts |

### 3.4 Conflicts between requirements

Three conflicts are explicit. **(1) Accuracy versus efficiency (R1/R2 vs R4):** larger pre-trained backbones can represent crack texture better [16], but add parameters, size and latency; the custom CNN is smallest and fastest but has the least capacity. **(2) In-country accuracy versus held-out-country generalisation (R1 vs R3):** RDD2022 mixes countries, cameras and lighting [1], and transfer studies measure large domain gaps [17], [21], [22]. A model tuned to the in-country distribution may perform well on the random in-country test split yet degrade sharply on Czech imagery; reporting an average would hide this. **(3) Recall versus precision (R2 vs R1):** lowering a class threshold raises recall but adds false positives, especially for the smallest class D40; per-class thresholds are therefore tuned on validation F1 to balance the trade-off and then frozen.

## 4. Methodology

### 4.1 Preprocessing and augmentation

Images are decoded as RGB and resized to 128x128 pixels, then passed as float32 values in [0, 255]. Each model embeds its own normalisation layers (rescaling for the custom CNN; architecture-specific normalisation for the pre-trained bases) as the first layers of the Sequential model, so the saved model accepts raw pixel input. Training uses photometric augmentation only (brightness +/- 20/255 and contrast scaled by a random factor in [0.85, 1.15]); horizontal/vertical flips are excluded because they swap longitudinal and transverse crack orientation labels. Validation, test and held-out data are unaugmented.

### 4.2 Candidate architectures

All three candidates are built with `tf.keras.Sequential`, end in a four-unit sigmoid dense layer and are trained with binary cross-entropy so that multiple labels can co-occur.

**Table 4.** The three candidate architectures, their parameter counts and the research basis for including them.

| Candidate | Construction | Params | Expected behaviour and research support |
| --- | --- | ---: | --- |
| Custom CNN | Four conv-maxpool blocks (32/64/128/128 filters), global average pooling, dropout 0.3, 4-unit sigmoid | 106,916 | Smallest and fastest; likely underfits/overfits limited data. Omoniyi et al. [16] found custom CNNs behind pre-trained CNNs |
| MobileNetV2 | Frozen ImageNet MobileNetV2 base, global average pooling, dropout 0.3, 4-unit sigmoid head | 2,263,108 | Efficient inverted-residual features [27]; expected strong accuracy per parameter, risk from frozen generic features |
| EfficientNetB0 | Frozen ImageNet EfficientNetB0 base, global average pooling, dropout 0.3, 4-unit sigmoid head | 4,054,695 | Compound-scaled feature extractor [28]; expected highest capacity/accuracy, larger and slower than MobileNetV2 |

### 4.3 Training, evaluation and selection protocol

The same committed index, optimiser and schedule are used for every candidate and seed: Adam with initial learning rate 1e-3, batch size 32, maximum 20 epochs, early stopping on validation loss (patience 5, restore best weights), `ReduceLROnPlateau` (factor 0.5), dropout 0.3 and frozen pre-trained bases. The primary seed is 20241208; seeds 7 and 19 (with 41 optional) are trained later as stability replicates and are not used to choose the architecture. Per-class thresholds are chosen on the validation split by maximising that class's F1 over a grid from 0.05 to 0.95 and then frozen before any test or held-out evaluation. Reported metrics are per-class precision, recall, F1, support and TP/FP/FN counts; macro-F1, micro-F1, exact-match and Hamming loss; AUROC and average precision where defined; parameter count, model size, training time and batch-1/batch-32 CPU latency. Failure cases are selected after evaluation from the test and held-out partitions, covering false positives on negatives, missed labels and wrong-class errors.

**Selection rule (frozen).** Discard candidates that fail R4. Among R4-compliant candidates meeting R1 and R2, choose the highest held-out-country macro-F1. If none meets R1/R2, choose the R4-compliant candidate with the highest held-out macro-F1 and report every shortfall without changing thresholds.

## 5. Experimental Setup

Experiments ran on an 8-core Intel i5-10300H Linux host with 7.8 GiB RAM and no TensorFlow-visible GPU; TensorFlow 2.22.0 (CPU wheel) and Keras 3.16.0 were used with Python 3.12. The classification index contains 19,717 images: 11,820 train, 2,534 validation, 2,534 in-country test and 2,829 held-out Czech. The selected run used validation-tuned thresholds D00=0.50, D10=0.30, D20=0.20, D40=0.25. Every run is reproducible from `src/paveguard/classification/` via `scripts/train_classifier.py`, `scripts/evaluate_classifier.py` and `scripts/compare_classifiers.py`; the notebook executes the saved-artefact analysis without retraining.

## 6. Results and Analysis

### 6.1 Candidate comparison and requirement outcomes

Table 5 reports the three primary-seed runs. All three satisfy R4 comfortably: the Custom CNN is 1.30 MB and 4.0 ms per image, MobileNetV2 is 9.24 MB and 15.0 ms, and EfficientNetB0 is 16.32 MB and 21.6 ms, all far below the 25 MB and 150 ms limits. On the in-country test split, the two pre-trained models clearly outperform the Custom CNN (macro-F1 0.624 and 0.622 versus 0.559), consistent with [16]; MobileNetV2 and EfficientNetB0 pass R2 on recall (minimum recall 0.610 and 0.540), while the Custom CNN fails R2 (0.453). However, no candidate reaches R1's 0.65 macro-F1 (EfficientNetB0 is 0.026 short), and no class F1 falls below 0.45 for the two pre-trained models (minimum 0.521 for EfficientNetB0 D20; 0.531 for MobileNetV2 D20). The more serious failure is R3: held-out Czech macro-F1 collapses to 0.058 (Custom CNN), 0.140 (MobileNetV2) and 0.185 (EfficientNetB0), drops of 50.1-43.9 percentage points.

**Table 5.** Primary-seed (20241208) comparison of the three candidates with their frozen requirement outcomes.

| Candidate | Epochs | Train min | Params | Size MB | CPU ms | Test macro-F1 | Min class F1 | Min recall | Held-out macro-F1 | Drop pp | R1/R2/R3/R4 pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Custom CNN | 16 | 42.0 | 106,916 | 1.30 | 4.0 | 0.559 | 0.402 | 0.453 | 0.058 | 50.1 | R4 yes; R1 no; R2 no; R3 no |
| MobileNetV2 | 17 | 21.4 | 2,263,108 | 9.24 | 15.0 | 0.622 | 0.531 | 0.610 | 0.140 | 48.2 | R4 yes; R1 no; R2 yes; R3 no |
| EfficientNetB0 | 20 | 44.0 | 4,054,695 | 16.32 | 21.6 | 0.624 | 0.521 | 0.540 | 0.185 | 43.9 | R4 yes; R1 no; R2 yes; R3 no |

Because no candidate meets R1/R2 jointly and none meets R3, the fallback rule selects **EfficientNetB0 (frozen ImageNet base)** (`efficientnet_b0_seed20241208`, seed 20241208) as the best R4-compliant candidate by held-out macro-F1, with the shortfalls recorded explicitly. The selection is therefore a procedural best-of-an-inadequate-set outcome, not evidence that the model is deployable.

### 6.2 Per-class results and learning curves

**Table 6.** Per-class results of the selected EfficientNetB0 run on the in-country test split.

| test | Class | Precision | Recall | F1 | Support | TP/FP/FN |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| test | D00 | 0.777 | 0.798 | 0.788 | 1120 | 894/256/226 |
| test | D10 | 0.541 | 0.856 | 0.663 | 648 | 555/470/93 |
| test | D20 | 0.439 | 0.642 | 0.521 | 530 | 340/434/190 |
| test | D40 | 0.507 | 0.540 | 0.523 | 287 | 155/151/132 |
| test | **Macro** | **0.566** | **0.709** | **0.624** | 2534 | micro-F1 0.666; exact 0.421; Hamming 0.193 |

**Table 7.** Per-class results of the same run on the held-out Czech split.

| held-out | Class | Precision | Recall | F1 | Support | TP/FP/FN |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| held-out | D00 | 0.268 | 0.632 | 0.377 | 764 | 483/1318/281 |
| held-out | D10 | 0.109 | 0.147 | 0.125 | 300 | 44/361/256 |
| held-out | D20 | 0.059 | 0.713 | 0.109 | 129 | 92/1473/37 |
| held-out | D40 | 0.072 | 0.604 | 0.129 | 154 | 93/1194/61 |
| held-out | **Macro** | **0.127** | **0.524** | **0.185** | 2829 | micro-F1 0.222; exact 0.122; Hamming 0.440 |

![Figure 1. In-country vs held-out-country macro-F1 and CPU inference latency for the three primary-seed candidates (dashed lines: R1, R3 and R4 thresholds).](reports/experiments/comparison.png)

![Figure 2. Learning curves (loss, accuracy and AUC) of the selected EfficientNetB0 run (seed 20241208); training ran 20 epochs in 44.0 minutes on CPU.](reports/experiments/runs/efficientnet_b0_seed20241208/curves.png)

On the in-country test set, EfficientNetB0's strongest class is D00 (F1 0.788, recall 0.798) and its weakest is D20 (F1 0.521, precision 0.439); D10 has high recall (0.856) but modest precision (0.541), and D40 achieves F1 0.523. On held-out Czech data recall remains high for some classes (D00 0.632, D20 0.713, D40 0.604) but precision collapses (0.268, 0.059 and 0.072 respectively), indicating that the validation-tuned thresholds over-predict damage on Czech imagery where 62.1% of images are negatives. The learning curves show validation loss flattening after roughly 10 epochs while training loss keeps falling slowly; dropout, augmentation and early stopping limit but do not eliminate the in-country gap (test macro-F1 0.624 vs validation 0.616, exact-match 0.422 vs 0.427), while the held-out collapse is a domain-shift effect rather than ordinary overfitting.

The primary architecture was additionally trained with seeds 7, 19 (n=3 seeds in total, identical split and protocol). In-country test macro-F1 was 0.625 +/- 0.004 (range 0.621-0.629) and held-out Czech macro-F1 was 0.180 +/- 0.006 (range 0.173-0.185). Seed variation does not change the conclusion: the held-out-country deficit is systematic, not a single-seed accident.

**Table 8.** Seed-stability results for the selected EfficientNetB0 configuration (replicate seeds alongside the primary seed).

| Seed | Epochs | Train min | Test macro-F1 | Held-out macro-F1 | Drop pp | Latency ms | Model MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20241208 | 20 | 44.0 | 0.624 | 0.185 | 43.9 | 21.6 | 16.32 |
| 7 | 20 | 40.1 | 0.621 | 0.183 | 43.9 | 19.2 | 16.32 |
| 19 | 20 | 41.5 | 0.629 | 0.173 | 45.6 | 20.4 | 16.32 |

### 6.3 Error analysis: six genuine failure cases

Six cases below were inspected from the saved failure-case set (three in-country test, three held-out Czech); Figure 3 shows them.

**Table 9.** The six inspected failure cases with true labels from the official XML and predictions at validation-tuned thresholds.

| Case (saved image) | Partition | True labels | Predicted | Key probabilities | Explanation |
| --- | --- | --- | --- | --- | --- |
| 00_India_009471.jpg | test | none | D20, D40 | D00 0.30, D10 0.02, D20 0.21, D40 0.95 | Dry unpaved shoulder and dirt track dominate the frame; no target damage is annotated, yet D40 fires at 0.946. Rough soil/rut texture is misread as a pothole, a likely consequence of training mostly on paved asphalt. |
| 01_India_001098.jpg | test | D20 | none | D00 0.49, D10 0.02, D20 0.18, D40 0.08 | Worn, dusty urban carriageway with patching; true D20 is visible but its probability (0.181) sits just below the validation-tuned 0.20 threshold. Subtle mid-distance alligator cracking is under-confident. |
| 03_United_States_002542.jpg | test | D10, D20 | D00, D10 | D00 0.97, D10 0.77, D20 0.19, D40 0.01 | Wide residential street with strong sun and shadow; true D10 and D20 are present, but D20 scores 0.188 (missed) while D00 and D10 fire. Low-contrast crack networks at street scale are confused with longitudinal cracks. |
| 06_Czech_003330.jpg | held-out | none | D00, D10, D20 | D00 0.96, D10 0.64, D20 0.28, D40 0.14 | Held-out Czech street with a dashboard/hood overlay in the frame; no target box exists in the XML, yet D00, D10 and D20 all fire. The dark car interior band and road-edge texture plus an unseen camera domain trigger false alarms. |
| 08_Czech_001315.jpg | held-out | D00 | D00, D10 | D00 0.93, D10 0.38, D20 0.19, D40 0.06 | Held-out Czech urban street with tram rails/seams; true D00 is found, but D10 also fires (0.381 > 0.30). Transverse seams and rails are plausible false-trigger patterns for transverse cracks. |
| 09_Czech_000217.jpg | held-out | D10 | D20, D40 | D00 0.43, D10 0.11, D20 0.38, D40 0.90 | Held-out Czech road-edge scene with parked cars; true D10 scores only 0.111 while D40 (0.904) and D20 (0.378) fire. The model misses the annotated transverse crack and over-predicts pothole/alligator damage in a new domain. |

![Figure 3. The six selected failure cases from the selected EfficientNetB0 run (true labels from official XML; predicted labels at validation-tuned thresholds).](reports/experiments/selected_failure_cases.png)

Three patterns recur. First, false positives concentrate on images with strong non-damage texture (dry dirt shoulder in India, car interior/hood overlay in Czech, tram rails/seams), matching the precision drop on unseen imagery. Second, several misses are marginal: D20 in India_001098 scores 0.181 against a 0.20 threshold, and D20 in United_States_002542 scores 0.188, so threshold calibration in a different prevalence regime changes the error mix. Third, the model confuses crack types under low contrast and viewpoint/lighting changes (D10 vs D20/D40 in Czech_000217), which is consistent with known sensitivity of road-damage models to lighting, weather and viewpoint [6], [7], [17], [23].

## 7. Discussion

**Agreement with published work.** The in-country ordering agrees with Omoniyi et al. [16]: pre-trained CNNs outperform a custom CNN trained from scratch, and both pre-trained models beat it on macro-F1 and minimum class F1. The large held-out-country drop agrees qualitatively with cross-domain transfer findings [17], [21], [22]: a model that performs moderately on in-country data does not transfer automatically to an unseen country even when the task taxonomy is identical. The failure of all candidates to satisfy R1 also aligns with the difficulty and class imbalance reported for potholes and other minority damage classes [1], [3], [10].

**Disagreement and scope caution.** Published detector papers report mAP@0.5 comparisons that are not directly comparable to our image-level macro-F1: a detector must localise each instance, whereas our classifier only needs at least one class signal per image. We therefore do not claim that our numbers are better or worse than those studies; we use them for architecture motivation, requirements and expected failure modes. Conversely, the frozen thresholds are strict operational targets, and a different operating point could raise recall or precision but would not change the ordering or repair the domain gap.

**Why the held-out result is plausible.** Czech images differ in camera style, road texture, lane markings, urban scenery and weather, and 62% of the Czech partition are negatives. With frozen ImageNet features and only 20 epochs of head training, the model learns dataset-specific cues (e.g., dry-surface texture, dark dashboard bands) that do not generalise. This is a domain-adaptation problem, not merely a model-capacity problem: both a 2.26 M-parameter and a 4.05 M-parameter backbone degrade by more than 43 percentage points, and the collapse persists across seeds (Section 6.2). Improvements would require fine-tuning, targeted augmentation, local validation data or adaptation methods such as those reviewed in [21], [22], [24].

**Requirement selection and trade-offs.** Applying the fallback rule selected EfficientNetB0 because it is R4-compliant and has the highest held-out macro-F1 (0.185 vs 0.140 and 0.058). This choice is consistent with the frozen rule but should not be over-interpreted: all three models fail R3, and EfficientNetB0 costs 16.3 MB and 21.6 ms versus MobileNetV2's 9.2 MB and 15.0 ms for a held-out gain of 4.4 pp. If R4 were tightened or latency were weighted more, MobileNetV2 would be the pragmatic edge candidate. The accuracy-versus-efficiency conflict is therefore not resolved by the data; it depends on the operational priority.

## 8. Limitations and Risks

1. **Partial geographic coverage and single held-out country.** Only five of the seven RDD2022 sub-datasets were downloaded (Japan and Norway were omitted), and one country (Czech Republic) is the sole held-out test. Results may not represent other countries, camera orientations or crowdsourced sources.
2. **Weak image-level labels.** Targets are derived from bounding-box XML; a class is marked present if one box exists, so small or occluded defects may be absent from the label, and non-target legacy defects are ignored. Some apparent false positives may be label noise rather than model error.
3. **CPU-only, frozen-base training for limited epochs.** Pre-trained bases were frozen and trained for up to 20 epochs with a small head on CPU. Fine-tuning, longer schedules, higher input resolution or GPU training could change absolute results and were not evaluated.
4. **Threshold calibration does not transfer.** Per-class thresholds tuned on in-country validation maximise F1 at the in-country prevalence; on Czech data, where negatives dominate, the same thresholds over-predict damage and reduce precision sharply. No Czech data were used for tuning, by design.
5. **Classification scope.** The system reports class presence only; it cannot localise damage, measure severity, estimate repair cost or declare a road safe. Detection remains a separate task.
6. **Metric incomparability and licence.** Detection mAP values in related work are not equivalent to our classification metrics. RDD2022-derived data and models are subject to CC BY-SA 4.0 attribution and share-alike terms.

## 9. Conclusion

This CCP compared three TensorFlow/Keras Sequential classifiers for multi-label road-damage classification under requirements, conflicts and a selection rule frozen before training. EfficientNetB0 achieved the best in-country test macro-F1 (0.624) and held-out Czech macro-F1 (0.185), while MobileNetV2 was smaller and faster with comparable in-country accuracy (0.622) and the Custom CNN was weakest. All candidates met the efficiency requirement R4, but none satisfied the primary accuracy requirement R1 or the cross-country generalisation requirement R3. The frozen fallback rule therefore selected EfficientNetB0 while recording every shortfall, illustrating a disciplined negative result. Practical deployment on unseen countries would require domain adaptation, local fine-tuning, broader geographic validation and separate localisation work; the reproducible pipeline and artefacts provide a sound basis for those next steps.

## References

[1] D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, and Y. Sekimoto, "RDD2022: A multi-national image dataset for automatic road damage detection," Geoscience Data Journal, vol. 11, no. 4, pp. 846–862, 2024. doi: 10.1002/gdj3.260.

[2] Y. Li, C. Yin, Y. Lei, J. Zhang, and Y. Yan, "RDD-YOLO: Road damage detection algorithm based on improved You Only Look Once version 8," Applied Sciences, vol. 14, no. 8, Art. no. 3360, 2024. doi: 10.3390/app14083360.

[3] J. Zeng and H. Zhong, "YOLOv8-PD: An improved road damage detection algorithm based on YOLOv8n model," Scientific Reports, vol. 14, no. 1, Art. no. 12052, 2024. doi: 10.1038/s41598-024-62933-z.

[4] Y. Ji, A. Zhang, Z. Chen, M. Wei, Z. Yu, X. Zhang, and L. Han, "Lightweight road damage detection algorithm based on the improved YOLO model," in 2024 5th Int. Conf. on Artificial Intelligence and Electromechanical Automation (AIEA), 2024, pp. 832–835. doi: 10.1109/AIEA62095.2024.10692408.

[5] Y. Jiang, "Road damage detection and classification using deep neural networks," Discover Applied Sciences, vol. 6, no. 8, Art. no. 421, 2024. doi: 10.1007/s42452-024-06129-0.

[6] M. Jakubec, E. Lieskovska, B. Bucko, and K. Zabovska, "Pothole detection in adverse weather: Leveraging synthetic images and attention-based object detection methods," Multimedia Tools and Applications, vol. 83, no. 39, pp. 86955–86982, 2024. doi: 10.1007/s11042-024-19723-6.

[7] A. Arsenos, V. Karampinis, E. Petrongonas, C. Skliros, D. Kollias, S. Kollias, and A. Voulodimos, "Common corruptions for evaluating and enhancing robustness in air-to-air visual object detection," IEEE Robotics and Automation Letters, vol. 9, no. 7, pp. 6688–6695, 2024. doi: 10.1109/LRA.2024.3408485.

[8] X. Feng, T. Peng, N. Qiao, H. Li, Q. Chen, R. Zhang, T. Duan, and J. Gong, "ADWNet: An improved detector based on YOLOv8 for application in adverse weather for autonomous driving," IET Intelligent Transport Systems, vol. 18, no. 10, pp. 1962–1979, 2024. doi: 10.1049/itr2.12566.

[9] H. He, J. Ding, B. Xu, and G.-S. Xia, "On the robustness of object detection models on aerial images," IEEE Transactions on Geoscience and Remote Sensing, vol. 63, pp. 1–12, 2024 (online) / 2025 (print). doi: 10.1109/TGRS.2024.3514741.

[10] W. Wang, X. Yu, B. Jing, Z. Tang, W. Zhang, S. Wang, Y. Xiao, S. Li, and L. Yang, "YOLO-RD: A road damage detection method for effective pavement maintenance," Sensors, vol. 25, no. 5, Art. no. 1442, 2025. doi: 10.3390/s25051442.

[11] N. Guo, R. Zhang, Q. Dong, H. Wang, S. Xu, and G. He, "EADG-YOLO: Road damage detection by improving of YOLOv8n," Journal of Electronic Imaging, vol. 34, no. 1, Art. no. 013026, pp. 1–19, 2025. doi: 10.1117/1.JEI.34.1.013026.

[12] Y. Zhao, B. Shi, X. Duan, W. Zhu, L. Ren, and C. Liao, "Research on road surface damage detection based on SEA-YOLO v8," PLOS ONE, vol. 20, no. 6, Art. no. e0324439, 2025. doi: 10.1371/journal.pone.0324439.

[13] R. Pan and Y. Zhang, "CrackLite-Net: A sustainable transportation-oriented real-time lightweight network for adaptive road crack detection," Sustainability, vol. 17, no. 24, Art. no. 10973, 2025. doi: 10.3390/su172410973.

[14] S. Zhang, Z. Liu, K. Wang, W. Huang, and P. Li, "OBC-YOLOv8: An improved road damage detection model based on YOLOv8," PeerJ Computer Science, vol. 11, Art. no. e2593, 2025. doi: 10.7717/peerj-cs.2593.

[15] L. Ye, S. Lu, F. Hu, Q. Fang, T. Zou, X. Man, and Q. Zhang, "YOLOv8n-SBP: A lightweight and efficient model for pavement distress detection," J. Transp. Eng., Part B: Pavements, vol. 151, no. 4, Art. no. 04025048, 2025. doi: 10.1061/jpeodx.pveng-1815.

[16] T. M. Omoniyi, B. Abel, O. Omoebamije, Z. M. Onimisi, J. C. Matos, J. Tinoco, and T. Q. Minh, "The effect of data augmentation on performance of custom and pre-trained CNN models for crack detection," Applied Sciences, vol. 15, no. 22, Art. no. 12321, 2025. doi: 10.3390/app152212321.

[17] T. Babawarun, T. Pandelani, and H. M. Ngwangwa, "Investigation of the transferability of measured data for application of YOLOv8s in the identification of road defects: An SA-Indian case study," Sustainability, vol. 17, no. 23, Art. no. 10641, 2025. doi: 10.3390/su172310641.

[18] H. Yang, L. Liu, J. Zhang, and K. Guo, "A cross-environmental algorithm for multi-scale road crack detection under extreme weather conditions," Computer-Aided Civil and Infrastructure Engineering, vol. 40, no. 21, pp. 3359–3384, 2025. doi: 10.1111/mice.70014.

[19] S. Aiswarya Lakshmi and S. Suresh, "YOLOv8-based road damage detection on the RDD2022 dataset using hybrid data augmentation," in Technology for a Resilient Future, CRC Press, 2026, pp. 228–232. doi: 10.1201/9781042017546-53.

[20] J. Wang, Z. Bao, W. Zeng, C. Qin, and J. Zhou, "Leakage-aware road damage detection based on GAM-YOLOv8," in Digitalization and Management Innovation V, IOS Press, 2026. doi: 10.3233/FAIA261142.

[21] S. K. Dwivedi, D. Arya, and Y. Sekimoto, "Scaling limits of federated learning for vision-based road damage detection across countries," Advanced Engineering Informatics, vol. 77, Art. no. 105307, online 2026 (issue dated Jan. 2027). doi: 10.1016/j.aei.2026.105307.

[22] S. Lim, D. Kim, H. Kim, J. Jeong, C. Choi, and H. Ahn, "Assessing the domain gap between public crack datasets and UAV imagery for deep learning-based crack segmentation," Applied Sciences, vol. 16, no. 14, Art. no. 6975, 2026. doi: 10.3390/app16146975.

[23] Y. Zanevych, V. Yovbak, O. Basystiuk, N. Shakhovska, S. Fedushko, and S. Argyroudis, "Evaluation of pothole detection performance using deep learning models under low-light conditions," Sustainability, vol. 16, no. 24, Art. no. 10964, 2024. doi: 10.3390/su162410964.

[24] H. Zhang, J. Feng, C. Dai, and Z. Tong, "Pavement crack segmentation based on synthetic data sets and unsupervised domain adaptation," J. Computing in Civil Engineering, vol. 39, no. 6, Art. no. 04025100, 2025. doi: 10.1061/jccee5.cpeng-6675.

[25] D. Arya, H. Maeda, and Y. Sekimoto, "From global challenges to local solutions: A review of cross-country collaborations and winning strategies in road damage detection," Advanced Engineering Informatics, vol. 60, Art. no. 102388, 2024. doi: 10.1016/j.aei.2024.102388.

[26] D. Arya, H. Maeda, and Y. Sekimoto, "Insights from the road damage detection challenge series (2018–2024)," Nature Machine Intelligence, vol. 7, no. 10, pp. 1768–1769, 2025. doi: 10.1038/s42256-025-01132-5.

[27] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2018, pp. 4510-4520.

[28] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in Proc. 36th Int. Conf. Machine Learning (ICML), 2019, pp. 6105-6114.

[29] D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, H. Omata, T. Kashiyama, and Y. Sekimoto, "Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022)," in Proc. IEEE Int. Conf. Big Data (Big Data), 2022, pp. 6378-6386.


## Contribution Table

**Table 10.** Contribution of each team member (rows to be confirmed and expanded by the team).

| Member | Registration ID | Contributions (to confirm/expand) |
| --- | --- | --- |
| Abbas (Group Leader; sole developer and committer) | F2024AI046 | Literature verification and matrix; protocol and requirements; dataset extraction, leakage-aware split and index; TensorFlow/Keras implementation; training, evaluation and error analysis; demo app; draft report/slides assembly (verified: sole author of all Git commits) |
| Abdul Rafey (Group member) | F2024AI047 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |
| Hamza Rehan (Group member) | F2024AI019 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |
| Muhammad Ahmad (Group member) | F2024AI009 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |

> **Repository and contribution note:** all Git commits in this repository are authored by Abbas (sole developer and committer); no teammate commits exist and none have been simulated. The team reports an instructor clarification that one member may perform the implementation and make the commits, so all four members are not required to contribute commits (user-reported approval; no written instructor evidence is held in this repository). Contribution rows for the other members record only verified repository evidence and must be confirmed by the team.
