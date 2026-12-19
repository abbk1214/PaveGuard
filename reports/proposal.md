# 1. PaveGuard: Evaluating Targeted Road-Condition Augmentation for Lightweight YOLOv8n Road-Damage Detection on RDD2022

## 2. Team

- **Abbas** — **F2024AI046** (Leader; sole developer/committer) — GitHub `abbk1214`
- **Abdul Rafey** — **F2024AI047** · **Hamza Rehan** — **F2024AI019** · **Muhammad Ahmad** — **F2024AI009** — no GitHub accounts; contributions unverified in repo history (see `reports/final-audit.md`).

## 3. Problem statement

Automated road-damage detection is needed for low-cost, continuous inspection by
municipalities and road agencies, but published detectors are typically trained
and evaluated on clear, well-lit imagery, so their behaviour under rain, fog,
low light, motion blur and exposure change is largely unmeasured. Recent work on
RDD2022 has established accuracy and efficiency baselines for YOLO-family
detectors, and separate work has shown that targeted weather augmentation helps
on adverse-condition pothole datasets. What is missing is a single controlled
study that fixes the detector at YOLOv8n, makes augmentation the only
intervention, and evaluates clean images, a severity-controlled synthetic
corruption benchmark and a held-out country together, under a leakage-aware
split, with accuracy and compute reported side by side. This project runs that
controlled experiment on RDD2022, treating PaveGuard as an empirical study
rather than a new architecture.

## 4. Objectives

1. **Establish a reproducible, leakage-aware YOLOv8n baseline on RDD2022.**
   Train pretrained YOLOv8n on a split grouped by reconstructed scene, so
   repeated views of the same road surface cannot straddle partitions, and
   record mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class AP for
   D00/D10/D20/D40, country-wise results, parameter count, model size, GFLOPs
   and inference latency, over at least three random seeds with a committed
   split manifest.
2. **Test whether targeted road-condition augmentation improves
   corrupted-image detection without harming clean-image detection.** Train the
   same YOLOv8n with the targeted augmentation as the *only* change.
   *Hypothesis (not a guarantee):* mean mAP@0.5 on the corrupted test sets
   improves by at least +3 percentage points while clean-test mAP@0.5 stays
   within 2 percentage points of the baseline; per-corruption-family and
   per-severity breakdowns are reported, and a negative result is reported as
   a valid outcome.
3. **Evaluate clean, corrupted and held-out-country performance, measure
   efficiency, and deploy the selected model through Gradio.** Score the
   selected checkpoint (chosen by the pre-registered rule) across the full
   condition matrix, report accuracy and latency, and ship a Gradio app that
   returns damage class, box and confidence for an uploaded road image. The
   Gradio app is a Week 4 deliverable and is specified, not built, in Week 1.

## 5. Literature summary

Verified 2024–2026 work establishes RDD2022 YOLO-family baselines at
mAP@0.5 of 62.5 %, 63.2 % and 65.7 %, with lightweight variants at 2.3 M
parameters and 111.9 FPS, and shows that visual duplicates can inflate scores
by 0.4–1.0 percentage points, making leakage-aware splitting and duplicate
screening mandatory. Targeted weather augmentation has already produced
+11 %/+19 % mAP@0.5 gains in evening/night conditions, and corruption
benchmarks with severity escalation are established for detectors — but the
closest federated multi-country study reports that synthetic augmentation can
yield *negative* gains when inter-domain feature alignment is limited. The gap
is therefore a single controlled study that holds YOLOv8n fixed, isolates
augmentation as the sole intervention, and measures clean, corrupted and
held-out-country performance together with efficiency under a leakage-aware
split.

## 6. Dataset

| Item | Value |
| --- | --- |
| Dataset | **RDD2022** (Road Damage Detection 2022), released with the CRDDC'2022 challenge |
| **Link** | **[doi.org/10.6084/m9.figshare.21431547.v1](https://doi.org/10.6084/m9.figshare.21431547.v1)** — free, ungated Figshare release (13.26 GB ZIP) |
| Type & size | 47,420 road images from six countries; 55,007 annotated instances in the four challenge classes |
| Countries | Japan, India, Czech Republic, Norway, United States, China (7 sub-datasets — China splits into drone and motorbike) |
| Classes | D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole |
| Class balance | Verified instance counts: D00 26,016 / D10 11,830 / D20 10,617 / D40 6,544 — longitudinal cracks dominate, potholes are rarest |
| Format | **Pascal VOC XML** (one XML per image) with per-country folders; the raw XMLs hold 12 label strings, so legacy labels are filtered out explicitly |
| Licence / access | **CC BY-SA 4.0**, free and ungated via Figshare; the dataset is not redistributed in this repository |
| Why suitable | The reference benchmark for multi-national road-damage detection, used by numerous 2024–2026 papers, enabling direct comparison of published baselines |

Full audit, including country-wise counts, class distribution, annotation
format, duplicate/near-duplicate findings, access conditions and the proposed
leakage-aware split, is in `reports/research/dataset-assessment.md`. The
official test annotations were **never released**, so the study is defined on
a leakage-aware re-split of the released train data with one country held out
entirely, and the held-out country is fixed by the audit rather than by
assumption.

## 7. Proposed method

Two arms, identical in every respect except the augmentation pipeline.
**Arm A (standard):** pretrained `yolov8n.pt` with Ultralytics default
augmentation. **Arm B (augmented):** the same checkpoint and schedule plus a
targeted road-condition pipeline built with Albumentations — motion blur, fog
and haze, low light, rain streaks, and brightness/contrast jitter — each with
bounded severity so the damage label stays visible; one transform is applied
per image so per-family effects remain interpretable, and half of the training
images stay clean so that Arm B is Arm A *plus* a corruption mixture. Geometric
augmentation, image size, epochs, optimiser, batch size and seed are held
constant across arms, so augmentation is the sole variable.

**Data pipeline.** The official split is not used (its test annotations were
never released) and neither is the common 70/15/15 re-split of the train
images. RDD2022 publishes no sequence identifiers and adjacent filenames are
not adjacent video frames, so images are grouped by **reconstructed scene** —
perceptual-hash clusters, confirmed on the actual pixels by normalised
cross-correlation — and the split is made at that cluster level, so repeated
views of one road surface cannot straddle train and test. Byte-identical
images are scrubbed, the negative fraction is matched across partitions within
each sub-dataset, and one country is removed from training entirely and
reserved as the cross-country test set. The exact file lists and seed are
written to a JSON manifest, committed in Week 2.

**Evaluation.** A corruption benchmark is generated once with fixed seeds and
applied to the *test* images only, so both arms score byte-identical corrupted
inputs: five corruption families × three severities. Metrics: mAP@0.5,
mAP@0.5:0.95, precision, recall, F1, per-class AP, country-wise results,
parameters, model size, GFLOPs and mean/p95 inference latency; ≥ 3 seeds with
bootstrap 95 % confidence intervals over scene clusters.

**Tools.** Python 3.12, Ultralytics 8.4.230 (YOLOv8n), PyTorch 2.15.0,
Albumentations 2.0.8, OpenCV 5.1.0, Gradio (Week 4). Training runs on a GPU
host; the repository pins the environment for reproducibility.

## 8. Evaluation metrics

**Accuracy:** mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class AP
(D00/D10/D20/D40), reported per condition (clean / corrupted / held-out
country), per corruption family, per severity and per country; mean ± standard
deviation over ≥ 3 seeds with bootstrap 95 % CIs over scene clusters.
**Efficiency:** parameter count, on-disk model size, GFLOPs, and mean and p95
inference latency at fixed batch size on both CPU and GPU.

## 9. References

[1] D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, and Y. Sekimoto, "RDD2022: A multi-national image dataset for automatic road damage detection," *Geoscience Data Journal*, vol. 11, no. 4, pp. 846–862, 2024, doi: 10.1002/gdj3.260.

[2] Y. Li, C. Yin, Y. Lei, J. Zhang, and Y. Yan, "RDD-YOLO: Road damage detection algorithm based on improved You Only Look Once version 8," *Applied Sciences*, vol. 14, no. 8, Art. no. 3360, 2024, doi: 10.3390/app14083360.

[3] J. Zeng and H. Zhong, "YOLOv8-PD: An improved road damage detection algorithm based on YOLOv8n model," *Scientific Reports*, vol. 14, no. 1, Art. no. 12052, 2024, doi: 10.1038/s41598-024-62933-z.

[4] M. Jakubec, E. Lieskovska, B. Bucko, and K. Zabovska, "Pothole detection in adverse weather: Leveraging synthetic images and attention-based object detection methods," *Multimedia Tools and Applications*, vol. 83, no. 39, pp. 86955–86982, 2024, doi: 10.1007/s11042-024-19723-6.

[5] A. Arsenos, V. Karampinis, E. Petrongonas, C. Skliros, D. Kollias, S. Kollias, and A. Voulodimos, "Common corruptions for evaluating and enhancing robustness in air-to-air visual object detection," *IEEE Robotics and Automation Letters*, vol. 9, no. 7, pp. 6688–6695, 2024, doi: 10.1109/LRA.2024.3408485.

[6] X. Feng, T. Peng, N. Qiao, H. Li, Q. Chen, R. Zhang, T. Duan, and J. Gong, "ADWNet: An improved detector based on YOLOv8 for application in adverse weather for autonomous driving," *IET Intelligent Transport Systems*, vol. 18, no. 10, pp. 1962–1979, 2024, doi: 10.1049/itr2.12566.

[7] W. Wang, X. Yu, B. Jing, Z. Tang, W. Zhang, S. Wang, Y. Xiao, S. Li, and L. Yang, "YOLO-RD: A road damage detection method for effective pavement maintenance," *Sensors*, vol. 25, no. 5, Art. no. 1442, 2025, doi: 10.3390/s25051442.

[8] Y. Zhao, B. Shi, X. Duan, W. Zhu, L. Ren, and C. Liao, "Research on road surface damage detection based on SEA-YOLO v8," *PLOS ONE*, vol. 20, no. 6, Art. no. e0324439, 2025, doi: 10.1371/journal.pone.0324439.

[9] T. M. Omoniyi, B. Abel, O. Omoebamije, Z. M. Onimisi, J. C. Matos, J. Tinoco, and T. Q. Minh, "The effect of data augmentation on performance of custom and pre-trained CNN models for crack detection," *Applied Sciences*, vol. 15, no. 22, Art. no. 12321, 2025, doi: 10.3390/app152212321.

[10] T. Babawarun, T. Pandelani, and H. M. Ngwangwa, "Investigation of the transferability of measured data for application of YOLOv8s in the identification of road defects: An SA-Indian case study," *Sustainability*, vol. 17, no. 23, Art. no. 10641, 2025, doi: 10.3390/su172310641.

[11] J. Wang, Z. Bao, W. Zeng, C. Qin, and J. Zhou, "Leakage-aware road damage detection based on GAM-YOLOv8," in *Digitalization and Management Innovation V*, IOS Press, 2026, doi: 10.3233/FAIA261142.

[12] S. K. Dwivedi, D. Arya, and Y. Sekimoto, "Scaling limits of federated learning for vision-based road damage detection across countries," *Advanced Engineering Informatics*, vol. 77, Art. no. 105307, online 2026, doi: 10.1016/j.aei.2026.105307.

[13] S. Lim, D. Kim, H. Kim, J. Jeong, C. Choi, and H. Ahn, "Assessing the domain gap between public crack datasets and UAV imagery for deep learning-based crack segmentation," *Applied Sciences*, vol. 16, no. 14, Art. no. 6975, 2026, doi: 10.3390/app16146975.

[14] Y. Zanevych, V. Yovbak, O. Basystiuk, N. Shakhovska, S. Fedushko, and S. Argyroudis, "Evaluation of pothole detection performance using deep learning models under low-light conditions," *Sustainability*, vol. 16, no. 24, Art. no. 10964, 2024, doi: 10.3390/su162410964.

[15] D. Arya, H. Maeda, and Y. Sekimoto, "From global challenges to local solutions: A review of cross-country collaborations and winning strategies in road damage detection," *Advanced Engineering Informatics*, vol. 60, Art. no. 102388, 2024, doi: 10.1016/j.aei.2024.102388.

## 10. Suggested plan for the week

Days 1–2: team and area search. Days 3–4: read papers, complete the literature table and define the gap (done — 26 verified rows). Day 5: select, download and inspect the dataset (done — audit and sample inspection). Day 6: create the GitHub repository and make the first commit from every member — **pending** (repository is local; teammates not yet added). Day 7: write and submit the proposal (this document).
