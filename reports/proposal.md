# 1. PaveGuard: A Requirements-Driven Comparison of Lightweight TensorFlow/Keras Sequential Classifiers for Multi-Label Road-Damage Classification on RDD2022

**Project update (clearly marked):** Week 1 initially scoped PaveGuard as YOLOv8n detection with targeted road-condition augmentation. Before any training, the scope was refined — same dataset and research area — to image-level multi-label classification in the course-mandated TensorFlow/Keras Sequential framework. The original Week-1 plan remains visible in repository history; this document describes the intended methodology as planned work, not as completed work.

## 2. Team

- **Abbas** — **F2024AI046** (Group Leader; GitHub `abbk1214`) — planned sole implementer and committer, per an instructor clarification reported by the team.
- **Abdul Rafey** — **F2024AI047**; **Hamza Rehan** — **F2024AI019**; **Muhammad Ahmad** — **F2024AI009** — no GitHub usernames are recorded for these members, and none are invented here.

## 3. Problem statement

Municipalities must inspect far more road surface than crews can review manually, so a cheap automated first pass that flags which of four damage types appear in a street image would help prioritise where human inspection is spent. Existing road-damage work is dominated by detectors evaluated with mAP on the same countries they were trained on: near-duplicate leakage can inflate reported scores [4], cross-country transfer studies measure large domain drops [3], [5], [6], and accuracy gains usually cost parameters and latency [2]. This project therefore runs a controlled comparison of three lightweight TensorFlow/Keras Sequential classifiers on RDD2022 under requirements frozen before training, with a leakage-aware split and one country held out entirely, so the architecture choice is decided by evidence rather than by a single accuracy number. The motivation is a reproducible, honestly reported screening aid for maintenance planning — not a claim of automated road-safety assessment.

## 4. Objectives

1. **Build a leakage-aware, held-out-country benchmark on RDD2022.** The study will extract five official subsets (19,717 images after removing one byte-identical duplicate), derive four image-level labels from the official Pascal VOC boxes, group near-duplicates (16x16 average-hash, Hamming distance <= 8, confirmed by 64x64 normalised cross-correlation >= 0.75) so they cannot straddle partitions, hold the Czech Republic out entirely, and record every file list in a committed index.
2. **Compare three TensorFlow/Keras Sequential candidates under frozen requirements.** The study will train a Custom CNN, MobileNetV2 and EfficientNetB0 on the identical split with fixed seeds and identical schedules, and measure macro-F1, per-class precision/recall/F1, parameter count, model size and batch-1 CPU latency against four frozen requirements (R1 accuracy, R2 recall, R3 cross-country generalisation, R4 cost), repeating the selected configuration over at least three seeds.
3. **Select by a pre-registered rule, analyse failures and demonstrate the model.** The study will apply a selection rule frozen before training — reporting every shortfall instead of retuning thresholds on test data — inspect at least five genuine failure cases, and ship a local Gradio upload-and-analyse demo that states its scope limits with every prediction.

## 5. Literature summary

Verified 2024-2026 work establishes RDD2022 detection baselines and lightweight variants, shows pre-trained CNNs outperforming from-scratch CNNs for crack recognition [2], documents score inflation from visual duplicates [4], and measures large cross-country domain drops [3], [5], [6]; a challenge-series review frames multi-country generalisation as the open problem [7]. The gap this project addresses is a requirements-frozen, leakage-aware comparison of lightweight Sequential classifiers for image-level multi-label classification, where accuracy, recall, cross-country robustness and efficiency are judged together — published detector papers report these only separately, and usually with incomparable metrics.

## 6. Dataset

| Item | Value |
| --- | --- |
| Dataset | **RDD2022** (Road Damage Detection 2022), released with the CRDDC'2022 challenge |
| Link | **doi.org/10.6084/m9.figshare.21431547.v1** — free, ungated Figshare release (13.26 GB ZIP) |
| Type and size | 47,420 road images from six countries; 55,007 annotated instances in the four challenge classes |
| This study | five official subsets (China_MotorBike, China_Drone, United_States, India, Czech Republic); 19,717 images after deduplication; Czech Republic held out entirely |
| Classes | D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole |
| Class balance | verified instance counts D00 26,016 / D10 11,830 / D20 10,617 / D40 6,544; China_MotorBike is about 10% of the extracted corpus |
| Format | Pascal VOC XML; image-level labels derived from boxes; images with no target box kept as all-zero negatives |
| Licence | **CC BY-SA 4.0**, free and ungated via Figshare; the dataset is not redistributed in this repository |
| Why suitable | public multi-national benchmark used by 2024-2026 papers [1]-[3], enabling direct comparison with published baselines |

The official test annotations were never released, so the study is defined on a leakage-aware re-split of the released train data with one country held out entirely; the full audit is in `reports/research/dataset-assessment.md`.

## 7. Proposed method

**Methodology.** Image-level multi-label targets will be derived from the official boxes (a class bit is 1 when at least one box of that class exists; images with no target box are negatives). The split will remove byte-identical duplicates by SHA-256, cluster near-duplicates by perceptual hash with normalised cross-correlation confirmation, match negative fractions within subsets, and reserve the Czech Republic for evaluation only. Every candidate will use the identical committed index, seed 20241208 with replicate seeds 7 and 19, and the same schedule.

**Architecture.** All candidates are `tf.keras.Sequential` models ending in a four-unit sigmoid head trained with binary cross-entropy on 128x128 RGB input: (i) a Custom CNN with four conv-maxpool blocks and global average pooling (about 0.11 M parameters); (ii) MobileNetV2 with a frozen ImageNet base (about 2.26 M); (iii) EfficientNetB0 with a frozen ImageNet base (about 4.05 M) [8], [9]. Training uses Adam 1e-3, batch size 32, at most 20 epochs, early stopping, ReduceLROnPlateau, dropout 0.3 and photometric augmentation only — no flips, because flips swap D00/D10 orientation labels. Per-class thresholds will be tuned on validation F1 (grid 0.05-0.95) and frozen before any test evaluation.

**Selection.** Four requirements — R1 accuracy (test macro-F1 >= 0.65, no class F1 < 0.45), R2 recall (every class >= 0.50), R3 held-out-country generalisation (Czech macro-F1 >= 0.45, drop <= 20 percentage points) and R4 cost (<= 25 MB, <= 5 M parameters, <= 150 ms batch-1 CPU) — together with a fallback selection rule, will be frozen in `reports/research/ccp-protocol.md` before any model is trained.

**Tools and technologies.** Python 3.12; TensorFlow 2.22.0 (CPU wheel) and Keras 3.16.0; NumPy, Pandas, Matplotlib and scikit-learn; Jupyter notebooks; pytest; and Gradio for the local-only demo. The environment is pinned in `requirements.txt`, and all artefacts (index, models, metrics, curves) are committed for reproducibility.

**How it differs.** Unlike published detector studies that report mAP on a random split, this project judges image-level classification jointly on accuracy, recall, cross-country robustness and efficiency under a frozen protocol with leakage control, and treats a negative result as a first-class outcome.

## 8. Evaluation metrics

**Metrics.** Per-class precision, recall, F1 and support; macro- and micro-F1, exact-match and Hamming loss; AUROC and average precision where defined; parameter count, on-disk size, training time and batch-1 CPU latency — each reported for the validation, in-country test and held-out Czech partitions, with mean +/- standard deviation over at least three seeds.

**Expected outcomes.** The project expects to select one R4-compliant candidate by the frozen rule with every shortfall stated explicitly, to quantify the in-country versus held-out-country gap rather than hide it, and to deliver a reproducible artefact set (index, trained models, metrics, curves, failure cases, demo, report). A negative result against R1 or R3 will be reported as such, not tuned away.

**Limitations and scope.** Image-level classification only — no bounding-box output, localisation, severity, repair-cost or safety claims. Five of seven official subsets and one held-out country; no Pakistan data validation and no field deployment; weak box-derived labels; frozen bases trained briefly on CPU; no motorcycle-specific evaluation; the Gradio demo runs locally only, and an all-zero prediction means no target class was flagged — not that a road is clean or safe.

## 9. References

[1] D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, and Y. Sekimoto, "RDD2022: A multi-national image dataset for automatic road damage detection," *Geoscience Data Journal*, vol. 11, no. 4, pp. 846-862, 2024. doi: 10.1002/gdj3.260.

[2] T. M. Omoniyi, B. Abel, O. Omoebamije, Z. M. Onimisi, J. C. Matos, J. Tinoco, and T. Q. Minh, "The effect of data augmentation on performance of custom and pre-trained CNN models for crack detection," *Applied Sciences*, vol. 15, no. 22, Art. no. 12321, 2025. doi: 10.3390/app152212321.

[3] T. Babawarun, T. Pandelani, and H. M. Ngwangwa, "Investigation of the transferability of measured data for application of YOLOv8s in the identification of road defects: An SA-Indian case study," *Sustainability*, vol. 17, no. 23, Art. no. 10641, 2025. doi: 10.3390/su172310641.

[4] J. Wang, Z. Bao, W. Zeng, C. Qin, and J. Zhou, "Leakage-aware road damage detection based on GAM-YOLOv8," in *Digitalization and Management Innovation V*, IOS Press, 2026. doi: 10.3233/FAIA261142.

[5] S. K. Dwivedi, D. Arya, and Y. Sekimoto, "Scaling limits of federated learning for vision-based road damage detection across countries," *Advanced Engineering Informatics*, vol. 77, Art. no. 105307, 2026. doi: 10.1016/j.aei.2026.105307.

[6] S. Lim, D. Kim, H. Kim, J. Jeong, C. Choi, and H. Ahn, "Assessing the domain gap between public crack datasets and UAV imagery for deep learning-based crack segmentation," *Applied Sciences*, vol. 16, no. 14, Art. no. 6975, 2026. doi: 10.3390/app16146975.

[7] D. Arya, H. Maeda, and Y. Sekimoto, "From global challenges to local solutions: A review of cross-country collaborations and winning strategies in road damage detection," *Advanced Engineering Informatics*, vol. 60, Art. no. 102388, 2024. doi: 10.1016/j.aei.2024.102388.

[8] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2018, pp. 4510-4520. doi: 10.1109/CVPR.2018.00474.

[9] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. 36th Int. Conf. Machine Learning (ICML)*, 2019, pp. 6105-6114. arXiv:1905.11946.

[10] Y. Jiang, "Road damage detection and classification using deep neural networks," *Discover Applied Sciences*, vol. 6, no. 8, Art. no. 421, 2024. doi: 10.1007/s42452-024-06129-0.

## 10. Suggested plan for the week

Days 1-2: team and area search. Days 3-4: read papers, complete the literature table and define the gap (done — 26 verified rows). Day 5: select, download and inspect the dataset (done — audit and sample inspection). Day 6: create the GitHub repository and push regularly — repository is local; push awaits authorization (the team reports the instructor allows one member to make the commits). Day 7: write and submit the proposal (this document).
