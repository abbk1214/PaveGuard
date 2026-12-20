# PaveGuard: TensorFlow/Keras Sequential Road-Damage Classification on RDD2022

**Course:** AI335L Semester Project | **Team (4 members):** Abbas (F2024AI046, Group Leader); Abdul Rafey (F2024AI047); Hamza Rehan (F2024AI019); Muhammad Ahmad (F2024AI009) | **LeaderRegID:** F2024AI046

> **DRAFT — student review and rewrite required before submission.** All numbers were generated from saved run artefacts in `reports/experiments/`; verify them and rewrite the prose in the team's own words. Member names and registration IDs are confirmed; no GitHub usernames exist for members other than Abbas (`abbk1214`), and the contribution rows reflect only verified repository evidence and must be reviewed by the team.

## Abstract

PaveGuard is a TensorFlow/Keras Sequential deep-learning project for image-level multi-label classification of road damage in RDD2022 photographs. Using official Pascal VOC annotations, four target classes (D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole) were derived for 19,717 images from five official subsets, with Czech Republic held out entirely as an unseen-country test. Three Sequential variants (Custom CNN, MobileNetV2, EfficientNetB0) were trained on the same leakage-aware split with fixed seeds and overfitting controls. All models were small and fast (1.3-16.3 MB; 4.0-21.6 ms CPU per image), and the best in-country test macro-F1 was 0.624. On held-out Czech images performance fell to 0.058-0.185 macro-F1, exposing a strong domain shift. The project delivers modular code, reproducible evaluation, failure analysis, a working upload-and-analyse demo and an honest assessment of limitations and ethical risks.

## 1. Problem and Objectives

Road cracks and potholes are widespread infrastructure defects whose manual inspection is slow and costly. A lightweight model that flags which supported damage types appear in a street-level image can help prioritise inspection. The project objective is to build, evaluate and demonstrate a **TensorFlow/Keras Sequential** classifier for four RDD2022 damage classes, comparing at least three architecture candidates on the same split, with fixed seeds, overfitting controls, saved metrics/curves, genuine failure cases and an unseen-input inference demo. The output is image-level presence only: no bounding boxes, severity, repair cost or safety judgement. Existing YOLOv8n/PyTorch Week 1 utilities are kept separately and are not part of this Sequential project.

## 2. Dataset and Preprocessing

RDD2022 (Figshare DOI 10.6084/m9.figshare.21431547.v1, CC BY-SA 4.0) is a multi-country road-damage benchmark [1]. Five official subsets were extracted (China_MotorBike 1,977; China_Drone 2,401; United_States 4,804; India 7,706; Czech 2,829 held out), giving **19,717 images** after removing one byte-identical duplicate. China_MotorBike is about 10% of this corpus; no motorcycle-specific evaluation was performed, so the model is not proven motorcycle-specific. Labels come from official XML boxes; images with no target box are kept as negatives. The leakage-aware split groups near-duplicates (16x16 average-hash perceptual clustering confirmed by 64x64 grayscale normalised cross-correlation), matches negative fractions within subsets and keeps Czech entirely out of train/validation/test.

**Table 1.** Leakage-aware partition summary: image counts, negative fractions and per-class positive counts.

| Partition | Images | Negatives | D00 pos. | D10 pos. | D20 pos. | D40 pos. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 11,820 | 3,568 | 5,167 | 2,908 | 2,213 | 1,302 |
| Validation | 2,534 | 721 | 1,181 | 606 | 504 | 285 |
| Test | 2,534 | 719 | 1,120 | 648 | 530 | 287 |
| Held-out Czech | 2,829 | 1,757 | 764 | 300 | 129 | 154 |

Images are decoded as RGB, resized to 128x128 and passed as float32 pixels; each model embeds its normalisation. Training uses brightness and contrast augmentation only (no flips, because flips swap D00/D10 orientation labels). Validation, test and held-out sets are unaugmented. A committed five-image sample (one negative and one per class) with XML files is in `data/samples/classification/`, and `data/download_rdd2022.py` documents/downloads the official data.

## 3. Methodology

**Architectures.** All variants are `tf.keras.Sequential` models ending in a four-unit sigmoid dense layer with binary cross-entropy loss:

**Table 2.** The three TensorFlow/Keras Sequential variants and the rationale for including each.

| Variant | Design | Why included |
| --- | --- | --- |
| Custom CNN | Four conv-maxpool blocks, global average pooling, dropout 0.3, sigmoid head | From-scratch baseline; smallest model |
| MobileNetV2 | Frozen ImageNet base + global average pooling + dropout 0.3 + sigmoid head | Efficient transfer learning [27]; lightweight target |
| EfficientNetB0 | Frozen ImageNet base + global average pooling + dropout 0.3 + sigmoid head | Stronger capacity/scaling [28]; accuracy target |

**Training and overfitting control.** Adam (learning rate 1e-3), batch size 32, up to 20 epochs, early stopping on validation loss (patience 5, restore best weights), `ReduceLROnPlateau` (factor 0.5), dropout 0.3, photometric augmentation and frozen pre-trained bases. Seeds are fixed; primary seed 20241208 and replicate seeds 7, 19 (41 optional) use the identical split. All preprocessing, model building, training, evaluation and prediction logic is in `src/paveguard/classification/` with CLI scripts in `scripts/`.

**Evaluation.** Per-class thresholds are tuned on validation F1 (grid 0.05-0.95) and frozen before test evaluation. Metrics include per-class precision, recall, F1, support and TP/FP/FN; macro/micro F1, exact-match and Hamming loss; AUROC/average precision where defined; parameters, model size, training time and CPU latency; learning curves; and at least five failure cases.

**Unseen-input demonstration.** `app/app.py` is a Gradio interface that loads the exported selected model (`models/model.keras`, 16.32 MB, metadata/SHA-256 in `models/model_metadata.json`) and lets a user upload a road image, click **Analyze Road**, and see supported classes above thresholds, probabilities, inference time and scope/limitations. The server runs locally only (no backend upload, storage or transmission). An all-zero output means none of the four supported classes was flagged above its threshold — it does **not** mean the road is clean, undamaged or safe. Invalid or non-image inputs return a clear error. The notebook also runs single-image inference on the committed sample. The report and demo use validation-tuned thresholds.

## 4. Results and Analysis

**Table 3.** Primary-seed (20241208) comparison of the three variants: training, size, latency and macro-F1 on both test splits.

| Variant | Epochs | Parameters | Size | CPU latency | Test macro-F1 | Min recall | Held-out macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 16 | 106,916 | 1.30 MB | 4.0 ms | 0.559 | 0.453 | 0.058 |
| MobileNetV2 | 17 | 2,263,108 | 9.24 MB | 15.0 ms | 0.622 | 0.610 | 0.140 |
| EfficientNetB0 | 20 | 4,054,695 | 16.32 MB | 21.6 ms | 0.624 | 0.540 | 0.185 |

The two pre-trained models clearly outperform the scratch CNN in-country (macro-F1 0.624 and 0.622 vs 0.559), consistent with [16]. All three are far below the 25 MB / 150 ms efficiency limits. However, held-out Czech macro-F1 drops to 0.058-0.185, a 43.9-50.1 percentage-point fall, showing that good in-country numbers do not imply cross-country reliability (consistent with [17], [21], [22]). Under the pre-registered fallback rule the best R4-compliant held-out model is **EfficientNetB0**, selected with the performance shortfall documented.

**Table 4.** Per-class precision, recall and F1 of the selected EfficientNetB0 run on the in-country test and held-out Czech splits.

| Class | Test precision | Test recall | Test F1 | Held-out recall | Held-out F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| D00 (longitudinal crack) | 0.777 | 0.798 | 0.788 | 0.632 | 0.377 |
| D10 (transverse crack) | 0.541 | 0.856 | 0.663 | 0.147 | 0.125 |
| D20 (alligator crack) | 0.439 | 0.642 | 0.521 | 0.713 | 0.109 |
| D40 (pothole) | 0.507 | 0.540 | 0.523 | 0.604 | 0.129 |
| **Macro** | **0.566** | **0.709** | **0.624** | **0.524** | **0.185** |

![Figure 1. Selected EfficientNetB0 learning curves (loss, accuracy, AUC) over 20 epochs; training took 44.0 min on CPU.](reports/experiments/runs/efficientnet_b0_seed20241208/curves.png)

Replicate seeds (7, 19) gave in-country macro-F1 0.625 +/- 0.004 and held-out macro-F1 0.180 +/- 0.006 across 3 seeds, so the domain-shift gap is stable across seeds. Figure 2 shows the in-country versus held-out comparison and latency.

![Figure 2. In-country vs held-out macro-F1 and CPU latency of the three primary-seed variants.](reports/experiments/comparison.png)

**Failure analysis (six genuine cases).**

**Table 5.** Six inspected failure cases with true labels from the official XML and predictions at validation-tuned thresholds.

| Case | Partition | True | Predicted | Max prob. | Error type |
| --- | --- | --- | --- | ---: | --- |
| 00_India_009471.jpg | test | none | D20, D40 | 0.95 | false positive on negative |
| 01_India_001098.jpg | test | D20 | none | 0.49 | missed all damage |
| 03_United_States_002542.jpg | test | D10, D20 | D00, D10 | 0.97 | wrong class and missed |
| 06_Czech_003330.jpg | held-out | none | D00, D10, D20 | 0.96 | false positive on negative |
| 08_Czech_001315.jpg | held-out | D00 | D00, D10 | 0.93 | false positive class |
| 09_Czech_000217.jpg | held-out | D10 | D20, D40 | 0.90 | wrong class and missed |

![Figure 3. The six inspected failure cases: unwanted classes on negatives, marginal misses and class confusions (true labels from official XML).](reports/experiments/selected_failure_cases.png)

The failures show three mechanisms. (1) **Texture false positives:** an unpaved dirt shoulder (India_009471) and a Czech dashboard/road-edge scene (Czech_003330) fire damage classes at high confidence even though no target box exists. (2) **Marginal misses:** India_001098 has true D20 but scores 0.181 against the 0.20 threshold, and United_States_002542 misses D20 at 0.188; validation-tuned thresholds do not transfer when class prevalence changes. (3) **Class confusion under domain/lighting change:** Czech_000217 misses true D10 (0.111) and predicts D40/D20; Czech_001315 adds D10 on a tram-rail/seam scene. These patterns match the precision collapse on held-out data and the robustness concerns in [6], [7], [17], [23].

## 5. Discussion, Ethics and Limitations

**Innovation beyond labs.** The project contributes a leakage-aware held-out-country evaluation protocol, validation-tuned per-class thresholds frozen before test, three Sequential architecture variants with efficiency measurements, genuine failure-case analysis, and an interactive upload-and-analyse demo with input validation. These go beyond weekly lab exercises and prioritise honest reporting over optimistic single-split accuracy.

**Privacy and ethics.** The system processes road-scene images and must not be used to identify people, vehicles or number plates; no personal data is collected, stored or transmitted by the demo, and uploads are processed locally. Users should not upload sensitive or personal photos. Outputs are advisory only and must not drive legal, insurance, engineering or safety decisions without expert review.

**Bias.** The training data covers only five official subsets and is dominated by particular countries, cameras and daylight conditions; the held-out Czech subset has a high negative fraction and different scenery. Model performance therefore varies strongly by geography, camera mount, weather and lighting. The four-class taxonomy also omits legacy/non-target damage types, which may be silently treated as negatives. Thresholds tuned on in-country validation are biased toward in-country precision/recall balance.

**Limitations.** (i) Image-level labels derived from boxes are weak for small or occluded damage; (ii) five of seven official sub-datasets were downloaded and only one country is held out; (iii) pre-trained bases were frozen on CPU for limited epochs; (iv) the classifier cannot localise, grade severity, estimate cost or declare safety; (v) the selected model is not deployable across countries without adaptation such as fine-tuning or domain adaptation [21], [24]. Errors of this kind mean the tool should be presented as a screening aid and research prototype, not an operational authority.

## 6. Conclusion

PaveGuard delivered a complete TensorFlow/Keras Sequential workflow for multi-label RDD2022 road-damage classification: modular code, a leakage-aware held-out-country split, three trained variants, saved metrics/curves, six genuine failure cases, an unseen-input demo and this report. Pre-trained Sequential backbones gave the best in-country performance (macro-F1 0.624), but all variants degraded sharply on unseen Czech data (best 0.185), showing that efficient in-country classification does not guarantee cross-country generalisation. The deliverable is reproducible and technically honest; next steps are broader data coverage, fine-tuning/domain adaptation and separate localisation work.

## References

[1] D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, and Y. Sekimoto, "RDD2022: A multi-national image dataset for automatic road damage detection," Geoscience Data Journal, vol. 11, no. 4, pp. 846–862, 2024. doi: 10.1002/gdj3.260.

[2] Y. Li, C. Yin, Y. Lei, J. Zhang, and Y. Yan, "RDD-YOLO: Road damage detection algorithm based on improved You Only Look Once version 8," Applied Sciences, vol. 14, no. 8, Art. no. 3360, 2024. doi: 10.3390/app14083360.

[3] J. Zeng and H. Zhong, "YOLOv8-PD: An improved road damage detection algorithm based on YOLOv8n model," Scientific Reports, vol. 14, no. 1, Art. no. 12052, 2024. doi: 10.1038/s41598-024-62933-z.

[4] W. Wang, X. Yu, B. Jing, Z. Tang, W. Zhang, S. Wang, Y. Xiao, S. Li, and L. Yang, "YOLO-RD: A road damage detection method for effective pavement maintenance," Sensors, vol. 25, no. 5, Art. no. 1442, 2025. doi: 10.3390/s25051442.

[5] R. Pan and Y. Zhang, "CrackLite-Net: A sustainable transportation-oriented real-time lightweight network for adaptive road crack detection," Sustainability, vol. 17, no. 24, Art. no. 10973, 2025. doi: 10.3390/su172410973.

[6] L. Ye, S. Lu, F. Hu, Q. Fang, T. Zou, X. Man, and Q. Zhang, "YOLOv8n-SBP: A lightweight and efficient model for pavement distress detection," J. Transp. Eng., Part B: Pavements, vol. 151, no. 4, Art. no. 04025048, 2025. doi: 10.1061/jpeodx.pveng-1815.

[7] T. M. Omoniyi, B. Abel, O. Omoebamije, Z. M. Onimisi, J. C. Matos, J. Tinoco, and T. Q. Minh, "The effect of data augmentation on performance of custom and pre-trained CNN models for crack detection," Applied Sciences, vol. 15, no. 22, Art. no. 12321, 2025. doi: 10.3390/app152212321.

[8] T. Babawarun, T. Pandelani, and H. M. Ngwangwa, "Investigation of the transferability of measured data for application of YOLOv8s in the identification of road defects: An SA-Indian case study," Sustainability, vol. 17, no. 23, Art. no. 10641, 2025. doi: 10.3390/su172310641.

[9] J. Wang, Z. Bao, W. Zeng, C. Qin, and J. Zhou, "Leakage-aware road damage detection based on GAM-YOLOv8," in Digitalization and Management Innovation V, IOS Press, 2026. doi: 10.3233/FAIA261142.

[10] S. K. Dwivedi, D. Arya, and Y. Sekimoto, "Scaling limits of federated learning for vision-based road damage detection across countries," Advanced Engineering Informatics, vol. 77, Art. no. 105307, online 2026 (issue dated Jan. 2027). doi: 10.1016/j.aei.2026.105307.

[11] S. Lim, D. Kim, H. Kim, J. Jeong, C. Choi, and H. Ahn, "Assessing the domain gap between public crack datasets and UAV imagery for deep learning-based crack segmentation," Applied Sciences, vol. 16, no. 14, Art. no. 6975, 2026. doi: 10.3390/app16146975.

[12] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2018, pp. 4510-4520.

[13] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in Proc. 36th Int. Conf. Machine Learning (ICML), 2019, pp. 6105-6114.

[14] D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, H. Omata, T. Kashiyama, and Y. Sekimoto, "Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022)," in Proc. IEEE Int. Conf. Big Data (Big Data), 2022, pp. 6378-6386.


## Contribution Table

**Table 6.** Contribution of each team member (rows to be confirmed and expanded by the team).

| Member | Registration ID | Contributions (to confirm/expand) |
| --- | --- | --- |
| Abbas (Group Leader; sole developer and committer) | F2024AI046 | Literature verification; dataset extraction, split and index; TensorFlow/Keras modules; training/evaluation/error analysis; Gradio demo; data sample; draft report/README/ZIP assembly (verified: sole author of all Git commits) |
| Abdul Rafey (Group member) | F2024AI047 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |
| Hamza Rehan (Group member) | F2024AI019 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |
| Muhammad Ahmad (Group member) | F2024AI009 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |

> **Repository and contribution note:** all Git commits in this repository are authored by Abbas (sole developer and committer); no teammate commits exist and none have been simulated. The team reports an instructor clarification that one member may perform the implementation and make the commits, so all four members are not required to contribute commits (user-reported approval; no written instructor evidence is held in this repository). Contribution rows for the other members record only verified repository evidence and must be confirmed by the team.
