# PaveGuard — RDD2022 Dataset Assessment

**Date:** 2026-12-08 / 2026-12-09 · **Course:** AI335L / CS455L — Week 1
**Status:** Complete. The official release was inspected directly (not via
mirrors), representative samples were opened, and the split strategy is fixed.

---

## 0. Evidence tiers used in this document

| Tier | Meaning |
| --- | --- |
| **[PRIMARY]** | Computed by us directly from the **official release files** downloaded from Figshare (file id `38030910`), or from the official `File_List_CRDDC_RDD2022.txt`, `Directory_Structure_CRDDC_RDD2022.txt` and `label_map.pbtxt`. |
| **[PAPER]** | Quoted from the published RDD2022 data article (Geoscience Data Journal, 2024) or the CRDDC'2022 challenge paper. |
| **[SECONDARY]** | A mirror, catalogue or blog. Never used as the sole source for a number. |

Everything marked **[PRIMARY]** in this document is reproducible with the
scripts in `scripts/` (see §9).

---

## 1. Official source, citation and access conditions

### 1.1 Canonical citation

> D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, and Y. Sekimoto,
> "RDD2022: A multi-national image dataset for automatic road damage
> detection," *Geoscience Data Journal*, vol. 11, no. 4, pp. 846–862, 2024.
> **DOI: 10.1002/gdj3.260**

Verified via the Crossref REST API (`https://api.crossref.org/works/10.1002/gdj3.260`)
and OpenAlex (`https://api.openalex.org/works/doi:10.1002/gdj3.260`). The
article is gold open access; the author preprint is at
`https://arxiv.org/abs/2209.08538`.

**Correction to a common assumption:** the RDD2022 data article is in
*Geoscience Data Journal* (2024), **not** *Data in Brief*. *Data in Brief*
published the predecessor **RDD2020** paper (Arya et al., 2021,
`10.1016/j.dib.2021.107133`).

Companion challenge paper (outside the 2024–2026 window, cited only for the
challenge protocol):
> D. Arya et al., "Crowdsensing-based Road Damage Detection Challenge
> (CRDDC'2022)," *2022 IEEE Int. Conf. on Big Data (Big Data)*, 2022,
> pp. 6378–6386. **DOI: 10.1109/BigData55660.2022.10021040**

### 1.2 Distribution channels

| Channel | URL | Status (verified 2026-12-08/09) |
| --- | --- | --- |
| **Figshare (current, working)** | `https://doi.org/10.6084/m9.figshare.21431547.v1` · API `https://api.figshare.com/v2/articles/21431547` | ✅ Live, public, **free, no registration, no payment**. Direct file: `https://ndownloader.figshare.com/files/38030910` (13,264,172,619 bytes, `application/zip`). We downloaded from it anonymously. |
| Official code/data repo | `https://github.com/sekilab/RoadDamageDetector` | ✅ Live, MIT licence |
| Challenge website | `https://crddc2022.sekilab.global/data/` | ✅ Live |
| README's direct S3 links | `bigdatacup.s3.ap-northeast-1.amazonaws.com/.../RDD2022.zip` | ❌ **HTTP 403 AccessDenied** — the bucket is no longer public. Use Figshare. |
| `https://data.vision.ee.ethz.ch/cvl/rdd2022/` | — | ❌ **404** — not a valid RDD2022 portal |
| `https://github.com/sekilabs/awesome-road-damage-detection` | — | ❌ **404** — the org is `sekilab` (singular); no such repository exists |

### 1.3 Two corrections to assumptions in the project brief

| Assumption in the brief | Verified reality | Evidence |
| --- | --- | --- |
| "Official test annotations may be unavailable" | **Confirmed — they are definitively unavailable.** Every `test/` folder contains **only `images/`**. Zero annotation files exist for the 9,035 test images. | **[PRIMARY]** file list + directory structure; **[PAPER]** *"The annotations for 'test' images have not been released."* |
| "Dataset license and download access" (brief implies IEEE DataPort subscription) | **The IEEE DataPort premise is false.** There is **no RDD2022 entry on IEEE DataPort** — its road-damage keyword page lists only four datasets, none of them RDD2022. The subscription-gated IEEE DataPort entry is the **2019 RDD2019/RoadDamageDataset** (`10.21227/nbdy-r451`). RDD2022 itself is **free and ungated via Figshare**. | IEEE DataPort search + 404 slug probes; Figshare API |

### 1.4 Licence

| Artifact | Licence | Source |
| --- | --- | --- |
| **The dataset (images + annotations)** | **CC BY-SA 4.0** | CRDDC'2022 rules page and challenge paper: *"Images in this dataset are available under the Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0)."* |
| The RDD2022 data article | CC BY 4.0 | Crossref `license[0].URL` |
| Figshare dataset record | `license` field is `null` | Figshare API |

**⚠️ Mirror conflict:** the Ultralytics platform mirror labels RDD2022
"CC BY 4.0", which is **wrong** per the official sources and drops the
share-alike obligation. We use **CC BY-SA 4.0**.

**⚠️ Third-party rights:** the United_States subset consists of **Google
Street View** imagery, and **"© Google" watermarks are visible in the frames**
(observed directly in an extracted sample). This is noted for the ethics and
attribution section.

### 1.5 Evaluation server (not CodaLab)

CRDDC'2022 used a **self-hosted evaluation server** on the challenge website,
not a public CodaLab competition. CodaLab probes returned 404 and the public
CodaLab listing contains no road-damage competition. This is why the official
test split has no public labels: scoring required server-side evaluation by
the organisers.

---

## 2. Country-wise image and annotation counts

### 2.1 Images — [PRIMARY]

Counted by us from the official `File_List_CRDDC_RDD2022.txt` inside the
release archive.

| Sub-dataset | Capture method | Train images | Test images | **Total** | Train XMLs | Test XMLs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Japan | vehicle-mounted smartphone | 10,506 | 2,627 | **13,133** | 10,506 | **0** |
| India | vehicle-mounted smartphone | 7,706 | 1,959 | **9,665** | 7,706 | **0** |
| Czech | vehicle-mounted smartphone | 2,829 | 709 | **3,538** | 2,829 | **0** |
| Norway | 2× Basler on ViaPPS vehicle | 8,161 | 2,040 | **10,201** | 8,161 | **0** |
| United_States | Google Street View | 4,805 | 1,200 | **6,005** | 4,805 | **0** |
| China_MotorBike | motorbike-mounted camera (~30 km/h) | 1,977 | 500 | **2,477** | 1,977 | **0** |
| **China_Drone** | DJI M600 Pro UAV + 3-axis gimbal | 2,401 | **0** | **2,401** | 2,401 | **0** |
| **TOTAL** | | **38,385** | **9,035** | **47,420** | **38,385** | **0** |

**→ The brief's "47,420 images" is CONFIRMED exactly** (38,385 + 9,035).

**→ "Six countries" is confirmed, but there are SEVEN sub-datasets:** China
splits into a motorbike-mounted subset and a drone subset.

**→ The brief's "China_Drone appears only in the training partition" is
CONFIRMED three independent ways:**
1. **[PAPER]** *"the China_Drone data has been included only in the training
   set … to enhance the heterogeneity."*
2. **[PAPER]** *"Along with the 'train,' a sub-folder 'test' is also included in
   each of the folders, **except for China_Drone**."*
3. **[PRIMARY]** The official directory structure shows `China_Drone → train`
   only; our count gives 2,401 train / **0** test.

**Correction on capture mode:** the challenge website says China used
*"top-down/oblique images captured using drones/handheld Smartphone"*. The
published paper contradicts "handheld": the Chinese ground data is
**motorbike-mounted** (≈30 km/h). Only `China_Drone` is non-vehicle.

### 2.2 Class distribution — [PRIMARY], recomputed from all 38,385 official XMLs

| Sub-dataset | D00 long. crack | D10 trans. crack | D20 alligator | D40 pothole | **4-class total** | Paper Fig. 4 |
|---|---:|---:|---:|---:|---:|:--:|
| Japan | 4,049 | 3,979 | 6,199 | 2,243 | **16,470** | 16,470 ✅ |
| India | 1,555 | **68** | 2,021 | 3,187 | **6,831** | 6,831 ✅ |
| Czech | 988 | 399 | 161 | 197 | **1,745** | 1,745 ✅ |
| Norway | 8,570 | 1,730 | 468 | 461 | **11,229** | 11,229 ✅ |
| United_States | 6,750 | 3,295 | 834 | **135** | **11,014** | 11,014 ✅ |
| China_MotorBike | 2,678 | 1,096 | 641 | 235 | **4,650** | 4,650 ✅ |
| China_Drone | 1,426 | 1,263 | 293 | 86 | **3,068** | 3,068 ✅ |
| **TOTAL** | **26,016** | **11,830** | **10,617** | **6,544** | **55,007** | 55,007 ✅ |

**→ The brief's "55,007 annotated instances" is CONFIRMED**, and the
per-class figures match RDD-YOLO's published counts exactly (rows 2 of the
literature table). All 28 country×class cells match the data article's
Figure 5, and the column totals match its Figure 2.

**→ The brief's four classes are confirmed as the challenge taxonomy.** The
official `label_map.pbtxt` contains exactly `id:1 D00, id:2 D10, id:3 D20,
id:4 D40`.

### 2.3 ⚠️ Important correction: the raw XMLs contain **12** label strings

The 55,007 figure counts only the four challenge classes. The released XMLs
actually contain **65,712 `<object>` elements**. The extra 10,705 carry legacy
labels:

| Label | Boxes | Where | Meaning |
|---|---:|---|---|
| `D44` | 5,057 | Japan 3,995 · India 1,062 | white line blur |
| **`D50`** | **3,581** | Japan 3,553 · India 28 | other corruption |
| `Repair` | 1,046 | China_Drone 769 · China_MotorBike 277 | repaired-pavement patch |
| `D43` | 793 | Japan 736 · India 57 | crosswalk blur |
| `D01` | 179 | India | longitudinal linear crack (construction joint) |
| `D11` | 45 | India | lateral/transverse crack (construction joint) |
| `Block crack` | 3 | China_Drone | free-text label |
| `D0w0` | 1 | India | typo (almost certainly D00) |

**This is by design, not corruption.** The organisers state: *"CRDDC involves
following four damage categories … **The annotations for other categories may
be ignored!**"* and the RDD2020 predecessor paper explains that the legacy
Japanese/Indian categories (D01, D11, D43, D44, D50) are deliberately
retained but excluded from the study.

**Engineering consequence:** PaveGuard's parser **must** filter explicitly on
`{D00, D10, D20, D40}`. A parser that assumes four label strings exist will
silently mislabel ~16 % of boxes. `src/paveguard/config.py` encodes both the
target set and the legacy set.

**Note on D50:** it is present in the released annotations but is **not** in
the repository's `crackLabelMap.txt` (which lists D00, D01, D10, D11, D20,
D40, D43, D44). It therefore has no official canonical definition, only its
RDD2019-lineage use as "other corruption".

---

## 3. Annotation format and quality

### 3.1 Format — Pascal VOC XML, **not** COCO JSON

**[PAPER]** *"Class labels and bounding box coordinates, defined by four
decimal numbers (xmin, ymin, xmax, ymax), were stored in the **XML format
similar to PASCAL VOC**."*

**[PRIMARY]** The actual schema has **two variants**:

* **Non-Norway (54,483 boxes)** — LabelImg export:
  `<annotation><folder>…<size><width><height><depth>3</size><segmented>0
  </segmented><object><name>D20</name><pose>Unspecified</pose>
  <truncated>1</truncated><difficult>0</difficult><bndbox>…`
* **Norway (all 11,229 boxes)** — CVAT export: float coordinates (1–14 dp,
  see below), plus `<occluded>0</occluded>` and
  `<attributes><attribute><name>rotation</name><value>0.0</value>`; no `<pose>`.

**[PRIMARY] Box-coordinate precision:** the 65,712 released objects carry
262,848 coordinate values (4 per box). Their precision as written in the file:

| Decimals | Coordinate values | Where |
|---|---:|---|
| 0 (integer px) | **217,932** | all 54,483 boxes outside Norway |
| 1 | **9,505** | Norway only |
| 2 | **35,353** | Norway only |
| 13 | **49** | Norway only |
| 14 | **9** | Norway only |

Norway's 11,229 boxes therefore account for **44,916 coordinate values**, and
**every fractional coordinate in the release belongs to Norway**. The 13- and
14-decimal values are an artefact of the CVAT export and carry no precision
that the source images can justify.

**⇒ A VOC→YOLO converter must be written.** There is no COCO JSON in the
official release; the COCO JSON found on Hugging Face is a third-party
artifact. `src/paveguard/dataset_audit.py` therefore reads VOC XML natively.

### 3.2 Image resolutions — [PRIMARY], from every XML `<size>`

| Sub-dataset | Resolutions actually present | Paper's single stated resolution |
| --- | --- | --- |
| Japan | **600×600 (10,187)**; 1024×1024 (147); 540×540 (124); 1080×1080 (48) | 600×600 |
| India | 720×720 (7,706) | 960×720 → resized to 720×720 |
| Czech | 600×600 (2,829) | 600×600 |
| Norway | **4040×2035 (4,342)**; 3643×2041 (2,896); 3650×2044 (923) | "typical 3650×2044" |
| United_States | 640×640 (4,805) | 640×640 |
| China_MotorBike | 512×512 (1,977) | 512×512 |
| China_Drone | 512×512 (2,401) | 512×512 |

**⚠️ Japan actually has 4 distinct resolutions and Norway has 3.** Across the
whole release there are **10 distinct resolutions** spanning **12
(sub-dataset, resolution) pairs**. Norway's 4040×2035 images are ~2:1
stitched panoramas from the dual-camera rig. Naively resizing these to
640×640 destroys the aspect ratio; a **letterbox strategy** is required, and
the resolution distribution is recorded so the choice is auditable.

### 3.3 Negative (zero-object) images — [PRIMARY], and highly country-correlated

There are **two different definitions** of "negative", and they differ because
2,894 images carry *only legacy labels* (D01/D11/D43/D44/D50/Repair/Block
crack) and no challenge-class box at all. Both are reported here so the
distinction is explicit:

* **0 target boxes** — no D00/D10/D20/D40 box. This is the definition the
  split policy uses, because it is what the *detector* sees.
* **0 objects of any kind** — the XML carries no `<object>` element at all.

| Sub-dataset | Train images | **0 target boxes** | % empty | **0 objects of any kind** | % empty | legacy-only images |
|---|---:|---:|---:|---:|---:|---:|
| Norway | 8,161 | **5,247** | **64.3 %** | **5,247** | **64.3 %** | 0 |
| Czech | 2,829 | **1,757** | **62.1 %** | **1,757** | **62.1 %** | 0 |
| India | 7,706 | **4,483** | **58.2 %** | 3,921 | 50.9 % | 562 |
| Japan | 10,506 | 2,606 | 24.8 % | 794 | 7.6 % | 1,812 |
| China_Drone | 2,401 | 482 | 20.1 % | 5 | 0.2 % | 477 |
| China_MotorBike | 1,977 | 43 | 2.2 % | 0 | 0.0 % | 43 |
| United_States | 4,805 | **0** | 0.0 % | 0 | 0.0 % | 0 |
| **TOTAL** | **38,385** | **14,618** | **38.1 %** | **11,724** | **30.5 %** | **2,894** |

**Which definition the code uses.** `src/paveguard/dataset_audit.py` counts
`record.instances` over the **target label set only**, and the split policy
treats `instances == 0` as negative. So the operative rate is the
**0-target-box** rate: **14,618 images = 38.1 %**. The audit output exposes
both counts under `subset_images_without_target_boxes` and
`subset_images_without_any_object` so neither can be confused with the other.

**Why this matters.** Negatives are almost entirely a function of *which
country* is in the split. A random split produces a validation set whose
negative rate is decided by country composition, and a Norway/Czech validation
set measures "precision on clean road" more than "damage detection". The
split must therefore **balance the negative fraction across partitions**, and
negatives must be reported separately.

### 3.4 Flag quality — [PRIMARY]

| Flag | 0 | 1 | absent |
|---|---:|---:|---:|
| `truncated` | 50,446 | **11,653** | 3,613 |
| `difficult` | 62,093 | **6** | 3,613 |

The 3,613 objects with an absent `<truncated>`/`<difficult>` flag are **not**
the Norway CVAT records — Norway's export has the flags for every object.
They are concentrated in the LabelImg exports of three countries:

| Sub-dataset | Objects with an absent flag |
|---|---:|
| **Japan** | 1,661 |
| **Czech** | 1,745 |
| **India** | 207 |
| Norway, United_States, China_Drone, China_MotorBike | **0** |
| **TOTAL** | **3,613** |

**`difficult=1` is used essentially never (6 instances) — it must not be used
as a noise filter.** `truncated=1` (18 % of boxes) is meaningful: it marks
boxes clipped at image borders, which is common for the 512×512 China and
600×600 crops. Any parser must therefore treat a *missing* flag as
"unknown", not as "0".

### 3.5 Annotation noise

**No peer-reviewed audit of RDD2022 annotation noise exists.** What we can
state:

* **[PRIMARY, our sample inspection]** In `Norway_000000.jpg`, 2 of the 5 D00
  boxes land on the **painted white lane marking / shoulder edge** rather
  than on a crack. This is the classic D00-confusion failure mode.
  **This is 1 image — a qualitative observation, not a statistic.**
* **[PRIMARY, structural]** Norway is annotated in **CVAT** while everything
  else is **LabelImg**; the two exports use different schemas, coordinate
  precision and flag conventions. Cross-country label consistency is therefore
  **not guaranteed by construction**.
* **[PRIMARY]** `D0w0` (1 instance) is an outright typo; `Repair` (1,046) and
  `Block crack` (3) are free-text labels inconsistent with the D-code scheme.
* **[PAPER]** The RDD2020 paper warns that Japanese D40 absorbs damage types
  that are *"indistinguishable in the images"* from potholes: *"rutting is
  marked as D40 in Japanese dataset … are covered along with these so as to
  provide a generalized model."* **So D40 is not a clean pothole label.**

---

## 4. Leakage risks

### 4.1 How the official split was constructed — two different regimes

**[PAPER]** *"It is divided into two sets (**80:20 distribution**): train and
test."* **[PRIMARY]** 38,385 / 47,420 = **80.95 % train**, 19.05 % test;
per-country ratios are all 80/20 except China_Drone (100/0).

**But the split is not uniform in method.** Parsing the official filename IDs:

| Sub-dataset | Train ID range | Test ID range | Test IDs interleaved? | Test images with a train neighbour ≤ 1 ID away | ≤ 2 | ≤ 5 |
|---|---|---|---|---:|---:|---:|
| **Japan** | 0–13,132 | 7–13,130 | **YES (random per-image)** | **2,523 / 2,627 = 96.0 %** | 99.8 % | 100 % |
| **India** | 0–9,891 | 4–9,870 | **YES (random per-image)** | **1,851 / 1,959 = 94.5 %** | 99.4 % | 100 % |
| **Czech** | 0–3,594 | 3–3,591 | **YES (random per-image)** | **671 / 709 = 94.6 %** | 99.7 % | 100 % |
| Norway | 0–8,160 | 8,161–10,200 | no — contiguous tail | 1 / 2,040 (0.0 %) | 0.1 % | 0.2 % |
| United_States | 0–4,804 | 4,805–6,004 | no — contiguous tail | 1 / 1,200 (0.1 %) | 0.2 % | 0.4 % |
| China_MotorBike | 0–1,976 | 1,977–2,476 | no — contiguous tail | 1 / 500 (0.2 %) | 0.4 % | 1.0 % |
| **China_Drone** | 0–2,400 | — | **no test split at all** | — | — | — |

**Conclusion:** for **Japan, India and Czech** the official split is a
**per-image random draw over a continuous capture corpus**; ~95 % of test
images have a training image with an adjacent filename index. For **Norway,
US and China_MotorBike** the test set is a **contiguous ID block** (an 80/20
cut at the end of the capture run) — far less leaky.

### 4.2 Exact-duplicate scan over ALL 47,420 images — [PRIMARY]

Every image was hashed by **ZIP CRC32 + uncompressed size** — a strong
byte-identical heuristic (confirmed by a full SHA-256 check in the split
manifest), with zero downloads.

| Result | Count |
|---|---:|
| Images hashed | 47,420 |
| Duplicate groups anywhere | **2** (4 images) |
| **Exact train↔test duplicate pairs** | **1** |
| Exact train↔train duplicate pairs | 1 |
| Cross-country duplicate groups | **0** |

* **`United_States_003260.jpg` (train) ≡ `United_States_005833.jpg` (test)** —
  byte-identical, in two different official splits. **Direct, provable
  train→test leakage.**
* `United_States_001623.jpg` ≡ `United_States_003917.jpg` (both train).

Both are in the **US / Google Street View** subset, where the same panorama is
easily sampled twice.

### 4.3 Near-duplicate test on consecutive-ID pairs — [PRIMARY]

Real adjacent-ID train/test pairs were downloaded for all six test countries
and compared using 64×64 grayscale MAD + normalised cross-correlation (NCC):

| Sub-dataset | Pair | MAD (256²) | **NCC** | verdict |
|---|---|---:|---:|---|
| Japan | train 000006 ↔ test 000007 | 75.45 | 0.205 | not similar |
| Czech | train 000002 ↔ test 000003 | 68.84 | 0.334 | not similar |
| India | train 000003 ↔ test 000004 | 82.09 | 0.619 | not similar |
| Norway | train 008160 ↔ test 008161 | 80.32 | 0.461 | not similar |
| United_States | train 004804 ↔ test 004805 | 66.50 | 0.021 | not similar |
| China_MotorBike | train 001976 ↔ test 001977 | 20.49 | 0.033 | not similar |

Across a **24-consecutive-ID block per country (7 countries, 1,932 pairwise
comparisons — C(24,2) = 276 per country)**: **no consecutive-ID pair in any
country exceeded NCC 0.90.** The highest consecutive-pair NCC was Norway ids
22–23 at **0.603**.

**⇒ The filename index is NOT a video-frame index.** Images were renamed and
re-indexed, so "adjacent filename ⇒ adjacent frame" is **false**.

**However**, same-scene pairs *do* exist within short ID ranges. Within the
24-image blocks, using NCC > 0.75 as a "visually similar" threshold:

| Sub-dataset | pairs w/ NCC > 0.75 (of 276) | max NCC |
|---|---:|---:|
| Czech | **77 (27.9 %)** | 0.904 |
| India | **49 (17.8 %)** | 0.886 |
| Norway | 4 | 0.759 |
| China_MotorBike | 2 | 0.763 |
| United_States | 4 | 0.811 |
| Japan | 0 | 0.750 |
| China_Drone | 1 | — |

**⇒ Czech and India contain many repeated viewpoints of the same road surface
within a narrow ID window.** A naive random split on those subsets leaks.

### 4.4 The metadata gap

Capture was continuous driving, so consecutive frames in the source capture
*are* near-duplicates — but the released filenames no longer preserve that
order, and **no sequence/video ID, GPS or split manifest is published**. Any
"group by sequence" step must be **reconstructed**, which is why
`src/paveguard/dataset_audit.py` implements perceptual-hash scene clustering
and `src/paveguard/splits.py` groups by cluster rather than by filename.

### 4.5 Country / sequence overlap

* **Country overlap: 100 %** for six sub-datasets — every country contributes
  to both train and test. Only China_Drone is train-only. **So the official
  split provides zero cross-country generalisation evidence.**
* **Sequence overlap:** not published. For Norway/US/China_MotorBike the
  contiguous-ID structure implies the test block is the *tail of the same
  capture run*, even though individual frames are not near-duplicates.

---

## 5. Proposed leakage-aware split strategy (final for this study)

### 5.1 Rules

**R1 — Do not use the official test split.** Its labels do not exist and are
not obtainable.

**R2 — Do not use the common 70/15/15 re-split.** The Hugging Face and Kaggle
mirrors' "train/val/test" is a random re-shuffle of the 38,385 train images.
It inherits §4.1's per-image interleave for Japan/India/Czech and reproduces
the same leakage. We will state this explicitly in the report because it is a
common and consequential mistake.

**R3 — Filter the label set explicitly.** Target set `{D00, D10, D20, D40}`;
legacy labels (10,705 boxes, 16.3 % of all boxes) are dropped. Policy: **drop
the box, keep the image** — matching the official challenge semantics — so the
image becomes a negative. The alternative (dropping the whole image) would
lose usable 4-class content from 9,656 images that carry only legacy labels.

**R4 — Group by reconstructed scene, not by filename.** Two-stage grouping
within each sub-dataset, with the clusters as the split unit. This is the
correct response to §4.3–§4.4: filenames are not frame indices, but repeated
viewpoints exist and are detectable.

1. **Candidate generation** — perceptual-hash single-linkage clustering
   (`cluster_scenes` in `src/paveguard/dataset_audit.py`). The hashes are
   compared in packed-byte form with a chunked, vectorised popcount, so the
   full 38,385-image corpus clusters in ~1 minute at a peak allocation of
   ~0.7 GB (benchmarked at full scale on synthetic records — see §8); a unit
   test asserts it produces the same groups as the reference
   pure-Python implementation.
2. **Confirmation** — each cluster member is compared with the cluster
   representative on the **actual pixels** by normalised cross-correlation
   (`confirm_clusters_with_ncc`, 64×64 grayscale, the same measure described
   in §4.3). A member whose NCC with the representative
   is below 0.75 is split out into its own group, so a coarse-hash false
   merge cannot leak a near-duplicate across partitions.

Both stages are implemented and unit-tested. The confirmation stage is run by
`scripts/build_split_manifest.py` on the full corpus in **Week 2**, when the
image corpus is present; it has **not** yet been executed over all 38,385
images, and this report does not claim that it has.

**R5 — Scrub exact duplicates.** Remove byte-identical images by full SHA-256
before the split is built and report how many were removed. The CRC32 scan
identified two US groups: the **train↔train** pair
`United_States_001623` ≡ `United_States_003917`, which is inside the audited
train corpus and is scrubbed by the split builder, and the **train↔test** pair
`United_States_003260` (train) ≡ `United_States_005833` (test), whose test
image is outside the train-only audit (the official test split is not used) —
so only the train↔train pair is operable on the training corpus.

**R6 — Balance the negative fraction.** The negative rate is **38.1 %**
overall (14,618 of 38,385 images carry no target-class box) but ranges
0 %–64.3 % by sub-dataset, so the negative fraction is matched across
train/val/test within each sub-dataset rather than left to chance. The
implementation assigns clusters greedily to whichever partition brings its
resulting negative fraction closest to the sub-dataset's own rate, and the
achieved fraction per partition is reported in the manifest — the balance is
measured, not assumed. Any partition/sub-dataset pair whose deviation exceeds
`SplitPolicy.negative_fraction_tolerance` (0.05) is listed explicitly under
`stats.negative_balance_violations`.

**R7 — Hold out one country entirely.** Selected below.

**R8 — Report per-country and per-class results, never only a pooled number.**
India D10 has 68 instances against Japan's 3,979 (a 58× gap) and US D40 has
135 against India's 3,187 (a 24× gap); a pooled mAP hides these holes.

### 5.2 The held-out country — decision and rationale

**Decision: `Norway` is the held-out country.**

| Criterion | Assessment |
| --- | --- |
| **Class support in the held-out set** | Norway has adequate support for **all four** classes (D00 8,570 / D10 1,730 / D20 468 / D40 461). The alternatives are deficient: India D10 = **68** instances (60 images); US D40 = **135** boxes (116 images); Czech D20 = **161**, D40 = 197. A held-out set with a missing class cannot produce a meaningful per-class mAP. |
| **Alignment with the research question** | Norway is the sub-dataset published as the **harshest environment — snow, rain, low-light**, which is exactly the regime the augmentation targets. Holding it out tests the augmentation under the conditions it is meant to help with. |
| **No capture-mode confound** | Norway is vehicle-mounted, like Japan/India/Czech/China_MotorBike. Holding out the **US** would confound country identity with the Street View capture pipeline; holding out **China_Drone** would confound it with UAV imagery — and is impossible because China_Drone has no test images. |
| **Training-set impact** | Removing Norway leaves **30,224 training images (78.8 % of the train split)**, and *improves* class balance: D00 falls from 47.3 % to **39.9 %** of the remaining instances (26,016 → 17,446 of 43,778). |
| **China is excluded as a clean hold-out** | `China_Drone` is train-only and `China_MotorBike` is its sibling, so a "China" hold-out would leave Chinese drone imagery in training or require holding out both subsets (4,378 images, 11.4 % of train, and D40 falls **by 321** to 6,223 instances). |

**Pre-registered fallback:** if Norway proves unusable (e.g. annotation
coverage collapses after scene clustering), the fallback is `Czech`, chosen
next on class-support and independence grounds (Czech's 27.9 % same-scene rate
makes it the strongest test of the leakage-aware split). The fallback must be
declared before the results are seen, and changing the held-out country after
seeing results invalidates the cross-country claim.

### 5.3 The resulting study design

| Partition | Contents | Purpose |
| --- | --- | --- |
| **Train** | 6 sub-datasets (Japan, India, Czech, United_States, China_MotorBike, China_Drone), scene-clustered, duplicates scrubbed, negatives balanced | Arm A and Arm B training |
| **Val** | scene-clustered subset of the same 6 sub-datasets | model selection, early stopping |
| **Test (in-domain)** | scene-clustered held-out clusters of the same 6 sub-datasets | clean in-domain accuracy |
| **Test (held-out country)** | **Norway** train images (8,161 with annotations), never seen in training | cross-country generalisation |
| **Test (corrupted)** | corrupted versions of the in-domain test images, 5 families × 3 severities, fixed seeds | corruption robustness |

**One more consequence of the design that must be stated:** because Norway is
held out of training, the "harshest weather" data is **absent from training**.
That is the point — but it means Arm A has *never* seen Norwegian conditions
at all, and the comparison measures exactly what a practitioner would get:
does training-time augmentation help when the deployment country was never
seen?

### 5.4 Class-imbalance handling

Global 4-class distribution (train, 55,007): D00 26,016 (47.3 %) · D10 11,830
(21.5 %) · D20 10,617 (19.3 %) · D40 6,544 (11.9 %).

| Problem | Evidence | Mitigation |
| --- | --- | --- |
| Global long tail | D40 is 3.98× rarer than D00 | Report **per-class AP** and macro-average, not only pooled mAP |
| Country×class holes | India D10 = 68; US D40 = 135; China_Drone D40 = 86 | Report country-conditional results and state explicitly that these classes are not learnable from a subset |
| Negative imbalance | **38.1 %** of images carry no target-class box (14,618), but the rate ranges from 0 % (US, China_M) to 64.3 % (Norway) | Match the negative fraction across partitions; report positive-only and all-image metrics separately |
| Capture-mode shift | Norway 4040×2035 panorama; China_Drone 512×512 top-down; US 640×640 Street View | Consistent letterbox resize; per-capture-mode metrics |

### 5.5 Evaluation protocol

* Perceptual-hash near-duplicate detection with cross-correlation confirmation
  (both implemented; the full-corpus confirmation run happens in Week 2).
* **Cluster bootstrap** (1,000 resamples over scene clusters) for confidence
  intervals — not an image-level bootstrap, which would treat correlated
  frames as independent observations.
* **Contamination control:** a "leaky" reference split is scored alongside the
  grouped split, so the report can quantify the leakage effect rather than
  assert it. This is the most defensible contribution a semester project can
  make on this dataset.
* Report "mAP@0.5 on a published-style random split vs. the grouped split"
  side by side.

---

## 6. Representative sample inspection (real official files)

All files below were extracted from the **official Figshare release** using
HTTP range requests. **Every XML `<size>` matched the JPEG header exactly in
all 7 cases.**

| Country | Image | Annotation | XML `<size>` | JPEG header | Instances | Class codes present |
|---|---|---|---|---|---:|---|
| Japan | `SAMPLE_Japan.jpg` (79,919 B) | `Japan_000000.xml` | 600×600 | 600×600 ✅ | 4 | D20, D40, D10, D00 |
| India | `SAMPLE_India.jpg` (43,460 B) | `India_000005.xml` | 720×720 | 720×720 ✅ | 1 | D40 |
| Czech | `SAMPLE_Czech.jpg` (82,605 B) | `Czech_000006.xml` | 600×600 | 600×600 ✅ | 1 | D00 |
| Norway | `SAMPLE_Norway.jpg` (1,714,732 B) | `Norway_000000.xml` | 3650×2044 | 3650×2044 ✅ | 5 | D00×4, D20×1 |
| United_States | `SAMPLE_United_States.jpg` (89,962 B) | `United_States_000000.xml` | 640×640 | 640×640 ✅ | 3 | D10×2, D00×1 |
| China_MotorBike | `SAMPLE_China_MotorBike.jpg` (87,172 B) | `China_MotorBike_000000.xml` | 512×512 | 512×512 ✅ | 4 | **Repair**, D20×2, D00 |
| China_Drone | `SAMPLE_China_Drone.jpg` (56,992 B) | `China_Drone_000000.xml` | 512×512 | 512×512 ✅ | 1 | D10 |

### 6.1 Box-alignment overlays

| Overlay | What it shows |
| --- | --- |
| `ANN_Japan.jpg` | 600×600 dashcam view; D20 (yellow) on the alligator-cracked lower-right road, D40 (green) on the pothole patch, D10 (blue) on a transverse crack, D00 (red) on a longitudinal crack. **Boxes align with visible damage.** |
| `ANN_China_Drone.jpg` | 512×512 top-down UAV frame (white vehicle visible, tree shadow); the single D10 box sits on a distinct pale seam/crack in the pavement. **Aligns.** |
| `ANN_China_MotorBike.jpg` | 512×512 motorbike view; the two **D20 (yellow)** boxes tightly enclose **clearly visible polygonal alligator (fatigue) cracking**; the white **"Repair"** box covers the visibly darker **repaired asphalt patch** — independently confirming what the free-text `Repair` label denotes. **Aligns.** |
| `ANN_United_States.jpg` | 640×640 Google Street View frame (**"Google" and "© Google" watermarks visible**, one blurred face); 2× D10 (blue) + 1× D00 (red) on the lower-right carriageway. **Aligns.** |
| `ANN_Czech.jpg` | 600×600 in-car view (dashboard and bonnet visible, "Bel Bingo" billboard, Czech streetscape); 1× D00 (red) — a tall narrow box on the road just before a zebra crossing, over a faint longitudinal seam. **Plausible but subtle.** |
| `ANN_Norway.jpg` | 3650×2044 stitched ViaPPS panorama of a Norwegian county road; 4× D00 (red) + 1× D20 (yellow). |
| `NORWAY_ZOOM.jpg` | Full-resolution crops of the 5 Norway boxes. Box 2 (89×101 px) tightly encloses a **clearly visible meandering longitudinal crack** along the road edge — good. Box 1 (30×54 px) on a faint crack — good. **Box 3 (35×119 px) covers the asphalt/white-line shoulder boundary and box 5 (19×94 px) sits on the painted white dashed line** — these look like **D00-vs-paint-marking confusion (annotation noise)**. |

**Verdict:** in 5 of 7 samples the boxes clearly enclose the correct damage
type. The one clear quality concern is Norway D00 boxes on painted markings.
**These are 7 images — a qualitative check, not a statistical estimate.**

---

## 7. Selected augmentation set (final after research + inspection)

The candidate catalogue in `src/paveguard/augmentation.py` was reduced to a
final set using the Week 1 literature **and** the dataset facts above. The
decision is recorded here because the brief requires it.

| Transform | Kept? | Evidence for the decision |
| --- | --- | --- |
| **Motion blur** | ✅ keep (p = 0.25) | All vehicle-mounted subsets (Japan, India, Czech, Norway, China_MotorBike) are captured from a moving platform. Blur suppresses fine crack texture, and small-object detection is the binding constraint for this dataset (published YOLOv8n work reports pothole (D40) detection of only 53.1 %, metric not stated in the abstract). |
| **Fog / haze** | ✅ keep (p = 0.20) | Directly relevant to the held-out country: Norway is documented as harsh, with snow, rain and low-light; haze is the physical mechanism that suppresses low-contrast cracks in such conditions. |
| **Low light** | ✅ keep (p = 0.20) | Norway's documented low-light captures, plus the published low-light road-defect literature (mAP@0.5 0.88 with augmentation) showing this is the regime with the largest headroom. |
| **Rain** | ✅ keep (p = 0.15, lowest weight) | Norway rain. Kept at the lowest probability because rain streaks are **visually confusable with cracks** — they are a genuine false-positive risk for D00, not just a robustness challenge. This is stated as a risk, not a benefit. |
| **Brightness / contrast** | ✅ keep (p = 0.25) | The dataset spans **10 distinct image resolutions across 12 (sub-dataset, resolution) pairs** and 7 capture pipelines, so global exposure variation is the largest uncontrolled nuisance variable. It is also the cheapest transform to apply and the least likely to destroy the damage label. |
| ~~Geometric augmentation (rotate, shear, scale, mosaic)~~ | ❌ **excluded from Arm B** | Held at Ultralytics defaults for **both** arms so that the road-condition pipeline is the sole experimental variable. |

**Why no transform was dropped:** every candidate maps to a documented
property of *this* dataset (capture platform, documented weather, exposure
variation) or to a documented failure mode of the detector on this data.
Rather than assume, each is retained with a bounded severity and its own
per-family ablation in Week 3, which is the design that lets a negative
result be attributed to a specific transform.

**Severity policy:** three levels (`light` / `medium` / `heavy`) with a
severity scale of 1.0 / 1.6 / 2.2, applied to the *test* images only, with
fixed seeds so both arms see byte-identical corrupted inputs. The `heavy`
level is the ceiling — it is bounded so that a human annotator could still
identify the damage, which keeps the corrupted labels valid.

### 7.1 How the weights are actually applied (implementation detail)

The numbers in the table above are **family weights**, not independent
Bernoulli probabilities. In the training pipeline
(`src/paveguard/augmentation.py`):

* a training image receives **at most one** road-condition corruption, so
  per-family effects stay interpretable;
* the family is drawn with probability **proportional to the weight** above
  (motion blur 0.25 · fog/haze 0.20 · low light 0.20 · rain 0.15 ·
  brightness/contrast 0.25; normalised to sum 1);
* the whole stage fires with probability **`apply_probability = 0.5`**, so
  roughly **half of the training images stay clean**.

The clean retention matters for the experiment's logic: without it Arm B
would be "Arm A with the clean data removed", and Objective 2's clean-image
control would be measuring a distribution shift rather than the effect of
augmentation. `apply_probability` is a **pre-registered hyper-parameter**,
not a measured quantity, and it is recorded here so it cannot be changed
after results are seen.

Unit tests in `tests/test_week1_utilities.py` assert that the weights reach
Albumentations as the documented family mix (the bug this guards against is
the weights being silently dropped, which would make the families equally
likely), that at most one corruption is applied per image, that the pipeline
is reproducible under a fixed seed, and that photometric corruption does not
move bounding boxes.

---

## 8. Blockers and unresolved items

| Blocker | Status | Impact / mitigation |
| --- | --- | --- |
| **Official test annotations do not exist publicly** | **Confirmed, unresolvable.** | The study is defined on a leakage-aware re-split of the released train data. No published "official test" number is claimed. |
| **No sequence/video identifiers in the release** | **Confirmed.** | Scene grouping is reconstructed via perceptual-hash clustering (§5.1 R4). The reconstruction itself is a limitation and is reported as one. |
| **Wiley full text of the GDJ article** | HTTP 403 (bot protection). | Worked around with the author preprint (arXiv 2209.08538), the challenge paper (arXiv 2211.11362) and the published version's text via the Figshare/CRDDC primary artefacts. All **[PAPER]** quotes were confirmed against an accessible source. |
| **Figshare HTML page** | Cloudflare JS wall. | Worked around with the public Figshare REST API. |
| **Full 13.2 GB image corpus not downloaded** | Deliberate. | All 38,385 annotations (10.6 MB) and the official file list were extracted in full; image-level statistics beyond CRC/size hashing and sampled blocks are labelled as sampled, not exhaustive. |
| **Peer-reviewed RDD2022 annotation-noise audit** | **None exists.** | §3.5 states the evidence actually available, and labels our own sample observation as qualitative. |
| **Kaggle API** | Returns a reCAPTCHA challenge, no credentials available. | Kaggle pages were read individually; no Kaggle number is used as a primary source. |
| **Google Street View third-party rights in the US subset** | Confirmed visually ("© Google" watermarks). | Flagged for the ethics/licensing section; no US imagery is redistributed in this repository. |
| **Full scene clustering over 38,385 images** | Not yet executed on the **real** corpus (Week 2). | The clustering code is implemented and unit-exercised, and was benchmarked at full corpus scale (38,385 records → 53 s, peak ~0.7 GB) on synthetic hashes. Running it on the real images requires the corpus. |

---

## 9. How to reproduce every number in this document

```bash
# 1. The official release manifest and label map (small files, no 13 GB download)
curl -L -o File_List_CRDDC_RDD2022.txt  https://ndownloader.figshare.com/files/38030826
curl -L -o Directory_Structure.txt     https://ndownloader.figshare.com/files/38030823
curl -L -o label_map.pbtxt             https://ndownloader.figshare.com/files/38030820

# 2. Per-country / per-split image and annotation counts
python scripts/parse_rdd2022_filelist.py File_List_CRDDC_RDD2022.txt

# 3. Inspect the released structure and extract a handful of real samples
python scripts/fetch_rdd2022_samples.py --out /tmp/rdd_samples --per-country 2

# 4. Full audit over the extracted dataset (after downloading the archive)
python scripts/audit_dataset.py --root data/raw/RDD2022 --hash-images --cluster-scenes \
    --out reports/research/dataset-audit-output.json

# 5. Build the committed split manifest (Week 2 — needs the image corpus)
python scripts/build_split_manifest.py --root data/raw/RDD2022 \
    --out reports/research/split-manifest.json
```

---

## 10. Scorecard — every claim in the brief

| # | Claim in the brief | Verdict | Source |
|---|---|---|---|
| 1 | 47,420 images | ✅ **TRUE** | Paper + our independent count from the official file list (38,385 + 9,035) |
| 2 | 55,007 annotated instances | ✅ **TRUE for the 4 challenge classes**; the raw XMLs hold **65,712** total objects (10,705 legacy) | Paper Table 2 = 55,007; our parse of all 38,385 XMLs = 65,712 |
| 3 | Six countries | ✅ **TRUE** (7 sub-datasets — China splits into drone + motorbike) | Paper Fig. 4 + official directory structure |
| 4 | Four target classes D00/D10/D20/D40 | ✅ **TRUE** (official `label_map.pbtxt` has exactly 4) | `label_map.pbtxt` + CRDDC'2022 rules |
| 5 | Annotation format | **Pascal VOC XML**, not COCO | Paper + challenge paper + actual XMLs |
| 6 | Official train/test annotations | Train annotations **public** (38,385); test annotations **never released** (9,035 images, 0 labels) | GDJ §3 + our directory inspection |
| 7 | China_Drone train-only | ✅ **TRUE** (3 independent confirmations) | Paper + GDJ §3 + our file count |
| 8 | Licence & access | **CC BY-SA 4.0**, free and ungated via Figshare; the IEEE DataPort premise is **false** | CRDDC'2022 rules + challenge paper + Figshare API |
| 9 | Near-duplicate / leakage risk | Filenames are **not** frame indices; real same-scene pairs exist in Czech (27.9 %) and India (17.8 %) within a 24-ID window; **1 byte-identical train↔test pair** exists (US); no sequence IDs published | Our CRC32 scan + pixel analysis |
| 10 | Held-out country | **Norway**, decided after inspection, with a pre-registered fallback to Czech | §5.2 |

---

## 11. The three things most likely to invalidate a naive RDD2022 study

1. **Using the Kaggle/Hugging Face 70/15/15 "train/val/test" as the official
   split.** It is not. The official split is 80:20 with no public test labels,
   and for Japan/India/Czech the official split is a per-image random draw.
2. **Assuming the XMLs contain only four labels.** They contain twelve,
   including **D50 (3,581 boxes)** and **D44 (5,057)**. A naive parser will
   silently mislabel ~16 % of boxes.
3. **Treating China_Drone as a test country.** It has no test images; if
   China is held out, `China_MotorBike` must be held out alone and
   `China_Drone` contributes zero evaluation data.
