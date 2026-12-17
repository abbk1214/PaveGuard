# RDD2022 — data directory

**The dataset is NOT in this repository.** No images, no annotations and no
archives are committed. This directory contains only the instructions and the
helper script needed to obtain the data.

`data/raw/`, `data/interim/` and `data/processed/` are all excluded by
`.gitignore`.

---

## 1. What the dataset is

| Item | Value |
| --- | --- |
| Name | **RDD2022** — Road Damage Detection 2022 |
| Canonical citation | D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal and Y. Sekimoto, "RDD2022: A multi-national image dataset for automatic road damage detection," *Geoscience Data Journal*, vol. 11, no. 4, pp. 846–862, 2024. DOI: [10.1002/gdj3.260](https://doi.org/10.1002/gdj3.260) |
| Release | Figshare, DOI [10.6084/m9.figshare.21431547.v1](https://doi.org/10.6084/m9.figshare.21431547.v1) |
| Direct archive | `https://ndownloader.figshare.com/files/38030910` (13,264,172,619 bytes, ZIP) |
| Licence | **CC BY-SA 4.0** (images and annotations) |
| Access | **Free and ungated** — no registration, no payment |
| Size | 47,420 images (38,385 train + 9,035 test) |
| Labels | 55,007 instances in the four challenge classes; **Pascal VOC XML** |
| Classes | `D00` longitudinal crack · `D10` transverse crack · `D20` alligator crack · `D40` pothole |

> **Correction to a common assumption:** the dataset is *not* behind an IEEE
> DataPort subscription — there is no RDD2022 entry on IEEE DataPort. The
> subscription-gated entry is the 2019 **RDD2019** dataset. The RDD2022
> S3 links listed in the release README now return **HTTP 403**; use Figshare.

## 2. How to obtain it

```bash
# One-off: fetch the 13.26 GB archive into data/raw/
python data/download_rdd2022.py --download --out data/raw

# Extract the archive AND the seven nested per-country ZIPs it contains
python data/download_rdd2022.py --extract --out data/raw

# Or download it directly:
curl -L -o data/raw/RDD2022.zip https://ndownloader.figshare.com/files/38030910
unzip -q data/raw/RDD2022.zip -d data/raw/
for z in data/raw/RDD2022/*.zip; do unzip -q "$z" -d data/raw/RDD2022/; done
```

> ⚠️ **Two unzip steps are required.** The release is a single 13.26 GB ZIP
> whose **outer archive contains seven nested per-country ZIPs**:
>
> ```
> RDD2022/China_Drone.zip
> RDD2022/China_MotorBike.zip
> RDD2022/Czech.zip
> RDD2022/India.zip
> RDD2022/Japan.zip
> RDD2022/Norway.zip
> RDD2022/United_States.zip
> ```
>
> Unzipping the outer archive once is **not** enough — no image or annotation
> is visible until the nested archives are unpacked too:
>
> ```bash
> for z in data/raw/RDD2022/*.zip; do unzip -q "$z" -d data/raw/RDD2022/; done
> ```

Then verify that the extracted layout is what the code expects:

```bash
python data/download_rdd2022.py --verify --root data/raw/RDD2022
```

> The outer archive is **ZIP64** (> 4 GB) and so is `RDD2022/Norway.zip`
> (10.61 GB). Standard `unzip` handles both; tools that do not support
> ZIP64 will fail on them.

## 3. Expected directory layout

The official release is organised as:

```
RDD2022/
├── <Subset>/
│   ├── train/
│   │   ├── images/        # <Subset>_NNNNNN.jpg
│   │   └── annotations/
│   │       └── xmls/      # <Subset>_NNNNNN.xml
│   └── test/
│       ├── images/        # <Subset>_NNNNNN.jpg
│       └── annotations/   # <- contains NO xmls; test labels were never released
```

The seven sub-datasets are `China_Drone`, `China_MotorBike`, `Czech`, `India`,
`Japan`, `Norway`, `United_States`.

`China_Drone` has **no test folder** — its 2,401 images are train-only.

## 4. Annotation format

**Pascal VOC XML**, not COCO JSON. The COCO JSON found on Hugging Face and
Kaggle is a third-party conversion, not part of the official release.

```xml
<annotation>
  <size><width>600</width><height>600</height><depth>3</depth></size>
  <object>
    <name>D20</name>
    <truncated>1</truncated>
    <difficult>0</difficult>
    <bndbox><xmin>10</xmin><ymin>20</ymin><xmax>100</xmax><ymax>120</ymax></bndbox>
  </object>
</annotation>
```

Two exporter variants exist: **LabelImg** (54,483 boxes, integer coordinates)
for every sub-dataset except Norway, and **CVAT** (11,229 boxes, float
coordinates — 1, 2, 13 or 14 decimal places — plus extra `occluded` /
`rotation` attributes) for Norway. **Every fractional coordinate in the
release belongs to Norway.**

> **Important:** the released XMLs contain **12 label strings**, not 4. The
> eight legacy labels (`D44` 5,057 · `D50` 3,581 · `Repair` 1,046 · `D43` 793
> · `D01` 179 · `D11` 45 · `Block crack` 3 · `D0w0` 1) account for 10,705
> boxes — 16.3 % of all objects. PaveGuard filters explicitly on
> `{D00, D10, D20, D40}`; a parser that assumes four labels exist silently
> mislabels ~16 % of the boxes. See `src/paveguard/config.py`.

## 5. What PaveGuard does with the data

1. **Audit** — per-country and per-class counts, resolution distribution,
   negative rate, duplicate and near-duplicate detection
   (`scripts/audit_dataset.py`). Note the two negative definitions the audit
   reports separately: **14,618 images (38.1 %)** carry no *target-class*
   box, while **11,724 (30.5 %)** carry no object of any kind. The split
   policy uses the first.
2. **Split** — the official test split is unusable (no labels), so a
   leakage-aware re-split of the released train images is built:
   scene-cluster grouped (perceptual hash, confirmed by pixel-level NCC),
   exact duplicates scrubbed, negative fraction balanced per sub-dataset, and
   **Czech Republic held out entirely** as the cross-country test set
   (`scripts/build_split_manifest.py`, `scripts/build_classification_index.py`).
   The final split uses the five downloaded subsets (China_MotorBike,
   China_Drone, United_States, India, Czech); Japan and Norway were not
   downloaded. Results: train 11,820 · validation 2,534 · test 2,534 ·
   held-out Czech 2,829 (19,717 images after one duplicate scrub).
3. **Classify** — TensorFlow/Keras Sequential image-level multi-label
   classification (`src/paveguard/classification/`) compares Custom CNN,
   MobileNetV2 and EfficientNetB0; see the top-level `README.md` for commands,
   metrics and the honest held-out-country shortfall.
4. **Sample** — `data/samples/classification/` contains five committed
   CC BY-SA 4.0 images with XML annotations (one negative, one per class) for
   smoke tests and notebooks (`scripts/make_data_sample.py`).

Full evidence for every number above: [`../reports/research/dataset-assessment.md`](../reports/research/dataset-assessment.md). The committed split and per-image assignments are in [`../reports/research/split-manifest.json`](../reports/research/split-manifest.json) and [`../reports/experiments/classification-index.json`](../reports/experiments/classification-index.json).

## 6. Third-party rights

The `United_States` sub-dataset consists of **Google Street View** imagery and
the frames carry visible **"© Google"** watermarks. No United_States imagery
is redistributed in this repository. The dataset as a whole is redistributed
under **CC BY-SA 4.0**, which requires attribution **and** share-alike.
