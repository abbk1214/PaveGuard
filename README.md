# PaveGuard — TensorFlow/Keras Road-Damage Classification on RDD2022

**Course:** AI335L Semester Project (Fall 2026) · **Also used for:** AI335 Complex Computing Problem (CCP)
**Project:** PaveGuard — image-level multi-label classification of road damage in RDD2022 photographs using **TensorFlow/Keras Sequential**.
**Status:** local student repository; **nothing has been pushed or deployed**. Report PDFs are **DRAFTs** that students must review, verify and rewrite before submission.

> **Important scope statement.** PaveGuard's compliant implementation is an **image-level classifier**: it reports *which* of four supported RDD2022 damage classes appear in a photograph (D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole) and independent confidence scores. An all-zero output means none of the four classes was flagged above its threshold — it does **not** mean the road is clean, undamaged or safe. The classifier does **not** draw bounding boxes, localise defects, measure severity or repair cost, or determine whether a road is safe. Earlier Week 1 YOLOv8n/PyTorch utilities (`src/paveguard/dataset_audit.py`, `splits.py`, `augmentation.py`) are preserved but are **not** the TensorFlow/Keras Sequential deliverable and are never presented as compliant.

---

## 0. Product MVP — Road Damage Monitoring and Geospatial Reporting (2026-12)

Beyond the course deliverables, this repository now contains a working **product MVP**: the frozen Baseline V1 classifier wrapped in a field workflow — **image upload → model choice → GPS-tagged observation → local database → interactive map → filtered reports → CSV/GeoJSON export** — plus a separately versioned improved classifier (V2) and an independent Ultralytics YOLO object detector. It is a local-first client demo; nothing is deployed and no data leaves the machine.

### Features (five tabs)

| Tab | What it does |
| --- | --- |
| **1 · Dashboard** | Live counts from the local SQLite store: totals, GPS coverage, class distribution, verification status, newest observations and a map preview. An empty store shows an honest empty state, never zeros that look like data |
| **2 · AI Analysis** | Pick an **Analysis model** (Baseline V1 · V2 · YOLO11 detector) → upload or gallery sample → progress → results. Classifiers show the four probability bars against validation-tuned thresholds, ground truth and measured inference time; the detector shows the **annotated image with boxes, a detections table (class, confidence, box) and its operating point**. Panels that do not apply to the selected model say so explicitly |
| **3 · Field log** | Upload a road photograph → run the selected classifier → **manual lat/lon** or **Use device location** (`navigator.geolocation`) → timestamp (validated) + notes + verification status → **Save observation** to SQLite |
| **4 · Video** | Upload a clip, sample frames at a chosen interval (identical frames suppressed), classify each with live progress, then save every unique frame as its own observation using this tab's **own** coordinates/time inputs |
| **5 · Map & reports** | Real saved coordinates on an OpenStreetMap/Leaflet map (honest text fallback offline), **category/date/free-text search filters**, report list → detail with the stored evidence image, probabilities vs frozen thresholds, coordinates, model version and notes, verification-status updates, and **CSV / GeoJSON export** (two-click Gradio download flow) |

**Data honesty rules:** coordinates are only ever taken from explicit input — missing GPS is stored as NULL, exported as empty CSV cells and GeoJSON `"geometry": null`; GPS source is labelled `device` only when the typed values match the browser fix (±1e-6), otherwise `manual`; no observations are seeded or fabricated; detector results are **analysis only** and are never written to the observation database; the app never implies government affiliation.

### Models offered in the UI

| Selector entry | Kind | Artefacts | Role |
| --- | --- | --- | --- |
| **Image classifier · Baseline V1** (default) | image-level multi-label classification | `models/model.keras` (16.32 MB, SHA `f5b30321…93fb93`) | Frozen, never retrained; passes the pre-registered size/latency budget |
| **Image classifier · V2** | image-level multi-label classification | `models/v2/` (40.43 MB) | Optional: test macro-F1 **0.675** vs 0.624, but over the 25 MB budget and still weak cross-country — see `reports/model-improvement/v2-comparison.md` |
| **Object detector · YOLO11** | **object detection** (boxes + class + confidence) | `models/yolo/best.pt` (5.23 MB, git-ignored) | Independent model, own metrics (test mAP50 0.398), never described as classification — see `reports/experiments/yolo/yolo11n-report.md` |

Availability is decided purely from artefacts on disk, so the UI never offers a model that would then fail. The classifier and the detector are different model families with different outputs and are never conflated.

### Architecture (new code only — Baseline V1 untouched)

```
app/app.py                  Gradio app: 5 tabs, model registry, dashboard, unified analysis entry
├── _HEAD_HTML              browser geolocation (field log + video) + per-container Leaflet renderer
src/paveguard/field/        MVP package
├── geo.py                  coordinate/timestamp validation, GPS source rules
├── store.py                SQLite + content-addressed image files + search/stats/duplicates
├── export.py               CSV / GeoJSON (null geometry for unlocated records)
└── video.py                video probing + interval frame sampling + dedup
src/paveguard/detection/    NEW — Ultralytics YOLO pipeline (separate from classification)
├── predict.py              weights discovery, inference, annotated JPEG, box table
└── evaluation.py           one shared implementation of mAP/P/R scoring for train + eval scripts
```

### Install, launch, walkthrough

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -q        # 186 tests
./run_paveguard.sh                # or: python app/app.py  → http://127.0.0.1:7860
```

Optional — add the YOLO object detector (classifier-only installs do not need it):

```bash
pip install -r requirements-detection.txt   # ultralytics (+ torch, see file)
python scripts/train_yolo.py --data data/yolo/data.yaml --models yolo11n \
    --epochs 16 --imgsz 512 --fraction 0.6 --batch 16 \
    --project reports/experiments/yolo
cp reports/experiments/yolo/yolo11n_rdd2022_16ep512f060/weights/best.pt models/yolo/best.pt
```

Walkthrough: open **AI Analysis** → pick an **Analysis model** → upload a photo (or a gallery sample) → **Analyze Road** → read the four probability bars (or the detector's boxes/table) → **Field log** → re-analyse → type `38.2494, -122.0100` (or **Use device location**) → **Save observation** → **Dashboard** for the live counts → **Map & reports** for the marker, detail evidence, search/filters and **Export CSV/GeoJSON**.

### Training, evaluation and inference commands

```bash
# Classifier — baseline (frozen; retraining is not part of the workflow)
python scripts/train_classifier.py

# Classifier — improved V2 recipe, then export to models/v2/ (never models/)
python scripts/train_classifier_v2.py
python scripts/compare_classifiers.py          # every run vs the frozen R1–R4 protocol
python scripts/export_v2_model.py              # prints "baseline untouched: True"

# Detector — VOC → YOLO conversion, training, read-only evaluation
python scripts/voc_to_yolo.py --root data/raw/RDD2022 --out data/yolo
python scripts/train_yolo.py --data data/yolo/data.yaml --models yolo11n \
    --epochs 16 --imgsz 512 --fraction 0.6 --batch 16 --project reports/experiments/yolo
python scripts/evaluate_yolo.py --weights models/yolo/best.pt \
    --data data/yolo/data.yaml --imgsz 512 --batch 16 \
    --out reports/experiments/yolo/yolo11n_rdd2022_16ep512f060/summary.json

# Single-image inference (either model family)
python scripts/predict_image.py \
    --run reports/experiments/runs/efficientnet_b0_seed20241208 \
    --image data/samples/classification/03_D00_China_Drone_000007.jpg
python -c "from pathlib import Path; from paveguard.detection import detect_bytes, detection_table; \
print(detection_table(detect_bytes(Path('<image>').read_bytes(), Path('models/yolo/best.pt'))))"
```

### Database and GPS configuration

| Item | Value |
| --- | --- |
| Database | `data/paveguard/observations.db` (SQLite, **gitignored**, created on first save) |
| Override | `PAVEGUARD_DB=/path/to/custom.db` — images/exports are derived beside the DB (used by tests/QA) |
| Stored images | `data/paveguard/images/<sha256-prefix>.<ext>` (files, never blobs) |
| Exports | `data/paveguard/exports/paveguard_observations_<timestamp>.{csv,geojson}` |
| Schema | see `reports/product-mvp/architecture.md` §4 (16 columns incl. probabilities, thresholds, model_version, gps_source/accuracy, observed_at, verification_status) |
| GPS sources | `manual` (typed) · `device` (browser fix) · NULL (missing) — never invented |
| Geolocation requires | a secure context: `localhost`/`127.0.0.1` (verified) or HTTPS; manual entry always available |

### Screenshots (real QA captures)

`reports/product-mvp/screenshots/` — dashboard (empty and populated), AI analysis tab, YOLO detector boxes, field log saved, geolocation fill, map with the true fix, report detail evidence chain, mobile 390 px, video sampling results, video frame detail.

### Verification

- `python -m pytest tests/ -q` → **186 passed** (65 baseline + 120 MVP + 1 enhancement suite).
- Browser QA (Firefox/Playwright): `NODE_PATH=/home/abbk/node_modules node scripts/qa_mvp_browser.js phase1` → **75/75 checks** (5 tabs, dashboard, model selection incl. YOLO boxes/annotation, field log, search/filters, exports, video sampling with its own coordinates, 6 viewports with no horizontal overflow, console gate) and `… phase2` after a server restart → **5/5** (persistence). **80/80 total.**
- `./run_paveguard.sh --check` → exit 0; live launch → HTTP 200; `.venv/bin/pip check` → no broken requirements. Full evidence: `reports/product-mvp/test-evidence.md`.

### MVP documentation

| Doc | Contents |
| --- | --- |
| `reports/product-mvp/architecture.md` | component map, data flow, schema, map/offline behaviour |
| `reports/product-mvp/implementation-status.md` | implemented+tested / not fully tested / partial / not implemented / future work |
| `reports/product-mvp/test-evidence.md` | exact commands and outputs |
| `reports/product-mvp/known-limitations.md` | honest constraints (two-step export, CDN map + fallback, domain shift, etc.) |
| `reports/model-improvement/v2-comparison.md` | baseline vs improved classifier — P/R/F1, confusion counts, decision |
| `reports/experiments/yolo/yolo11n-report.md` | detector pipeline, three-split metrics, size/speed table, limitations |

**Roadmap / status:** P4 video sampling, the UI redesign, the V2 classifier and the YOLO detector are implemented and tested. Still open: cross-country generalisation for both models, a larger detector (yolo11s) size/speed comparison, and on-device (non-CDN) map tiles — see `implementation-status.md` for the full five-way split.

---

Manual inspection of road imagery is slow and expensive. A small, fast classifier can act as a first pass that flags which damage types occur in a street-level image so human inspection can be prioritised. PaveGuard builds and evaluates three Sequential candidates on the same leakage-aware split and tests cross-country generalisation on an entirely held-out country.

**Team (exactly four members).** Names and registration IDs confirmed; no teammate contributions or GitHub usernames are invented here.

| # | Name | Registration ID | GitHub username | Contributions in this repository |
| --- | --- | --- | --- | --- |
| 1 | **Abbas (Group Leader)** | **F2024AI046** | `abbk1214` | Literature verification; protocol; dataset extraction, split and index; TensorFlow/Keras modules; training/evaluation/error analysis; demo app; sample; draft reports/notebooks/README; sole author of all Git commits |
| 2 | Abdul Rafey | F2024AI047 | none (no account) | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |
| 3 | Hamza Rehan | F2024AI019 | none (no account) | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |
| 4 | Muhammad Ahmad | F2024AI009 | none (no account) | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |

**Group LeaderRegID for submission filenames:** `F2024AI046` (confirmed). All PDFs/notebook/slides/ZIP already use this ID. See [Known blockers and deliverables](#10-known-blockers-and-deliverables).

---

## 2. Results at a glance (actual saved artefacts)

Framework: TensorFlow `2.22.0` (CPU wheel), Keras `3.16.0`, Python 3.12. No TensorFlow-visible GPU was available; all runs are CPU-only.

**Primary seed 20241208** (`reports/experiments/comparison.md`, `comparison.json`):

| Candidate (`tf.keras.Sequential`) | Params | Size | CPU batch-1 latency | In-country test macro-F1 | Min class F1 | Min recall | Held-out Czech macro-F1 | R4 pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Custom CNN | 106,916 | 1.30 MB | 4.0 ms | 0.559 | 0.402 | 0.453 | 0.058 | PASS |
| MobileNetV2 (frozen ImageNet base) | 2,263,108 | 9.24 MB | 15.0 ms | 0.622 | 0.531 | 0.610 | 0.140 | PASS |
| **EfficientNetB0 (frozen ImageNet base)** | **4,054,695** | **16.32 MB** | **21.6 ms** | **0.624** | **0.521** | **0.540** | **0.185** | **PASS** |

* **Frozen requirements (`reports/research/ccp-protocol.md`, fixed 16 Dec 2026 before training):** R1 test macro-F1 >= 0.65 and no class F1 < 0.45; R2 per-class recall >= 0.50; R3 held-out macro-F1 >= 0.45 with drop <= 20 percentage points; R4 <= 25 MB, <= 5 M parameters, <= 150 ms batch-1 CPU latency; R5 reproducibility.
* **Outcome:** all candidates pass R4 but **none passes R1** (macro-F1 0.65 not reached) and **none passes R3** (held-out drop 43.9–50.1 percentage points). The frozen fallback selects **EfficientNetB0 seed 20241208** by highest held-out macro-F1 among R4-compliant candidates, with every shortfall reported. This is a negative domain-shift result, not a deployable cross-country model.
* **Replicate seeds for EfficientNetB0** (identical split/protocol; `comparison.md`): seed 7 — test 0.621, held-out 0.183; seed 19 — test 0.629, held-out 0.173; seed 20241208 — test 0.624, held-out 0.185. Across 3 seeds: test macro-F1 **0.625 ± 0.004**, held-out **0.180 ± 0.006**; seed 7 also falls just below R2 (min recall 0.491). Replicates do not change the architecture choice.
* **Selected per-class test F1 (EfficientNetB0):** D00 0.788, D10 0.663, D20 0.521, D40 0.523. **Held-out Czech F1:** D00 0.377, D10 0.125, D20 0.109, D40 0.129.
* **Failure cases:** 12 genuine saved failure cases (6 test + 6 held-out) with probabilities in `reports/experiments/runs/efficientnet_b0_seed20241208/failure_cases/`; the six inspected cases are in the reports (`reports/experiments/selected_failure_cases.png`).
* **Trained model:** `models/model.keras` (16.32 MB, well under the AI335L 50 MB limit), metadata and SHA-256 in `models/model_metadata.json`, thresholds in `models/thresholds.json` (D00 0.50, D10 0.30, D20 0.20, D40 0.25), model card in `models/model-card.md`.

---

## 3. Dataset and preprocessing

| Item | Value |
| --- | --- |
| Dataset | **RDD2022** — D. Arya et al., *Geoscience Data Journal* 11(4):846–862, 2024, DOI `10.1002/gdj3.260` |
| Source / licence | Figshare DOI `10.6084/m9.figshare.21431547.v1`, **CC BY-SA 4.0** |
| Full release | 47,420 images across seven sub-datasets / six countries; 38,385 annotated training images; official test annotations not public |
| Used here | Five official subsets extracted: China_MotorBike 1,977 (~10% of the corpus); China_Drone 2,401; United_States 4,804; India 7,706; Czech 2,829 (held out) = **19,717 images** after removing one byte-identical duplicate. Japan and Norway were not downloaded. No motorcycle-specific evaluation was run; the model is not proven motorcycle-specific. |
| Partitions | Train 11,820 · Validation 2,534 · In-country test 2,534 · Held-out Czech 2,829 (no Czech image used in training, threshold tuning or model selection) |
| Targets | 4-bit multi-label vector from official Pascal VOC XML: D00, D10, D20, D40. Non-target legacy labels (D44, D50, Repair, D43, D11, D01, Block crack, D0w0) are ignored and recorded in the index audit. Images with no target box are kept as all-zero negatives. |
| Preprocessing | RGB decode, resize to 128×128, float32 pixel range [0, 255]; model-specific normalisation embedded in each Sequential model. Training augmentation is brightness ±20/255 and contrast ×[0.85, 1.15] only (no flips, because flips swap longitudinal/transverse orientation labels). Validation/test/held-out images are unaugmented. |
| Committed sample | Five CC BY-SA images + XMLs (one negative and one per class) under `data/samples/classification/` with `MANIFEST.json` and README |
| Full download | `python data/download_rdd2022.py --download --extract --out data/raw` (13.26 GB, seven nested country ZIPs) |

Leakage-aware split: 16×16 average-hash (aHash) perceptual clustering of near-duplicates with 64×64 grayscale normalised cross-correlation confirmation, SHA-256 duplicate scrubbing, negative-fraction matching within ±0.05 per subset, held-out country entirely separate. Details: `reports/research/split-manifest.json`, `reports/research/near-duplicate-audit.md`, `reports/experiments/classification-index.json`, `reports/research/ccp-protocol.md`.

---

## 4. Repository structure

```
src/paveguard/
  classification/        TensorFlow/Keras Sequential implementation (FROZEN Baseline V1)
    labels.py            XML parsing, target derivation, index audit
    data.py              dataset pipeline, preprocessing, photometric augmentation
    models.py            Custom CNN, MobileNetV2, EfficientNetB0 (tf.keras.Sequential)
    train.py             fixed seeds, training, latency measurement, configs
    evaluate.py          per-class metrics, validation-only threshold tuning
    error_analysis.py    failure-case selection and contact sheets
    predict.py           single-image inference helpers
  field/                 product MVP layer (new, additive — see section 0)
    geo.py               coordinate/timestamp validation, manual vs device GPS source
    store.py             SQLite observations, content-addressed images, duplicate suppression
    export.py            CSV / GeoJSON builders (null geometry for unlocated records)
  config.py, dataset_audit.py, splits.py, augmentation.py   preserved Week 1 utilities (not the Sequential deliverable)
scripts/                 dataset fetch/extract, split/index, train, evaluate, compare,
                         export model, make data sample, build notebooks/reports,
                         qa_mvp_browser.js (Playwright browser QA for the MVP)
app/app.py               Gradio app, 3 tabs: Classify (original demo, verbatim) ·
                         Field log (GPS-tagged save) · Map & reports (map/filters/export)
models/                  selected model.keras, thresholds, metadata, model card
data/                    download_rdd2022.py + small classification sample (no raw dataset);
                         data/paveguard/ = runtime DB/images/exports (gitignored)
notebooks/               executed AI335L notebook
reports/
  ccp-report.md / ai335l-report.md     draft report sources
  submission/            draft PDFs, CCP notebook, slides
  research/              protocol, literature table/matrix, references, split manifest
  experiments/           comparison + runs/<run>/ metrics/curves/failure cases
  product-mvp/           MVP docs (architecture, status, test evidence, limitations) + screenshots
tests/                   185 unit tests (65 baseline + 120 MVP: field geo/store/export/video + workflows)
requirements.txt         pinned environment
```

---

## 5. Setup

Tested with Python 3.12 on Linux (8-core CPU, 7.8 GiB RAM, no GPU visible to TensorFlow).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip check
python -m pytest tests/ -q          # 185 tests (65 baseline + 120 MVP)
```

The pinned stack uses `tensorflow-cpu==2.22.0` and `keras==3.16.0`; on a CUDA host install the matching `tensorflow` GPU wheel instead. `reportlab==4.4.10`, `Pillow==11.3.0` and `gradio==5.49.1` are pinned to the mutually compatible versions actually used (`pip check` clean).

---

## 6. Reproducing the work

The committed split manifest and classification index record every file assignment and label; raw images are not committed and must be downloaded first. The official test annotations are not public, so they are never used as supervised ground truth.

```bash
# 1) Obtain the data (13.26 GB full archive; or use official per-country archives)
python data/download_rdd2022.py --download --extract --out data/raw

# 2) Rebuild the committed split/index if desired (already committed)
python scripts/build_split_manifest.py --root data/raw/RDD2022 --out reports/research/split-manifest.json
python scripts/build_classification_index.py --root data/raw/RDD2022 \
  --manifest reports/research/split-manifest.json --out reports/experiments/classification-index.json

# 3) Train, evaluate and compare the three candidates (primary seed 20241208)
for arch in custom_cnn mobilenet_v2 efficientnet_b0; do
  run=reports/experiments/runs/${arch}_seed20241208
  python scripts/train_classifier.py --architecture "$arch" --seed 20241208 \
    --root data/raw/RDD2022 --index reports/experiments/classification-index.json --out "$run"
  python scripts/evaluate_classifier.py --run "$run" --root data/raw/RDD2022 \
    --index reports/experiments/classification-index.json --failures --failure-count 6
done
python scripts/compare_classifiers.py

# Replicate seeds for stability (not used for architecture selection)
for seed in 7 19; do
  run=reports/experiments/runs/efficientnet_b0_seed${seed}
  python scripts/train_classifier.py --architecture efficientnet_b0 --seed "$seed" \
    --root data/raw/RDD2022 --index reports/experiments/classification-index.json --out "$run"
  python scripts/evaluate_classifier.py --run "$run" --root data/raw/RDD2022 \
    --index reports/experiments/classification-index.json
done
python scripts/compare_classifiers.py

# 4) Export selected model and rebuild sample/notebooks/reports
python scripts/export_selected_model.py
python scripts/make_data_sample.py --root data/raw/RDD2022 \
  --index reports/experiments/classification-index.json --out data/samples/classification
python scripts/build_notebooks.py --execute
python scripts/build_reports.py

# 5) Single-image inference and demo
python scripts/predict_image.py --run reports/experiments/runs/efficientnet_b0_seed20241208 \
  --image data/samples/classification/03_D00_China_Drone_000007.jpg
python app/app.py              # opens local Gradio UI at http://127.0.0.1:7860
```

The executed notebooks load the committed index and saved run artefacts; training inside the notebook is guarded by `TRAIN = False` (set `True` to retrain on a downloaded corpus).

### The interactive demo (`python app/app.py`)

One command launches the local Gradio UI at **http://127.0.0.1:7860** (press `Ctrl+C` to stop). Nothing is deployed; the server runs on this machine only.

#### One-click launchers (Windows/WSL and Linux)

Two launchers validate the environment first and start the demo with useful, specific errors instead of a traceback:

| File | Runs on | What it does |
| --- | --- | --- |
| `run_paveguard.sh` | Linux / WSL | validates the project directory, `.venv/bin/python`, `models/model.keras`, `models/thresholds.json` and `app/app.py`, checks that `gradio`/`tensorflow`/`PIL` import, then `exec`s the app (the app's exit code is preserved) |
| `run_paveguard.bat` | Windows | validates `wsl.exe` and the configured distro, resolves the project path inside WSL (derived from the `.bat`, or from `PAVEGUARD_PROJECT_DIR`), then starts `run_paveguard.sh` in its own WSL window, waits for port 7860 and opens `http://127.0.0.1:7860` |

**Setup (once):** the virtual environment and pinned dependencies must exist — `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` — and the committed model files must be present in `models/`.

**Usage:**

```bash
# Linux / WSL
./run_paveguard.sh            # validate + start (http://127.0.0.1:7860)
./run_paveguard.sh --check    # validate only, start nothing
```

```bat
:: Windows (double-click or from cmd)
run_paveguard.bat             :: validate + start in a WSL window + open the browser
run_paveguard.bat --check     :: validate only
run_paveguard.bat --help      :: show configuration
```

**Configuration (all optional, environment variables):**

| Variable | Default | Meaning |
| --- | --- | --- |
| `PAVEGUARD_PROJECT_DIR` | derived from the launcher's own location | project path — a filesystem path for the `.sh`, a WSL path such as `/mnt/c/Projects/DLLPRO` for the `.bat` |
| `PAVEGUARD_WSL_DISTRO` | WSL's default distro | which WSL distro to use (`.bat` only) |
| `PAVEGUARD_NO_BROWSER` | unset | set to `1` to skip opening the browser (`.bat` only) |

**Exit codes:** `0` success · `2` bad arguments / path derivation · `3` virtual environment (`.sh`) or WSL (`.bat`) missing · `4` model artefacts (`.sh`) or distro (`.bat`) missing · `5` broken Python environment (`.sh`) / project path not found in WSL (`.bat`) · `6` `app/app.py` missing · `7` `wsl.exe` could not run the launcher. The `.sh` launcher `exec`s the app, so the app's own exit code is passed through unchanged.

**Troubleshooting:**
- *`.sh`: "virtual environment missing"* — create it with the setup command above.
- *`.sh`: "frozen model artefact missing"* — restore `models/` from the repository, or rebuild with `python scripts/export_selected_model.py`.
- *`.sh`: "Python environment is missing required packages"* — `.venv/bin/pip install -r requirements.txt`.
- *`.bat`: "cannot derive a WSL path"* — the file was launched from a UNC/WSL location; set `PAVEGUARD_PROJECT_DIR=/mnt/c/path/to/DLLPRO`.
- *`.bat`: "project directory does not exist inside WSL"* — the Windows folder is not reachable from WSL at that mount point; set `PAVEGUARD_PROJECT_DIR` explicitly (run `wsl` then `ls /mnt/c/...` to find the right path).
- *`.bat`: "no default WSL distro"* — install one with `wsl --install`, or set `PAVEGUARD_WSL_DISTRO`.
- *browser opens but the page is not ready yet* — the server loads the model once at startup (≈2 s after WSL starts); refresh the page.
- *port 7860 already in use* — stop the other process, or use `PAVEGUARD_NO_BROWSER=1` while you investigate in the server window.

**Professor workflow:**

1. Open the URL above. The header states the scope (image-level multi-label classification, four RDD2022 classes).
2. **Choose an image** — either the **Upload** tab (JPG / PNG / WebP, up to 20 MB) or the **Sample gallery** tab (8 curated RDD2022 examples: one negative, one per class, a multi-label test image, a negative with model false positives and a held-out Czech image with all four classes). The selection appears in the preview panel.
3. Click **Analyze Road**. Real EfficientNetB0 inference runs on the CPU (the model is loaded once at startup).
4. **Results** shows: a summary of flagged classes (or the fixed wording *"No target damage category was flagged by the model. This does not establish that road is clean or safe."*); four probability bars with the raw probability, a dashed threshold marker and a text status badge for each of D00/D10/D20/D40; a separate ground-truth panel for gallery examples (verified annotation vs. model prediction, with an agreement note); and the measured inference time.
5. **Clear** resets everything. The **Model information** and **Limitations and scope** panels below document the frozen thresholds, the frozen evaluation results (labelled as a research record, not live app performance) and what the demo does not do.

**Troubleshooting:** if the banner "Demo unavailable" appears, the exported model files are missing or corrupt — run `python scripts/export_selected_model.py`. Unexpected errors are logged in full to the console running the app (the UI only shows a short message, never a path or traceback). If port 7860 is busy, stop the other process or edit the `launch()` call in `app/app.py`.

**Hardware:** CPU-only in the pinned environment (`tensorflow-cpu==2.22.0` — no GPU device is visible to TensorFlow on this machine); about 1 GB RAM, model load ≈ 1.5 s, steady-state inference ≈ 230 ms per image (first call ≈ 320 ms including one-off tracing).

**Verification of this build:** `python -m pytest tests/ -q` → **185 passed** (65 baseline demo/classification tests + 120 MVP tests; the original demo's 17 tests are unchanged and still green). Original demo browser QA with Playwright (Firefox) at 1440×1000 and 390×844 → 29/29 checks: gallery select and preview, four probability rows with threshold markers and text badges, ground truth kept separate from predictions, upload workflow, invalid upload rejected with a friendly message (no bars, no error toast, no filesystem paths), Clear, 3 consecutive re-inferences, no page or console errors, and no horizontal overflow at either viewport. App probabilities for the difficult gallery images match the recorded `failure_cases.json` values to within 0.0055. Details: `app/README.md`. MVP browser QA → **58/58 checks** (`scripts/qa_mvp_browser.js`); evidence: `reports/product-mvp/test-evidence.md`.

---

## 7. Research evidence

* `reports/research/literature-table.md` / `.xlsx` / `.docx`: **26 scholarly literature entries, including at least 21 conservative qualifying research papers** (rows 1, 19, 20, 25, 26 are a dataset article, book chapters, a review and a perspective/editorial), plus foundational MobileNetV2 (2018), EfficientNet (2019) and companion CRDDC'2022 (2022) references kept outside the window. Each row records problem, dataset, country, capture, architecture, preprocessing, split, metrics, reported result, limitations and relevance; fields that were not independently confirmed are marked. No paper PDFs are attached — DOI/stable links only.
* `reports/research/literature-matrix.csv` / `.md`, `reports/research/verified-references.md`: structured matrix, IEEE-formatted references (DOI/arXiv links) and an explicit evidence map for motorcycle-mounted cameras, MobileNetV2, EfficientNetB0, lightweight inference, cross-country generalisation and crowdsourced road inspection. **Detection papers are used only for problem motivation, architecture evidence and expected failure modes; they do not validate our classifier metrics.**
* `reports/research/research-gap.md`: gap statement and objectives.

---

## 8. Ethics, privacy, bias and limitations

* **Privacy:** demo processes images locally and does not store or transmit uploads; users should not upload photos containing identifiable people, number plates or other personal data. Nothing is deployed publicly.
* **Bias:** five of seven official subsets were downloaded; training is dominated by particular countries, cameras, lighting and pavement types, and held-out Czech data has a different negative prevalence (62.1%). Performance varies strongly by geography, camera mount and weather; thresholds tuned in-country do not transfer.
* **Weak labels:** image-level labels derived from XML boxes can miss small/occluded damage; non-target legacy damage is ignored. Some apparent false positives may be label noise.
* **Limitations:** image-level presence only (no boxes/severity/cost/safety); held-out Czech macro-F1 is only 0.185 for the best model; frozen pre-trained bases for <=20 epochs on CPU; one held-out country; no domain adaptation or fine-tuning yet. The classifier must not be used for legal, insurance, engineering or safety decisions.
* **Licence:** RDD2022 images/annotations are CC BY-SA 4.0; derived data/model redistribution must retain attribution and share-alike terms. United_States images include visible "© Google" Street View watermarks and are not redistributed in this repo.

---

## 9. Draft deliverables in this repository

| Deliverable | Path | Status |
| --- | --- | --- |
| AI335L report (<= 8 pages, DRAFT) | `reports/submission/F2024AI046_AI335L_Report.pdf` | Draft complete (6 pages after the 19 Dec caption/presentation sprint); student rewrite required |
| AI335L executed notebook | `notebooks/PaveGuard_AI335L_Project.ipynb` | Executed cleanly with outputs |
| AI335 CCP report (<= 12 pages, DRAFT) | `reports/submission/F2024AI046_CCP_AI335.pdf` | Draft complete (10 pages); student rewrite required |
| AI335 CCP executed notebook | `reports/submission/F2024AI046_CCP_AI335.ipynb` | Executed cleanly with outputs |
| AI335 CCP slides (<= 8, DRAFT) | `reports/submission/F2024AI046_CCP_AI335_slides.pdf` | 8 slides; student rewrite required |
| AI335L ZIP (provisional leader ID) | `reports/submission/AI335L_F2024AI046_Project.zip` | Prepared; `GIT_LINK.txt` pending remote authorization/URL/final commit |
| Compliance matrices and audit | `reports/compliance-matrix.md`, `reports/execution-status.md`, `reports/final-audit.md` | Maintained with actual evidence |
| Trained model + card | `models/model.keras`, `models/model-card.md`, `models/model_metadata.json` | 16.32 MB selected EfficientNetB0 |
| Data sample + download script | `data/samples/classification/`, `data/download_rdd2022.py` | Present |

---

## 10. Known blockers and deliverables

Before portal submission the following **must** be resolved by the team (not fabricated here):

1. **Team details:** names and registration IDs are confirmed (Abbas F2024AI046 Leader; Abdul Rafey F2024AI047; Hamza Rehan F2024AI019; Muhammad Ahmad F2024AI009). The teammates have no GitHub accounts and no verified contributions in this repository; their contribution rows must be confirmed honestly by the team.
2. **Remote repository:** no remote is configured and no GitHub repository has been created or pushed. The proposed remote `https://github.com/abbk1214/paveguard-road-damage-detection.git` awaits explicit authorization. `GIT_LINK.txt` cannot be finalised until the repository exists and the final commit is pushed.
3. **Commit arrangement:** all commits currently present are by Abbas (sole developer and committer). The team reports an instructor clarification that one member may perform the implementation and make the commits, so all four members are not required to contribute commits — recorded here as user-reported approval; no written instructor evidence is held in this repository. Teammate contributions remain unverified and must be confirmed honestly.
4. **Student authorship:** verify every number and write the final prose in the team's own words. Generated PDFs are **DRAFTs** and must not be submitted verbatim as AI-generated prose.
5. **Final naming/package:** LeaderRegID `F2024AI046` is confirmed and used in all filenames; rebuild the ZIP at the final pushed commit and verify the snapshot matches the final commit once a real push is authorized.
6. **Optional extensions:** download Japan/Norway subsets, fine-tune/adapt for Czech domain shift, and keep any future detection work separate from this Sequential classifier.
