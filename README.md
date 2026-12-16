# PaveGuard — Road Damage Detection with Targeted Augmentation

**Course:** AI335L (BSAI) / CS455L (BSCS) — Deep Learning Semester Project
**Institution:** [To be confirmed]
**Instructor:** M. Haseeb
**Repository:** `paveguard-road-damage-detection`
**Week 1 status:** The research problem, verified literature table, dataset
audit, repository scaffold and the ≤ 2-page proposal are **complete** in
this repository. **No model has been trained, no Gradio app has been built,
and nothing has been deployed or published to a remote.** The repository is
still **local only** — the GitHub remote does not exist yet (see §13).

---

## 1. Project title

**PaveGuard: Evaluating Targeted Road-Condition Augmentation for Lightweight
YOLOv8n Road-Damage Detection on RDD2022**

## 2. Research problem

> Does targeted road-condition augmentation improve YOLOv8n detection
> performance on corrupted images and held-out-country data, compared with
> standard training, while preserving clean-image accuracy and computational
> efficiency?

This is a **controlled empirical study**, not a new architecture. PaveGuard
proposes no new network: it holds a standard pretrained YOLOv8n fixed and
changes exactly one thing — the training-time image pipeline — then measures
the consequences on clean data, on a synthetic-corruption benchmark, and on a
held-out country, with accuracy and compute reported together.

Full specification: [`reports/research/research-gap.md`](reports/research/research-gap.md).

## 3. Team

| # | Name | Registration ID | GitHub username | Contribution (Week 1) |
| --- | --- | --- | --- | --- |
| 1 | **Abbas** | **F2024AI046** | `[TO BE CONFIRMED]` | Research lead — problem definition, literature verification, dataset audit, proposal, repository scaffold |
| 2 | `[TEAMMATE NAME — TO BE SUPPLIED]` | `[ROLL NUMBER — TO BE SUPPLIED]` | `[GITHUB USERNAME — TO BE SUPPLIED]` | `[CONTRIBUTION — TO BE SUPPLIED]` |
| 3 | `[TEAMMATE NAME — TO BE SUPPLIED]` | `[ROLL NUMBER — TO BE SUPPLIED]` | `[GITHUB USERNAME — TO BE SUPPLIED]` | `[CONTRIBUTION — TO BE SUPPLIED]` |

> **Action required from every member (course brief §8, step 5):** add your row
> above, then make your own commit from your own account, e.g.
> `git add README.md && git commit -m "Add <Your Name> to team list" && git push`.
> Every member's commit must appear in the GitHub history. **No contributions
> are fabricated on anyone's behalf.**

## 4. The three measurable objectives

Targets are **hypotheses with pre-specified success criteria**, not guaranteed
results.

1. **Establish a reproducible, leakage-aware YOLOv8n baseline on RDD2022.**
   Record mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class AP for
   D00/D10/D20/D40, country-wise results, parameter count, model size, GFLOPs
   and inference latency — over **≥ 3 seeds**, with a committed split manifest.

2. **Test whether targeted road-condition augmentation improves corrupted-image
   detection without harming clean-image detection.** Target (hypothesis):
   **≥ +3 percentage points** mean mAP@0.5 on the corrupted test sets, while
   clean-test mAP@0.5 stays **within 2 percentage points** of the baseline.
   A negative result is a valid outcome and is reported as such.

3. **Evaluate clean, corrupted and held-out-country performance; measure
   efficiency; deploy the selected model through Gradio.** The selected model
   is chosen by the pre-registered rule (Arm B unless it fails Objective 2),
   and the Gradio app is a **Week 4** deliverable — specified now, built in
   Week 4.

## 5. Dataset

**RDD2022** — Road Damage Detection 2022 (multi-national, released with the
CRDDC'2022 challenge).

| Item | Value | Status |
| --- | --- | --- |
| Images | **47,420** (38,385 train + 9,035 test) | ✅ **Confirmed exactly** — counted from the official release file list |
| Annotated instances | **55,007** in the four challenge classes | ✅ **Confirmed** — recomputed from all 38,385 official train XMLs (the raw XMLs hold 65,712 objects; 10,705 carry legacy labels) |
| Countries | Japan, India, Czech Republic, Norway, United States, China | ✅ **Confirmed** — 7 sub-datasets (China splits into drone + motorbike) |
| Classes | D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole | ✅ **Confirmed** — the official `label_map.pbtxt` has exactly these 4 |
| Format | **Pascal VOC XML** (one `.xml` per image), per-country folders | ✅ **Confirmed** — there is **no COCO JSON** in the official release |
| Access | **Free and ungated** via Figshare | ✅ **Confirmed** — no registration, no payment |
| Licence | **CC BY-SA 4.0** (images + annotations) | ✅ **Confirmed** — from the CRDDC'2022 rules and the challenge paper |
| Official test labels | **Never released** — all 9,035 test folders contain images only | ✅ **Confirmed** — hence the leakage-aware re-split |

> **Two assumptions in the course brief were false and are corrected here:**
> the format is Pascal VOC XML, not COCO, and the data is *not* behind an
> IEEE DataPort subscription (that gated entry is the 2019 **RDD2019**
> dataset). The README's S3 links now return HTTP 403; use Figshare.

### Dataset checklist (course brief §7)

| Brief criterion | Verdict | Evidence |
| --- | :---: | --- |
| ☐ Public and free to download | ✅ | Figshare release, **free, no registration, no payment**, anonymous download verified |
| ☐ At least 1,000 samples (more for deep models) | ✅ | **47,420** images (38,385 annotated) — 47× the threshold |
| ☐ Labelled (or you can label it easily) | ✅ | **38,385** Pascal VOC XML annotations released; 55,007 target-class boxes |
| ☐ Used in at least 2 papers so results can be compared | ✅ | Used by **26 verified 2024–2026 papers** in the literature table, plus the CRDDC'2022 challenge |
| ☐ Fits in Google Colab or Kaggle (training under 1 hour per run) | ⚠️ | **Not yet verified.** No GPU was available locally (CPU wheels only). YOLOv8n at 640 px is small, but the "< 1 hour per run" figure is **not** claimed — it is a Week 2 measurement. |

Dataset acquisition, licence terms, country-wise counts, class distribution,
duplicate findings and the proposed leakage-aware split strategy are documented
in [`reports/research/dataset-assessment.md`](reports/research/dataset-assessment.md).

**The dataset is not committed to Git.** `data/` contains only the download
script and instructions; `.gitignore` excludes `data/raw`, `data/processed` and
all model weight files.

### Split design (decided after inspecting the counts)

* The official test split is **not** used — it has no labels.
* The common Kaggle/Hugging Face 70/15/15 re-split is **not** used — it is a
  random re-shuffle of the train images and inherits the official split's
  per-image interleaving for Japan/India/Czech.
* Images are grouped by **reconstructed scene** (perceptual-hash clusters),
  because RDD2022 publishes no sequence IDs and adjacent filenames are *not*
  adjacent frames.
* Byte-identical images are scrubbed; the negative-image fraction is
  approximately matched across partitions per sub-dataset, and any residual
  deviation beyond tolerance is reported in the manifest.
* **Norway is held out entirely** as the cross-country test set (decided after
  the audit; pre-registered fallback: Czech).

## 6. Literature

26 verified 2024–2026 records (plus **one** companion citation outside the
window, marked as such, and a verification table covering all eleven leads from
the brief: seven confirmed, five descriptions that could not be matched and are
not cited) with exact titles, authors, venues, DOIs, datasets, best reported
results, limitations and relevance:
[`reports/research/literature-table.md`](reports/research/literature-table.md).

The brief's submission checklist asks for the table in **Excel or Word**
format, so both are generated from that same Markdown source of truth:

* [`reports/research/literature-table.xlsx`](reports/research/literature-table.xlsx)
* [`reports/research/literature-table.docx`](reports/research/literature-table.docx)

Rebuild them with `python scripts/export_literature_table.py`.

Verification method: **Crossref REST API + OpenAlex API**, plus the
publisher's own page where it was reachable. Records that could not be
confirmed are listed as **rejected**, not silently dropped.

## 7. Repository structure

```
paveguard-road-damage-detection/
├── README.md                  # this file (updated every week, per the brief)
├── requirements.txt           # pinned environment
├── .gitignore                 # excludes data, weights, secrets
├── data/
│   ├── README.md              # how to obtain RDD2022 + layout expectations
│   └── download_rdd2022.py    # download helper (no data committed)
├── notebooks/
│   └── README.md              # planned Week 2/3 notebooks (none built yet)
├── src/paveguard/
│   ├── config.py              # classes, countries, split policy, experiment configs
│   ├── dataset_audit.py       # VOC-XML parser, country/class counts, duplicate & scene-cluster checks
│   ├── splits.py              # leakage-aware scene-cluster split + manifest
│   └── augmentation.py        # targeted road-condition augmentation catalogue
├── models/
│   └── README.md              # what lands here, and why nothing is committed yet
├── reports/
│   ├── environment-audit.md   # Phase 0 environment inspection
│   ├── proposal.md            # proposal source (≤ 2 pages)
│   ├── proposal.pdf           # rendered proposal
│   └── research/
│       ├── literature-table.md
│       ├── literature-table.xlsx    # brief §12: literature table in Excel
│       ├── literature-table.docx    # brief §12: literature table in Word
│       ├── research-gap.md
│       └── dataset-assessment.md
├── scripts/
│   ├── audit_dataset.py       # CLI for the dataset audit
│   ├── parse_rdd2022_filelist.py   # counts from the official release file list
│   ├── fetch_rdd2022_samples.py    # range-request sample extraction (no 13 GB download)
│   ├── build_split_manifest.py     # audit -> cluster -> confirm -> split -> manifest JSON
│   ├── export_literature_table.py  # literature table -> .xlsx + .docx
│   └── build_proposal_pdf.py  # renders proposal.md -> proposal.pdf, checks page count
├── tests/                     # pytest suite for the Week 1 utilities
└── app/                       # Gradio deployment code (Week 4) — README stub only
```

## 8. Environment setup

```bash
git clone https://github.com/[ORG]/paveguard-road-damage-detection.git
cd paveguard-road-damage-detection

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins exact versions verified against the PyPI API and
installed/import-tested in the Week 1 environment (Python 3.12; torch 2.15.0
CPU, torchvision 0.29.2, ultralytics 8.4.230, albumentations 2.0.8).

For GPU training, install the CUDA build of PyTorch first and then the rest
(use the CUDA index that matches your driver — `cu132` or `cu134` for the
torch 2.15 series; check <https://pytorch.org/get-started/locally/> for the
current list):

```bash
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
```

## 9. How to obtain the data

```bash
python data/download_rdd2022.py --info      # access details and expected counts
python data/download_rdd2022.py --download  # fetch the 13.26 GB archive into data/raw/
python data/download_rdd2022.py --extract   # unpack it AND the 7 nested per-country ZIPs
python data/download_rdd2022.py --verify --root data/raw/RDD2022
```

> **Two extraction steps are required.** The release is a single 13.26 GB ZIP
> whose **outer archive contains seven nested per-country ZIPs**
> (`RDD2022/China_Drone.zip` … `RDD2022/United_States.zip`). Unzipping the
> outer archive once is **not** enough — the nested archives must be unzipped
> as well, otherwise no image or annotation is visible. `--extract` does
> both; `--verify` fails loudly if the nested archives are still present.
> The expected final layout is:
>
> ```
> data/raw/RDD2022/<Subset>/<split>/images/*.jpg
> data/raw/RDD2022/<Subset>/<split>/annotations/xmls/*.xml
> ```

The script prints the official access route and verifies the extracted
directory layout. See [`data/README.md`](data/README.md) for the full
procedure and the access conditions.

If you only need a handful of representative files, `scripts/fetch_rdd2022_samples.py`
fetches them over HTTP range requests **without downloading the 13 GB
archive**.

## 10. Running the Week 1 utilities

```bash
# Audit the extracted dataset (country/class counts, duplicates, scene clusters)
python scripts/audit_dataset.py \
    --root data/raw/RDD2022 \
    --hash-images \
    --cluster-scenes \
    --out reports/research/dataset-audit-output.json

# Count the released images/annotations from the official file list (no download)
python scripts/parse_rdd2022_filelist.py File_List_CRDDC_RDD2022.txt

# Rebuild the proposal PDF and verify it is <= 2 pages
python scripts/build_proposal_pdf.py

# Build the split manifest (Week 2 — needs the extracted image corpus)
python scripts/build_split_manifest.py --root data/raw/RDD2022 \
    --out reports/research/split-manifest.json

# Run the unit tests for the Week 1 utilities
python -m pytest tests/ -q
```

## 11. Weekly plan (from the course brief)

| Week | Output | PaveGuard status |
| --- | --- | --- |
| 1 | Proposal + literature table + repository | ✅ **Complete** (this repository) |
| 2 | Prepare data and build a baseline model — notebook + baseline results | ⏭ Next |
| 3 | Build the improved model and run experiments — results, graphs, saved model | ⏭ Planned |
| 4 | Deploy online, write final report, present — live app + report + slides | ⏭ Planned |

## 12. Week 1 deliverables checklist

- [x] Research problem chosen and stated as a research problem (not a topic)
- [x] At least 8 papers from 2024–2026, each with a **limitations** entry
- [x] Every cited paper verified against an authoritative source (Crossref / OpenAlex / publisher)
- [x] Gap identified from the limitations column, without a priority claim
- [x] Exactly three measurable objectives with pre-specified success criteria
- [x] Dataset selected, access conditions checked, representative samples inspected
- [x] Repository **scaffolded** locally with `README.md`, `requirements.txt`, `data/`, `notebooks/`, `src/`, `models/`, `reports/`, `app/` — **not yet published to a remote** (see §13)
- [x] Proposal written and rendered to ≤ 2 pages with ≥ 8 IEEE references
- [x] Unit tests for the Week 1 utilities (`tests/`) — 33 passing
- [ ] **Every team member has made their own commit** — *pending teammate details*
- [ ] **Instructor added as a collaborator** — *pending the instructor's GitHub handle*
- [ ] **Repository pushed to GitHub** — *see §13*

## 13. GitHub setup (team leader)

The GitHub CLI on the Week 1 machine is authenticated as `abbk1214`, and the
target repository does **not** yet exist — so it must be **created**, not
overwritten. Commands:

```bash
# 1. Create the repository (do NOT create it if the name is already taken —
#    in that case ask the team leader for access instead)
gh repo create paveguard-road-damage-detection --public --description \
  "PaveGuard — targeted road-condition augmentation for lightweight YOLOv8n road-damage detection on RDD2022" \
  --add-readme=false

# 2. Add the remote and push
git remote add origin https://github.com/abbk1214/paveguard-road-damage-detection.git
git push -u origin main

# 3. Add collaborators (Settings -> Collaborators in the web UI, or:)
gh repo edit --add-collaborator <github-username>

# 4. Verify every member's commit is visible
gh api repos/abbk1214/paveguard-road-damage-detection/commits --jq '.[].commit.author.name'
```

**Instructor collaborator:** the instructor's GitHub handle is
`[INSTRUCTOR GITHUB USERNAME — TO BE SUPPLIED]` and must be filled in before
step 3 is run. The repository is **not** created or pushed by the automated
Week 1 run, because publishing to a remote is an explicit authorisation
decision, not a side effect of the work.

**Isolation rule observed in this repository:** PaveGuard was initialised as its
own Git repository inside its own directory. No unrelated project in this
workspace was modified, committed to, or referenced.

## 14. Known blockers and open items

| Item | Status | Owner |
| --- | --- | --- |
| RDD2022 official test annotations | **Confirmed never released** (all 9,035 test folders contain images only). PaveGuard therefore uses a leakage-aware re-split of the released train data. Documented, not assumed. | Research lead (documented) |
| Teammate names, roll numbers, GitHub usernames | **Placeholders.** Required for the proposal team table and the per-member commit requirement. | Team leader |
| Held-out country selection | **Decided after the dataset audit**: Norway, with a pre-registered fallback to Czech. Documented in `dataset-assessment.md` §5.2. | Research lead |
| GPU environment for Week 2 training | **Not verified locally** — CPU wheels are installed and tested; recommend Colab or a GPU host. | Team |
| Selected augmentation set | **Finalised** after the research + dataset audit: motion blur 0.25, fog/haze 0.20, low light 0.20, rain 0.15, brightness/contrast 0.25; geometric augmentation excluded from Arm B. Documented in `dataset-assessment.md` §7. | Research lead |
| Institution name in the README header | **Placeholder** — `[To be confirmed]` | Team leader |

See [`reports/environment-audit.md`](reports/environment-audit.md) for the full
Phase 0 inspection, including risks and mitigations.

## 15. Citation and licence note

RDD2022 is a third-party dataset with its own access terms; it is **not**
redistributed here. Model weights and datasets are excluded from version
control. All literature citations in this repository were verified against
authoritative bibliographic records — see
[`reports/research/literature-table.md`](reports/research/literature-table.md).
