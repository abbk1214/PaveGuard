# PaveGuard final audit

**Audit date:** 17 Dec 2026 (pre-submission, local repository)
**Deadline:** 21 Dec 2026, 11:59 PM
**Framework:** TensorFlow 2.22.0 (CPU wheel), Keras 3.16.0, Python 3.12
**Status:** implementation, experiments and draft artefacts complete; **submission remains blocked on team details, remote authorization and student rewrite**. Nothing has been pushed or deployed.

All checks below were executed on the working tree that became the final local commit. Nothing is marked verified without observed output.

---

## 1. Reproducibility and quality gates

| Check | Command | Observed result | Verdict |
| --- | --- | --- | --- |
| Unit tests | `.venv/bin/python -m pytest tests/ -q` | **48 passed, 1 warning in 15.98s** (40 preserved Week 1 + 8 classification tests) | PASS |
| Syntax / compile | `.venv/bin/python -m py_compile scripts/*.py src/paveguard/classification/*.py app/app.py` | exit 0, no syntax errors | PASS |
| Dependency consistency | `.venv/bin/python -m pip check` | `No broken requirements found.` | PASS |
| All candidate models Sequential | `build_model(...)` for each architecture | all return `keras.src.models.sequential.Sequential` | PASS |
| Saved model Sequential | `tf.keras.models.load_model("models/model.keras")` | `keras.src.models.sequential.Sequential`, output shape `(None, 4)` | PASS |
| Notebook execution | `scripts/build_notebooks.py --execute` | both notebooks: 23 cells, 33 outputs, **0 error outputs** | PASS |
| Model size / hash | `models/model.keras` | 17,109,790 bytes (**16.317 MB**, limit 50 MB AI335L / 25 MB R4), SHA-256 `f5b3032121173c5d0cdaf1a72f85e95478abb09b5e2fd76005f070921d93fb93` | PASS |
| Environment pinning | `requirements.txt` vs installed metadata | TensorFlow-CPU 2.22.0, Keras 3.16.0, NumPy 2.3.5, scikit-learn 1.7.2, matplotlib 3.10.8, Pillow 11.3.0, pandas 2.3.3, albumentations 2.0.8, opencv-python-headless 5.1.0.95, PyYAML 6.0.3, tqdm 4.68.0, nbformat 5.11.1, nbclient 0.11.0, ipykernel 7.4.0, reportlab 4.4.10, pypdf 7.3.1, openpyxl 3.1.5, python-docx 1.2.0, gradio 5.49.1, pytest 9.2.0 | PASS |

### PDF verification (pypdf)

| File | Pages | Limit | Body size | DRAFT footer | Replacement glyphs | Verdict |
| --- | ---: | ---: | ---: | :---: | ---: | --- |
| `reports/submission/F2024AI046_CCP_AI335.pdf` | **10** | 12 | 11 pt A4 | present every page | 0 | PASS (draft) |
| `reports/submission/F2024AI046_AI335L_Report.pdf` | **5** | 8 | 11 pt A4 | present every page | 0 | PASS (draft) |
| `reports/submission/F2024AI046_CCP_AI335_slides.pdf` | **8** | 8 | A4 landscape | present every page | 0 | PASS (draft) |

* CCP report contains every required section: Abstract, Introduction, Related Work, Problem and Dataset, Methodology, Experimental Setup, Results and Analysis, Discussion, Limitations, Conclusion, References, Contribution Table. It has **29 IEEE-formatted references** (26 strict 2024–2026 research papers + Sandler 2018, Tan & Le 2019, CRDDC'2022 outside the strict window). Six inspected failure cases discussed; 12 saved.
* AI335L report contains title page (with placeholders for 3 teammates), problem, dataset, methodology, results, discussion/ethics/bias/limitations, conclusion, references, contribution table.
* All three PDFs are **DRAFTs** marked for student review/rewrite and retain placeholder teammate details; filenames use provisional `F2024AI046`.

---

## 2. Experiment verdict (from saved artefacts, not planned values)

**Frozen protocol:** `reports/research/ccp-protocol.md` (registered 16 Dec 2026 before training): R1 test macro-F1 >= 0.65 and no class F1 < 0.45; R2 per-class recall >= 0.50; R3 held-out macro-F1 >= 0.45 and drop <= 20 pp; R4 <= 25 MB, <= 5 M params, <= 150 ms batch-1 CPU; R5 reproducibility. Selection rule frozen with a fallback that reports shortfalls.

**Data:** 19,717 images after removing one byte-identical duplicate, from five extended official subsets: China_MotorBike 1,977; China_Drone 2,401; United_States 4,804; India 7,706; Czech Republic 2,829 (held out entirely). Partitions: train 11,820 · validation 2,534 · in-country test 2,534 · held-out Czech 2,829. Japan and Norway were not downloaded. Labels from official Pascal VOC XML (4-bit targets D00/D10/D20/D40); images with no target box kept as all-zero negatives; legacy/non-target labels ignored and audited.

**Primary seed 20241208:**

| Candidate | Params | Size (MB) | CPU batch-1 (ms) | Test macro-F1 | Min class F1 | Min recall | Held-out Czech macro-F1 | R4 | R1/R2/R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| Custom CNN | 106,916 | 1.298 | 4.0 | 0.559 | 0.402 | 0.453 | 0.058 | PASS | fail |
| MobileNetV2 | 2,263,108 | 9.239 | 15.0 | 0.622 | 0.531 | 0.610 | 0.140 | PASS | R2 pass; R1/R3 fail |
| EfficientNetB0 (selected) | 4,054,695 | 16.317 | 21.6 | 0.624 | 0.521 | 0.540 | 0.185 | PASS | R2 pass; R1/R3 fail |

**Replicate seeds (EfficientNetB0, identical split/protocol):** seed 7 — test 0.621, held-out 0.183 (min recall 0.491); seed 19 — test 0.629, held-out 0.173 (min recall 0.551). Across 3 seeds: test macro-F1 **0.625 ± 0.004**, held-out **0.180 ± 0.006**. Replicates are stability evidence only and did not alter selection.

**Selection outcome:** No candidate met R1/R2 jointly and none met R3. The frozen fallback selected **EfficientNetB0 seed 20241208** (best held-out macro-F1 among R4-compliant candidates). The held-out-country collapse is reported as a genuine negative domain-shift result. Thresholds were tuned on validation only and frozen: D00 0.50, D10 0.30, D20 0.20, D40 0.25. Test per-class F1 of selected model: D00 0.788, D10 0.663, D20 0.521, D40 0.523; held-out: D00 0.377, D10 0.125, D20 0.109, D40 0.129.

**Evidence locations:** `reports/experiments/comparison.{json,md,png}`; five run directories under `reports/experiments/runs/*/` with `run.json`, `metrics.json`, `history.csv`, curves, per-class F1 and confusion plots; per-run checkpoints (`model.keras`) excluded from Git, selected export committed in `models/`.

---

## 3. Application and demo evidence

* **Code:** `app/app.py` (Gradio 5.49.1) loads `models/model.keras`, `models/model_metadata.json` and `models/thresholds.json` at startup. Upload image -> **Analyze Road** -> class probabilities, classes above validation-tuned thresholds, screening summary, measured host inference time, model identity and limitations. No bounding boxes, severity, cost or safety claims.
* **Live browser test:** local server at `http://127.0.0.1:7860` driven with **Playwright 1.65.0 + Firefox** (Chromium binary lacked system libraries; Firefox worked) at 1440×1000 and 390×844.
  * Sample `data/samples/classification/03_D00_China_Drone_000007.jpg` returned D00 0.782 (threshold 0.50) and D10 0.389 (threshold 0.30) above thresholds, **2 of 4 classes flagged**, with measured inference time displayed.
  * Empty upload click showed a clear no-image validation message; uploading a non-image text file was rejected without producing a fake screening summary.
  * Mobile width 390 px: **0 px horizontal overflow**; no page errors logged.
  * Screenshots from the test session are in `/tmp/opencode/gradio-*.png` (outside the repo).
* **Limitation:** the test ran on the host CPU only; first-call TensorFlow tracing makes the first inference slower than steady-state benchmark latency. App is local-only, not deployed.

---

## 4. Literature and reference verification

* `reports/research/literature-table.md/.xlsx/.docx`: 26 verified 2024–2026 research papers plus foundational/companion rows clearly separated; each row records problem, dataset, country, capture method, architecture, preprocessing, split, metrics, reported results, limitations and relevance. Rows where full text could not be accessed are explicitly marked and only publisher-indexed metadata/abstract-level values used.
* `reports/research/literature-matrix.csv/.md`: structured matrix with evidence theme tags (motorcycle-mounted cameras, MobileNetV2, EfficientNetB0, lightweight inference, cross-country generalisation, crowdsourced road inspection).
* `reports/research/verified-references.md`: 26 strict 2024–2026 references + 3 outside-window foundational/companion references with DOI/arXiv URLs, plus an explicit evidence map and caution that detector-paper mAP results do not validate this classifier's metrics.
* `scripts/export_literature_matrix.py` regenerates the structured matrix from the literature table.

---

## 5. Compliance verdict

| Course deliverable | Verdict | Summary |
| --- | --- | --- |
| **AI335 CCP (10 marks)** | **DRAFTS COMPLETE; BLOCKED on team details + student rewrite** | 10-page report (limit 12) with all required sections, 3 candidates on same split with fixed seeds, frozen protocol/requirements/conflicts, 6 inspected failure cases, 29 IEEE refs (26 strict), 8-slide deck (limit 8), executed notebook (0 errors). Missing teammate names/IDs/contributions and confirmed LeaderRegID; prose is DRAFT. |
| **AI335L Semester Project (20 marks)** | **IMPLEMENTATION COMPLETE; BLOCKED on remote push, teammate commits/details + student rewrite** | Modular TensorFlow/Keras Sequential project, 3 variants (>=2), fixed seeds, 48 tests pass, 16.32 MB model (<=50 MB), sample + download script, README/requirements, executed notebook, 5-page report (limit 8), browser-tested local demo. No remote created/pushed, no genuine teammate commits, contributor table placeholders, report is DRAFT. |

**Explicitly not true / not claimed:** no live deployment; no public GitHub repository or pushed commit; no teammate commits or contributions; no final team names/IDs; no approval of DRAFT prose; no box localisation/severity/cost/safety capability; no claim that threshold targets came from the literature; no claim that detector-paper results validate our classifier.

---

## 6. Known limitations and blockers

### Open blockers (require user/team action)

1. **Team details:** names, registration IDs and GitHub usernames for the three teammates; actual group LeaderRegID; instructor GitHub handle. Needed for title pages, contribution table, filenames and repository collaborators.
2. **Remote authorization:** proposed repository `https://github.com/abbk1214/paveguard-road-damage-detection.git` has **not** been created or pushed; explicit authorization required. `GIT_LINK.txt` in the prepared ZIP records the proposed URL and the local final commit with a clear **NOT YET PUSHED** note. Push, then regenerate the ZIP so `GIT_LINK.txt` reflects the live remote and final commit.
3. **Genuine teammate commits:** Git history currently contains only Abbas-authored commits (existing Week 1 commits preserved). Each teammate must contribute and commit under their own identity; do not fabricate.
4. **Student rewrite:** reports, slides, notebook prose and README contain DRAFT/AI-assisted text; the team must verify every number and rewrite in their own words before portal submission.
5. **Final naming/package:** rename to the confirmed LeaderRegID and rebuild at the final pushed commit. Current ZIP uses provisional `F2024AI046`.

### Scientific/technical limitations (documented in reports)

* Five of seven official RDD2022 subsets downloaded; Japan and Norway omitted; only one held-out country (Czech Republic).
* Held-out Czech macro-F1 is only 0.185 (best model); the classifier is not reliable for unseen-country deployment without adaptation.
* Weak image-level labels derived from boxes; non-target legacy damage ignored; some apparent errors may be label noise.
* Pre-trained bases frozen; CPU-only training up to 20 epochs; absolute performance could change with fine-tuning, longer schedules or GPUs.
* Thresholds tuned on in-country validation do not transfer to Czech prevalence (62.1% negatives) and cause precision collapse.
* Classification scope only: no localisation, severity, repair-cost or road-safety determination.
* RDD2022 data/model licence CC BY-SA 4.0; attribution and share-alike terms apply.
* Browser test used Firefox because the Chromium binary was missing system shared libraries; Chrome itself not tested.

---

## 7. Packaging

* **Git:** all project artefacts committed locally in meaningful Abbas-authored commits on `main`; raw datasets under `data/raw/`, per-run `model.keras` checkpoints and submission ZIPs remain git-ignored. The selected model `models/model.keras` is committed for the AI335L deliverable.
* **AI335L ZIP:** generated from `git archive HEAD` at the final local commit by `scripts/build_submission_zip.py` to `reports/submission/AI335L_F2024AI046_Project.zip`; contains `GIT_LINK.txt` (proposed URL + local final commit + NOT YET PUSHED status), full repository snapshot, a root copy of the draft report PDF, code/README/requirements/model/data sample/download script. The ZIP is ignored by Git and must be regenerated after the remote push/final commit.
* **Portal files:** CCP report PDF, CCP notebook, CCP slides and AI335L report PDF are in `reports/submission/`; AI335L executed notebook is in `notebooks/`.
