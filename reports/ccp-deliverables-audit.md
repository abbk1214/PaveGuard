# PaveGuard — CCP deliverables audit (23 Dec 2026)

Scope: the seven-phase CCP deliverables sprint — professional CCP presentation,
reproducible end-to-end notebook, Windows/WSL and Linux launchers, validation
evidence, final ZIP, and this report. Every number below was read from the
actual artefacts or produced by the command named beside it; nothing is
estimated.

**Baseline at Phase 1 (22 Dec 2026):** branch `main`, HEAD
`73627897bfca8a19b87517de1cdb5266a28759e1`, 0 modified files, **0 git
remotes** (no push, no deploy performed at any point).

**Official requirements source:** `/mnt/c/Users/office/Downloads/AI335_CCP_Requirements.pdf`
(3 pages, read in full) — hard cap **≤8 slides**, report ≤12 pp A4 11 pt,
notebook with run instructions, 5 rubric criteria, IEEE ≥8 references
(≥5 research papers), 5-min presentation + 3-min Q&A, filename
`LeaderRegID_CCP_AI335*`, deadline 21-Dec-2026 11:59 PM.

---

## Files created or updated

| File | Bytes | Status |
| --- | ---: | --- |
| `deliverables/PaveGuard_AI335_CCP_Presentation.pptx` | 1,885,762 | created (Phase 2) |
| `notebooks/PaveGuard_End_to_End_Project.ipynb` | 6,985,511 | created (Phase 3, executed) |
| `run_paveguard.bat` | 7,953 | created (Phase 4) |
| `run_paveguard.sh` | 4,196 | created (Phase 4) |
| `deliverables/PaveGuard_CCP_Final_Deliverables.zip` | 9,354,766 | created (Phase 6) |
| `deliverables/MANIFEST.md` | 4,962 | created (Phase 6, generated with sizes/hashes) |
| `scripts/build_ccp_pptx.py` | 20,481 | created (PPTX builder + PIL preview renderer) |
| `scripts/build_end_to_end_notebook.py` | 39,711 | created (notebook generator + `--execute`) |
| `scripts/qa_pptx.py` | 6,698 | created (automated PPTX validator) |
| `scripts/build_ccp_deliverables_zip.py` | 10,903 | created (ZIP builder + verifier) |
| `README.md` | 24,721 | updated — launcher section (setup, usage, config, exit codes, troubleshooting) |
| `reports/ccp-deliverables-audit.md` | — | created (this file) |
| `reports/execution-status.md` | — | updated — sprint entry appended |
| `reports/final-audit.md` | — | updated — deliverables addendum appended |

**Not modified:** `models/*`, `reports/experiments/*`, `src/*`, `app/app.py`,
`tests/*`, `requirements.txt`, `data/*` — frozen experiment evidence and the
selected model are untouched.

---

## Phase 1 — audit findings

* Existing deliverables inventoried before editing: report PDF 10 pp,
  AI335L notebook 23 cells/33 outputs/0 errors, slides PDF 8 pp, proposal
  2 pp, submission ZIP (207 entries, `testzip()` None).
* Official CCP PDF located and read in full (see header) — the ≤8-slide cap
  drove the deck design; reference numbering for the deck was taken from
  `reports/ccp-report.md` so deck and report cite identical sources.
* `python-pptx` was absent → installed **into `.venv` only**
  (`python-pptx==1.0.2`, pip, not a system package). No system package was
  installed at any point.
* Frozen facts re-verified at baseline and again after the sprint:
  thresholds `D00 0.50 / D10 0.30 / D20 0.20 / D40 0.25`;
  `models/model.keras` 17,109,790 bytes,
  SHA-256 `f5b3032121173c5d0cdaf1a72f85e95478abb09b5e2fd76005f070921d93fb93`
  (unchanged after the sprint); 13.26 GB figure traced to
  `data/README.md` (13,264,172,619 bytes); extracted corpus present at
  `data/raw` (2.9 GB).

## Phase 2 — CCP presentation

* **`deliverables/PaveGuard_AI335_CCP_Presentation.pptx` — 8 slides**
  (official cap 8), 16:9, 1,885,762 bytes.
* Content is reused from `build_reports.build_slides()` (which reads the
  committed `comparison.json`, per-run `metrics.json` and the classification
  index) plus three documented additions: objectives bullet (slide 1),
  frozen-preprocessing bullet (slide 4), 8-reference block with DOIs (slide 8).
  Reference numbers match `reports/ccp-report.md` ([1], [16], [17], [21],
  [22], [27], [28], [29]).
* Covers problem, motivation, objectives, scope, dataset, annotations,
  methodology, preprocessing, models, training, evaluation, results,
  requirements, limitations, conclusion, references; states image-level
  multi-label classification explicitly and distinguishes it from object
  detection ("no boxes, no localisation").
* **Automated QA: `scripts/qa_pptx.py` → 11/11 PASS** — ≤8 slides, opens with
  python-pptx, no shape clipped by the canvas, no text overflow (wrapped
  height vs box, real font metrics), every slide has text, 17 required topics
  covered, 8 DOI/arXiv identifiers, 15 numbered references, 4 registration
  IDs, DRAFT disclosed, no prohibited claim.
* **Visual inspection: all 8 slides rendered to PNG and inspected
  individually** (preview renderer reads the *saved* `.pptx` back, so QA
  inspects the real artefact). Two defects found and fixed during the sprint:
  (a) preview text rendered black (colour lookup lost at word-wrap) — fixed
  by threading colour through wrapping; (b) body content top-heavy — fixed
  with vertical centring + adaptive spacing. Evidence PNGs:
  `/tmp/opencode/pptx_preview/slide_01..08.png` (temp, not committed).
* Note: no LibreOffice is installed and no system package was installed, so
  PDF export via an office converter was not used; rendering was done by the
  python-pptx → PIL preview path plus the structural validator.

## Phase 3 — end-to-end notebook

* **`notebooks/PaveGuard_End_to_End_Project.ipynb` — 48 cells
  (24 markdown + 24 code), 6,985,511 bytes.**
* Structure: intro (run instructions + flag table) + **23 sequential
  sections**, verified present in order 1…23 with the exact required titles.
* **Execution: 24/24 code cells executed, 0 errors, 50 outputs**
  (15 of them rendered plots/images), via
  `python scripts/build_end_to_end_notebook.py --execute` (nbclient).
  **Unexecuted cells: 0.**
* What was *not* run, precisely (branch-skips inside executed cells, all
  flag-guarded — these are deliberate, not failures):

| Section | Skipped branch | Flag | Reason |
| --- | --- | --- | --- |
| 8 | re-hash of the whole image corpus | `RUN_NEAR_DUPLICATE_AUDIT=False` | minutes–hours; committed audit JSON is read instead |
| 11–13 | retraining Custom CNN / MobileNetV2 / EfficientNetB0 | `TRAIN=False` | hours on CPU; committed run artefacts are used |
| 16 | threshold re-derivation from validation probabilities | `RE_TUNE_THRESHOLDS=False` | frozen values asserted instead |
| 21 | full test-partition batch inference | `RUN_FULL_BATCH=False` | ran an 8-image batch (2,534 test images available) |
| 23 | Gradio server start | `LAUNCH_GRADIO=False` | would block the kernel; prerequisites validated + command printed |
| 3 | 13.26 GB dataset download | never present in code | instructions-only markdown cell |

  `RUN_TESTS=True` was the only expensive flag left on, and it produced a real
  result: **65 passed, 2 warnings in 33.10 s** inside the notebook.
* Frozen contracts asserted from source, not restated: bilinear resize
  verified by `inspect.getsource` on `decode_image`/`preprocess_image_bytes`;
  four outputs `D00/D10/D20/D40`; thresholds asserted equal across
  `run.json` → `models/thresholds.json` → `model_metadata.json`
  (D00 0.50, D10 0.30, D20 0.20, D40 0.25); model SHA-256 re-hashed and
  matched `model_metadata.json` (`f5b303…93fb93`).
* Real inference executed: single image → `['D00', 'D10']` with probabilities
  D00 0.7824 / D10 0.3893 / D20 0.0893 / D40 0.0134 at the frozen
  thresholds; batch of 8 with per-class accuracy and exact-match printed.
* Validation: nbformat-valid JSON, 0 syntax errors on every code cell
  (plain `compile()`), all 11 referenced committed paths exist, `TRAIN=False`
  default confirmed, no download call anywhere in code.
* Paths are portable: the notebook walks up from the working directory to the
  repo root (runs from `/` repo root or `notebooks/`).

## Phase 4 — launchers

| File | Bytes | Validation performed |
| --- | ---: | --- |
| `run_paveguard.sh` | 4,196 | `bash -n` OK; `--help` exit 0; `--check` exit 0 (project, venv, model, thresholds, app, imports all OK); error paths: missing dir → **2**, non-project dir → **2**, unknown arg → **2**, missing venv → **3**, missing model → **4**; **live start → HTTP 200 on `http://127.0.0.1:7860`**, then stopped (port confirmed closed) |
| `run_paveguard.bat` | 7,953 | pure ASCII + CRLF; executed with the real `cmd.exe` (WSL interop): `--help` → **0**, `--check` with `PAVEGUARD_PROJECT_DIR` (full path through nested WSL into `run_paveguard.sh --check`) → **0 "Validation PASSED"**, bad distro → **4**, bad project path → **5**, derived path → **5**, unknown arg → **2`; **live start served HTTP 200** (browser suppressed with `PAVEGUARD_NO_BROWSER=1` to avoid popping windows) |

* Real bugs found and fixed during testing (evidence the tests are meaningful):
  1. unescaped parentheses inside a parenthesized `echo` block broke cmd
     parsing (`: was unexpected at this time`) → restructured to goto-based
     flow with all echo special characters escaped;
  2. latent `>` redirect inside an echo line → escaped;
  3. derived drive letter was uppercased (`/mnt/C/...` does not exist on
     Linux) → lowercased with a case-insensitive letter loop;
  4. **`wsl.exe` returns `-1` for a missing distro, which `if errorlevel 1`
     does not catch** (signed compare) → every WSL call now captures the code
     and compares against `"0"`, and negative codes normalise to exit 7.
* Configuration documented in both the script headers (`--help`) and the new
  README section: `PAVEGUARD_PROJECT_DIR`, `PAVEGUARD_WSL_DISTRO`,
  `PAVEGUARD_NO_BROWSER`; full exit-code table (0/2/3/4/5/6/7) documented;
  troubleshooting list covers each error message.

## Phase 5 — validation

| Check | Command | Result |
| --- | --- | --- |
| Test suite | `.venv/bin/python -m pytest tests/ -q` | **65 passed, 2 warnings** (14.37 s) |
| App compiles | `.venv/bin/python -m py_compile app/app.py` | OK |
| Dependencies | `.venv/bin/pip check` | No broken requirements found |
| PPTX | `scripts/qa_pptx.py` | **11/11 PASS** (8 slides) |
| Notebook | nbformat validate + per-cell `compile()` + section/flag/path asserts | valid, 48 cells, 0 syntax errors, 24/24 executed, 0 error outputs |
| Launchers | `bash -n`, `cmd.exe` case matrix (12 cases total) | all exit codes as documented |
| Model artefacts | `sha256sum models/thresholds.json` / `model.keras` | thresholds frozen values; SHA-256 `f5b303…93fb93` **unchanged** |
| Experiment files | `git status --porcelain` | only new deliverables/scripts + README/report docs; **no model, threshold, split, metric or source change** |
| Docs match implementation | README launcher section vs both scripts | exit codes, flags, error messages and paths cross-checked against the scripts |
| Browser QA | Playwright/Firefox against the launcher-started server | **29/29 checks passed** — desktop 1440 + mobile 390, gallery/upload/invalid-upload/clear/3× re-inference, threshold markers, all-zero wording, **no page or console errors, no horizontal overflow** |

Environment notes: Firefox-only browser QA (Chromium headless shell lacks
`libnspr4.so`); Chrome DevTools MCP unavailable (Chrome not installed); no
LibreOffice (see Phase 2 note). The one known non-project console 404
(`upload_progress?upload_id=undefined`, Gradio 5.49.1, reproduced in a vanilla
Gradio app) remains whitelisted.

## Phase 6 — packaging

**`deliverables/PaveGuard_CCP_Final_Deliverables.zip` — 9,354,766 bytes,
SHA-256 `3df46438e9864ab79c53c6f7570795563c72cfbfb8ad6c7c1dbb1f3097a742b6`.**

8 entries under one top-level folder (uncompressed total 11,710,428 bytes):

| Entry | Bytes |
| --- | ---: |
| `PaveGuard_AI335_CCP_Presentation.pptx` | 1,885,762 |
| `PaveGuard_End_to_End_Project.ipynb` | 6,985,511 |
| `run_paveguard.bat` | 7,953 |
| `run_paveguard.sh` | 4,196 |
| `README.md` | 24,721 |
| `requirements.txt` | 1,060 |
| `F2024AI046_CCP_AI335.pdf` (CCP report, official filename convention) | 2,796,263 |
| `MANIFEST.md` (sizes + SHA-256 + validation evidence, generated) | 4,962 |

Verification: `unzip -t` → **"No errors detected in compressed data"**;
`zipfile.testzip()` → **`None`**; entry count/size/prefix assertions passed;
exclusion assertions passed (no `.venv/`, `.git/`, `data/raw/`, caches,
checkpoints, temp files; the superseded `F2024AI046_CCP_AI335_slides.pdf` is
excluded as a duplicate of the new `.pptx`); **extracted copy re-opened
independently** — pptx → 8 slides, ipynb → 48 cells nbformat-valid, all
files present at expected sizes. No repository file was deleted to build the
package; `deliverables/` now contains only the three intended artefacts.

## Blockers and remaining manual steps

**Blockers (need a user/team decision — no action taken):**

1. **No remote repository / no push** (pre-existing): 0 remotes configured,
   no push, no deploy performed; `GIT_LINK.txt` stays *NOT YET PUSHED* until
   explicit authorization.
2. **Official deadline was 21-Dec-2026 11:59 PM**; this audit is dated
   23-Dec-2026, so the deadline has passed and the requirements PDF states no
   late submission. Submitting these deliverables now is a matter for the
   team/instructor — recorded here, not acted on.
3. **Student rewrite required:** all deck/report/notebook prose is marked
   DRAFT; the rubric states AI-generated text scores F. The team must rewrite
   in its own words and re-verify every number before submitting.

**Remaining manual steps:**

1. **One real Windows double-click run of `run_paveguard.bat`** — logic,
   exit codes and the server start were verified through `cmd.exe` under
   WSL interop (including a live HTTP 200), but the interop session blocks on
   `start` where a normal Windows console returns immediately; the new-window
   + browser-open UX should get one visual confirmation on the student's
   Windows machine (`PAVEGUARD_NO_BROWSER=1` available while checking).
2. **Team confirmation of the three contribution rows** (roster and
   registration IDs are already in the deliverables).
3. Optional, not required: recording the demo video, bundling original paper
   PDFs (accepted as not bundled), any push/remote setup if the instructor
   requires it.

**Preservation statement:** frozen preprocessing (decode → bilinear 128 →
float32 [0,255]), the four outputs, the four thresholds, `models/model.keras`
(SHA-256 `f5b303…93fb93`), all `reports/experiments/*` results and Git
history are unchanged. No metric, citation, result or contribution was
invented anywhere in this sprint; every reported number comes from the
committed artefacts or from a command executed during this audit.
