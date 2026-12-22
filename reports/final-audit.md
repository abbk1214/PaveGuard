# PaveGuard — final correction & delivery audit

**Audit date:** 19 Dec 2026 (pre-deadline, local repository)
**Deadline:** 21 Dec 2026, 11:59 PM
**Framework:** TensorFlow 2.22.0 (CPU wheel), Keras 3.16.0, Python 3.12
**Pre-audit Git state:** branch `main`, HEAD `45e83f7198311b02b5f2a745014b7c213d31fbac`, 11 commits, clean tree, **no remote configured**.
**Sprint Git state (19 Dec 2026):** branch `main`, HEAD `78caffaf45b8d47637d85c8160887dc9a00bff07`, 13 commits at sprint start; the final academic authoring & presentation sprint was committed on top as new commits only (identity Abbas; no push, no history rewrite).
**Status:** corrections **and** the final academic authoring/presentation sprint applied and verified; **submission remains BLOCKED on remote/push authorization and student rewrite of DRAFT prose.** The former four-member commit blocker was cleared on a user-reported instructor clarification (see §D-1). Nothing has been pushed or deployed.
**CCP deliverables addendum (23 Dec 2026):** the seven-phase deliverables sprint (presentation `.pptx`, executed end-to-end notebook, Windows/WSL + Linux launchers, validation, final ZIP) is complete and verified — see §G and `reports/ccp-deliverables-audit.md`. Git state at that sprint's start: HEAD `73627897bfca8a19b87517de1cdb5266a28759e1`, 0 modified, 0 remotes; still nothing pushed or deployed.

All checks below were executed with observed output. Nothing is marked verified without evidence.

---

## A. Corrections made in this audit

| # | Correction | Detail | Files |
| ---: | --- | --- | --- |
| 1 | **R1 reporting error (P0)** | `comparison_row` combined truthy `"yes"/"no"` strings with Python `and`, so only the **last** operand was rendered: MobileNetV2 and EfficientNetB0 showed `R1 yes` although macro-F1 0.622/0.624 < 0.65 (min-class-F1 check was the last operand and passed). Replaced with a boolean `all_mark()` conjunction. Regenerated report + PDF: **all three candidates now read `R1 no`** (R2: MobileNetV2/EfficientNetB0 yes, Custom CNN no; R3 all no; R4 all yes). `reports/experiments/comparison.md` (per-column) and the slides were already correct and were re-verified. Frozen thresholds and experiment results were **not** touched; no training was re-run. | `scripts/build_reports.py`, `reports/ccp-report.md`, `reports/submission/F2024AI046_CCP_AI335.pdf` |
| 2 | **Team metadata (confirmed roster)** | Abbas `F2024AI046` (Group Leader; sole developer/committer; GitHub `abbk1214`), Abdul Rafey `F2024AI047`, Hamza Rehan `F2024AI019`, Muhammad Ahmad `F2024AI009`; `LeaderRegID = F2024AI046`. Placeholders replaced in both reports, slides, notebook header, README, proposal (+ rebuilt 2-page PDF), compliance matrix and execution status. No GitHub usernames were invented for teammates. | `scripts/build_reports.py`, `scripts/build_notebooks.py`, `README.md`, `reports/proposal.md/.pdf`, `reports/compliance-matrix.md`, `reports/execution-status.md`, regenerated reports/notebooks/PDFs |
| 3 | **Contribution honesty** | Contribution tables now state verified repository evidence only: Abbas = sole author of every commit (code, experiments, tests, documentation, packaging); the other three rows read `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]`. The sole-committer situation is documented in both reports, README, proposal and this audit — no commits were fabricated, no identities simulated, no history rewritten. The team reports an instructor clarification that one member may perform the implementation and make the commits (user-reported approval, §D-1). | report/notebook generators, `README.md`, `reports/proposal.md`, `reports/compliance-matrix.md` |
| 4 | **Literature wording** | Corrected to **"26 scholarly literature entries, including at least 21 conservative qualifying research papers"** everywhere (rows 1 data article, 19/20 book chapters, 25 review, 26 perspective/editorial are entries but not strict research papers). Added explicit statement that **no paper PDFs are bundled** — DOI/stable publisher links only, no paywalled redistribution. | `reports/research/literature-table.md`, `verified-references.md`, `literature-matrix.{md,csv,xlsx,docx}` (regenerated), `README.md`, `reports/compliance-matrix.md`, `reports/execution-status.md` |
| 5 | **Hash-method wording** | "dHash" → **16×16 average-hash (aHash)** and "8×8 NCC" → **64×64 grayscale NCC**, matching `paveguard.dataset_audit.perceptual_hash` / `normalised_cross_correlation` and the committed split policy (Hamming ≤ 8, NCC ≥ 0.75). | `README.md`, `scripts/build_reports.py` (dataset section + slides), regenerated report/PDF/slides |
| 6 | **Dataset/technical claim statements** | Added: China_MotorBike ≈ **10%** of the downloaded corpus with **no motorcycle-specific evaluation** (model not proven motorcycle-specific); **all-zero output ≠ clean/undamaged/safe**; Gradio demo is **local-only**. Verified: no Pakistan/GPS/severity/repair-cost/safety/field-deployment/SSA claims; RDD2022 official figures (47,420 images, 38,385 train, 9,035 test, 55,007 instances, six countries, Figshare DOI `10.6084/m9.figshare.21431547.v1`, CC BY-SA 4.0) and all corpus/split counts match the committed manifest. | report generators, `README.md`, regenerated reports |
| 7 | **Near-duplicate / leakage audit (new)** | Reproducible audit re-deriving split evidence from the image corpus with the *same* functions/thresholds as `scripts/build_split_manifest.py`. See §B for results and §E for artefacts. Honest limitations stated: scene grouping is reconstructed (RDD2022 has no sequence IDs), five of seven subsets only — passing is not proof the dataset is leakage-free. | `scripts/audit_near_duplicates.py`, `reports/research/near-duplicate-audit.{json,md}` |
| 8 | **Final academic authoring & presentation sprint (19 Dec)** | Proposal rewritten to the course template (§1–10, future tense, clearly marked project update, 10 IEEE refs, DRAFT footer + page numbers, hard 2-page cap). Numbered table captions added: CCP Tables 1–10, AI335L Tables 1–6; cross-reference `Table 4 reports` → `Table 5 reports` fixed. Slides restructured to the recommended 8-slide narrative (header kicker, bold lead-ins, one idea per slide, real charts, speaker notes). Dense comparison tables: content-measured column widths + automatic font step-down — no mid-token wraps. All PDFs verified WinAnsi-only (one slide `→` replaced). CCP §2 now states the evidence base with the approved literature wording. Frozen results untouched; no training re-run. | `scripts/build_reports.py`, `scripts/report_pdf.py`, `scripts/build_proposal_pdf.py`, `reports/proposal.md/.pdf`, regenerated reports/slides/PDFs |
| 9 | **Interactive demo engineering sprint (20–21 Dec)** | Gradio demo rebuilt into a professor-ready workflow with real EfficientNetB0 inference. UI: workflow steps, four probability bars (raw probability + dashed threshold marker + text status badge — colour never the sole signal), ground-truth panel kept separate from the model prediction with an explicit agreement note, measured inference time with honest latency notes, frozen-thresholds Model information panel, Limitations disclaimer, `analytics_enabled=False`. Gallery: 8 real RDD2022 images (5 committed samples labelled from `MANIFEST.json` + 3 difficult/held-out examples from `failure_cases.json`), referenced in place, labels never invented. Upload flow defect fixed: input changed from `gr.Image` to `gr.File` + `on_upload()` validation because Gradio's Image preprocessing raised `PIL.UnidentifiedImageError` before the app handler ran (red error toasts + stale results on invalid files); stale ground truth reset on every new selection; gallery `preview=False` so the grid stays clickable. Error handling: empty/missing/oversized/non-image inputs return friendly messages with no bars and no fabricated prediction; no filesystem paths or tracebacks in the UI; unexpected errors log to the serving console only; model-load failure shows a banner and disables Analyze. Frozen model, thresholds, preprocessing and protocol untouched; no retraining. | `app/app.py`, `tests/test_app_demo.py`, `app/README.md`, `README.md`, `reports/execution-status.md` |

---

## B. Verification (commands and observed results)

| Check | Command / method | Observed result | Verdict |
| --- | --- | --- | --- |
| Unit tests | `.venv/bin/python -m pytest tests/ -q` | **48 passed, 1 warning in 13.18 s** (pre-demo); re-run after the demo sprint → **65 passed, 2 warnings in 33.27 s** (17 new `tests/test_app_demo.py`: real model inference, gallery annotation records, exact all-zero wording, frozen threshold/class-order preservation, invalid inputs, error sanitisation) | PASS |
| Demo browser QA | Playwright 1.64.1 + Firefox against `python app/app.py` at 1440×1000 and 390×844 (`/tmp/opencode/demo_qa/qa_demo.js`) | **29/29 checks passed**: page load, header/limitations/model-info panels, 8-thumbnail gallery, gallery select + preview, four probability rows with threshold markers and text badges, ground truth separated from prediction, upload workflow, invalid upload (friendly message, 0 bars, no error toast, no filesystem path/traceback), Clear, 3 consecutive re-inferences, no page JS errors, no console errors (one Gradio-5.49.1 `upload_progress` 404 whitelisted — reproduced in a minimal vanilla Gradio app, not project code), no horizontal overflow at either viewport incl. with results rendered | PASS |
| Demo consistency | app probabilities vs recorded `failure_cases.json` for the three difficult gallery images | match within **0.0055** | PASS |
| Demo performance (measured, this machine, CPU) | instrumented inference loop; `tensorflow-cpu==2.22.0`, GPU devices `[]` | model load **1.44 s**; first inference **319.6 ms** (one-off tracing); steady n=24 mean **229.5 ms** (median 227.5, min 222.2, max 263.6); 4000×3000 image **269.2 ms**; 50 cached `load_bundle()` calls **0.0 ms** total; peak RSS **877 MB** | PASS |
| Syntax | `.venv/bin/python -m py_compile scripts/*.py src/paveguard/*.py src/paveguard/classification/*.py app/*.py` | exit 0, no errors | PASS |
| Dependencies | `.venv/bin/pip check` | `No broken requirements found.` | PASS |
| CCP report R1 fix | `grep` on regenerated `reports/ccp-report.md` | rows: Custom CNN `R1 no`, MobileNetV2 `R1 no`, EfficientNetB0 `R1 no`; R2/R3/R4 as per frozen results | PASS |
| PDF pages / DRAFT / roster | `pypdf` extraction | CCP **10 pp** (≤12), AI335L **6 pp** (≤8), slides **8 pp** (≤8), proposal **2 pp** (≤2); DRAFT on every page (10/6/8/2); roster names + 4 registration IDs present in all four; `"R1 yes"` absent; **0** non-WinAnsi/replacement glyphs | PASS |
| Captions & cross-references | `pypdf` extraction | CCP **Table 1–10** captions present, AI335L **Table 1–6** captions present; Figure 1–3 captions in both reports; `Table 5 reports` present, stale `Table 4 reports` absent | PASS |
| Proposal template compliance | `pypdf` extraction + renderer cap | All 10 template headings present; clearly marked project-update paragraph; 10 IEEE refs; DRAFT footer + `Page 1`/`Page 2`; future tense; hard 2-page fail passed | PASS |
| Visual QA (rasterised) | `pypdfium2` render of every slide (1–8) and report/proposal pages to PNG in `/tmp/opencode/qa/` | No overflow, clipping or overlap; dense tables wrap at spaces only (`EfficientNetB0`, `MobileNetV2`, `Epochs` intact); kicker/bold-lead-in hierarchy renders; charts and failure figure display correctly; footers/legends legible | PASS |
| Notebooks | `scripts/build_notebooks.py --execute` | `PaveGuard_AI335L_Project.ipynb` 23 cells / **33 outputs / 0 errors**; `F2024AI046_CCP_AI335.ipynb` 23 cells / **33 outputs / 0 errors** (rebuilt 19 Dec after the generator change); roster present, no stale R1 claim | PASS |
| Model integrity | `stat` + SHA-256 vs `models/model_metadata.json` | **17,109,790 bytes (16.317 MB)**; SHA-256 `f5b3032121173c5d0cdaf1a72f85e95478abb09b5e2fd76005f070921d93fb93` == metadata | PASS |
| Near-duplicate audit | `scripts/audit_near_duplicates.py --root data/raw/RDD2022 --manifest reports/research/split-manifest.json` | 19,718 images examined; **1** byte-identical duplicate (dropped: `United_States/train/images/United_States_003917.jpg`); **25,873** aHash candidate pairs (Hamming ≤ 8); **25,213** NCC-verified at 64×64 ≥ 0.75 (**660** rejected); 386 → **380** multi-member clusters after confirmation; **0 cross-partition near-duplicate pairs** across train/val/test/held-out; deterministic re-run reproduced identical counts | PASS |
| Literature exports | `export_literature_matrix.py`, `export_literature_table.py` | 29 rows parsed (26 in-window + 3 outside-window); `.csv/.md/.xlsx/.docx` regenerated with corrected wording | PASS |
| Proposal PDF | `build_proposal_pdf.py` + `pypdf` | **2 pages** (limit 2) with confirmed roster | PASS |
| Git safety (pre-state) | `git status --short`, `git log` | 11 pre-existing commits preserved; no reset/rebase/amend/force; no remote; identity Abbas only | PASS |
| Submission ZIP | `scripts/build_submission_zip.py` after the correction commit, then `zipfile.testzip()` | **PASS** — `testzip()` None, 207 entries, `GIT_LINK.txt` = `17b4fa2…` + NOT YET PUSHED (details in §B addendum) | PASS |

### §B addendum — post-commit ZIP verification

Run after the correction commit (`17b4fa2`) with `scripts/build_submission_zip.py`:

* `zipfile.testzip()` → **`None`** (no corrupt entries), **207 entries**.
* Snapshot exported from local commit **`17b4fa2e860d104e5726b41b57c7b742fd511e53`** (correction commit), no remote.
* `GIT_LINK.txt` inside the ZIP records the proposed URL `https://github.com/abbk1214/paveguard-road-damage-detection.git`, that commit ID, and **NOT YET PUSHED** — honest status, no remote exists.
* Key contents verified present: root copy of `F2024AI046_AI335L_Report.pdf`, all four submission PDFs, `models/model.keras`, `README.md`, `requirements.txt`.
* The ZIP is rebuilt once more at the final commit of this audit (this addendum's own commit) so the snapshot matches final `HEAD`; entry count is unchanged (207 — no files added). Exact byte size of that final rebuild is reported in the delivery report (§16), because recording it here would change the file and thus the ZIP again.

**Verdict: PASS** (ZIP integrity, inventory and honest `GIT_LINK.txt` confirmed).

---

## C. Compliance matrix

Statuses used: **PASS · FAIL · PARTIAL · NOT VERIFIED · BLOCKED** (plus DRAFT where the artefact exists but needs student rewrite).

| Requirement | Status | Evidence | Remaining issue |
| --- | --- | --- | --- |
| CCP report ≤ 12 pages | PASS | `F2024AI046_CCP_AI335.pdf` = 10 pp (pypdf) | — |
| CCP slides ≤ 8 | PASS | `F2024AI046_CCP_AI335_slides.pdf` = 8 pp | — |
| AI335L report ≤ 8 pages | PASS | `F2024AI046_AI335L_Report.pdf` = 6 pp | — |
| All 4 names + reg IDs on title page / contribution table | PARTIAL | Confirmed roster on both report covers, slides and README; 4-row contribution tables | 3 teammate contribution rows unverified — team must confirm honestly |
| ≥4 measurable requirements + ≥2 conflicts, frozen before training | PASS | `reports/research/ccp-protocol.md` (16 Dec 2026) | — |
| ≥3 candidate architectures, same split, fixed seeds | PASS | Custom CNN / MobileNetV2 / EfficientNetB0, seed 20241208 (+7/19 replicates) | — |
| TensorFlow/Keras `tf.keras.Sequential` implementation | PASS | `src/paveguard/classification/`; verified `Sequential`, output `(None, 4)` | — |
| R1–R4 statuses reported accurately | PASS | All occurrences audited; `R1 no` for all three candidates; prose matches frozen results | — |
| ≥5 genuine failure cases | PASS | 6 inspected in report, 12 saved with images/probabilities/ground truth | — |
| References ≥8 IEEE incl. ≥5 research papers | PASS | 29 IEEE refs; 26 scholarly entries incl. ≥21 conservative qualifying research papers; DOI links only | — |
| Near-duplicate/leakage evidence | PASS | `near-duplicate-audit.{json,md}` — 10 evidence items, 0 cross-partition pairs | Reconstructed scene grouping (no sequence IDs) and 5/7 subsets are stated limitations; not proof of a leakage-free dataset |
| Model ≤ 50 MB (AI335L) / ≤ 25 MB (R4) | PASS | `models/model.keras` 16.317 MB, checksum matches metadata | — |
| Executed notebook, 0 errors, run instructions | PASS | Both notebooks rebuilt with `--execute`; 0 error outputs | DRAFT prose |
| Working demo | PASS | Local Gradio app browser-tested (Firefox/Playwright): valid inference, invalid inputs rejected, 0 overflow at 390 px | Optional ≤3 min demo **video not recorded** (NOT VERIFIED) |
| ZIP `AI335L_LeaderRegID_Project.zip` with `GIT_LINK.txt` | PARTIAL | Built as `AI335L_F2024AI046_Project.zip` (LeaderRegID confirmed = F2024AI046); `GIT_LINK.txt` = proposed URL + local commit + **NOT YET PUSHED** | Cannot record a real remote URL/final commit until a push is authorized |
| Commits / contribution arrangement | All 4 named; contributions honest | All 12 local commits are Abbas-authored; the team reports an instructor clarification that one member may implement and commit (user-reported approval, §D-1); 3 contribution rows honestly marked unverified | RESOLVED (user-reported instructor approval; contribution rows still to be confirmed by team) |
| Remote repository / pushed final commit | **BLOCKED** | No remote configured; nothing pushed or deployed | Requires explicit user authorization |
| Student review & rewrite of DRAFT prose | **BLOCKED** | Every page/section carries DRAFT markers | Students must rewrite reports/slides/notebook prose in their own words |
| Original paper PDFs attached | **FAIL (accepted)** | Only DOI/stable links included; paywalled full texts cannot be redistributed | Documented; not claimed anywhere |

---

## D. Blockers and cleared items

1. **Four-member commit arrangement — CLEARED (user-reported).** The team reports that the instructor has explicitly confirmed one member may perform the project implementation and make the commits; all four members are not required to contribute commits. This is recorded as **user-reported approval only** — no written instructor evidence (name, date, email or authorization document) is held in this repository, and none is claimed. Contribution rows for the three non-committers remain honestly unverified and must still be confirmed by the team; no commits were or will be fabricated.
2. **Instructor access (conditional).** If the repository will be private, the brief asks for the instructor to be added as a collaborator; the instructor's GitHub handle is unknown and is not invented. Visibility must not be changed without authorization.
3. **No remote repository / no push.** Proposed URL `https://github.com/abbk1214/paveguard-road-damage-detection.git` is a proposal, not proof of existence. `GIT_LINK.txt` must keep stating **NOT YET PUSHED** until a real, authorized push succeeds; then rebuild the ZIP.
4. **Student authorship.** Reports, slides and notebooks are DRAFT/AI-assisted. The team must verify every number and rewrite the prose themselves before submission; draft markers must not be removed as a shortcut.
5. **Leakage-audit evidence limits.** The audit is complete and found 0 cross-partition pairs, but scene grouping is *reconstructed* from perceptual hashes (RDD2022 publishes no sequence/video identifiers) and only five of seven subsets were downloaded. Near-duplicates outside the hash threshold would be missed. The repository therefore does **not** claim a leakage-free dataset.
6. **Original paper PDFs unavailable.** Full texts of paywalled cited papers are not bundled; only verified DOI/stable links are included, and nothing claims PDFs are attached.

---

## E. Final artefact inventory

| Artefact | Path | Size (bytes) | Note |
| --- | --- | ---: | --- |
| CCP report (DRAFT) | `reports/submission/F2024AI046_CCP_AI335.pdf` | 2,796,263 | 10 pages, DRAFT every page, Tables 1–10 captioned |
| AI335L report (DRAFT) | `reports/submission/F2024AI046_AI335L_Report.pdf` | 2,776,489 | 6 pages, DRAFT every page, Tables 1–6 captioned |
| CCP slides (DRAFT) | `reports/submission/F2024AI046_CCP_AI335_slides.pdf` | 2,840,677 | 8 slides, DRAFT, kicker/bold-lead-in hierarchy, speaker notes |
| CCP notebook (executed) | `reports/submission/F2024AI046_CCP_AI335.ipynb` | 6,784,204 | 23 cells, 33 outputs, 0 errors |
| AI335L notebook (executed) | `notebooks/PaveGuard_AI335L_Project.ipynb` | 6,784,176 | 23 cells, 33 outputs, 0 errors |
| Selected model | `models/model.keras` | 17,109,790 | SHA-256 `f5b3032121173c5d0cdaf1a72f85e95478abb09b5e2fd76005f070921d93fb93` (matches metadata) |
| Near-duplicate audit (JSON) | `reports/research/near-duplicate-audit.json` | 4,371,037 | SHA-256 `e2ad7b1534450bb355a3369c1ba1d82faa8039093999dd977df537c94af3c0f3` |
| Near-duplicate audit (MD) | `reports/research/near-duplicate-audit.md` | 72,956 | human-readable summary |
| Near-duplicate audit script | `scripts/audit_near_duplicates.py` | — | re-runnable; command in the MD |
| Report sources | `reports/ccp-report.md` (39,808 B), `reports/ai335l-report.md` (18,071 B) | | generated by `scripts/build_reports.py` |
| Proposal (2 pp) | `reports/proposal.pdf` | 12,872 | course template §1–10, future tense, marked update, 10 IEEE refs, DRAFT footer |
| Literature package | `reports/research/literature-table.{md,xlsx,docx}`, `literature-matrix.{md,csv}`, `verified-references.md` | | 26 entries / ≥21 conservative papers, DOI links only |
| Frozen protocol | `reports/research/ccp-protocol.md` | | unchanged (16 Dec 2026) |
| Split manifest | `reports/research/split-manifest.json` | | SHA-256 recorded inside the audit JSON |
| Compliance / status | `reports/compliance-matrix.md`, `reports/execution-status.md`, `reports/final-audit.md` | | this document |
| Submission ZIP | `reports/submission/AI335L_F2024AI046_Project.zip` | rebuilt at final HEAD (size reported in delivery report) | `testzip()` None, 207 entries; `GIT_LINK.txt` = local commit + **NOT YET PUSHED**; git-ignored; rebuilt from the final commit (see §B addendum) |

---

## F. Submission readiness

**Technically verified (evidence in §B):** tests, syntax, dependencies, R1–R4 reporting accuracy, PDF page limits and DRAFT markers, executed notebooks, model size/checksum, near-duplicate/leakage audit (0 cross-partition pairs), literature exports, proposal page limit, Git history intact with no push.

**Documentally verified:** confirmed 4-member roster and LeaderRegID in all deliverables; literature wording; hash-method wording; dataset/technical claim statements; contribution tables honest about the sole-committer reality; DRAFT markers preserved.

**Presentation sprint verified (19 Dec, §A-8 / §B):** numbered table captions in both reports, corrected table cross-reference, recommended 8-slide structure with visual hierarchy and speaker notes, template-compliant 2-page proposal with marked project update, WinAnsi-safe glyphs in all four PDFs, and rasterised visual QA of every slide plus key report/proposal pages (no overflow, no mid-token table wraps).

**Course-compliance blockers (must be resolved by the team):**
1. remote repository creation/push (explicit authorization required; `GIT_LINK.txt` stays NOT YET PUSHED until then);
2. student rewrite of all DRAFT prose and verification of every number.

**Cleared on user-reported approval:** the four-member commit requirement — the team reports the instructor confirmed one member may implement and commit (no written evidence held; contribution rows still to be confirmed by the team).

**User actions still required:** see §D and the delivery report's "Next user actions".

**Overall:** the project is **technically accurate, internally consistent and evidence-backed**. Remaining unmet items: pushed remote (authorization required) and student-authored final prose (DRAFT markers retained); the four-member commit concern is cleared on user-reported instructor approval.

---

## G. CCP deliverables addendum (23 Dec 2026)

Full per-phase detail, evidence tables and the complete blocker list: `reports/ccp-deliverables-audit.md`.

**Created / updated (exact sizes):**

| Artefact | Path | Bytes |
| --- | --- | ---: |
| CCP presentation (8 slides, cap 8) | `deliverables/PaveGuard_AI335_CCP_Presentation.pptx` | 1,885,762 |
| End-to-end notebook (48 cells, executed) | `notebooks/PaveGuard_End_to_End_Project.ipynb` | 6,985,511 |
| Windows/WSL launcher | `run_paveguard.bat` | 7,953 |
| Linux/WSL launcher | `run_paveguard.sh` | 4,196 |
| Final deliverables ZIP | `deliverables/PaveGuard_CCP_Final_Deliverables.zip` | 9,354,766 |
| Generated manifest (sizes + SHA-256 + validation) | `deliverables/MANIFEST.md` | 4,962 |
| PPTX builder + preview renderer | `scripts/build_ccp_pptx.py` | 20,481 |
| Notebook generator (`--execute`) | `scripts/build_end_to_end_notebook.py` | 39,711 |
| PPTX validator | `scripts/qa_pptx.py` | 6,698 |
| ZIP builder + verifier | `scripts/build_ccp_deliverables_zip.py` | 10,903 |
| Launcher docs (setup/usage/config/troubleshooting) | `README.md` | 24,721 |
| Deliverables audit (this sprint's full report) | `reports/ccp-deliverables-audit.md` | — |

**Verification summary (observed output):**

* Slide count **8** (official ≤8); `scripts/qa_pptx.py` **11/11 PASS**; all 8 slides rendered to PNG and individually inspected (2 preview defects found and fixed).
* Notebook: **48 cells = 24 markdown + 24 code**; **executed 24/24 code cells with 0 errors**, 50 outputs; **unexecuted cells: 0**; expensive branches skipped only by design flags (`TRAIN`, near-dup re-hash, full batch, re-tune, Gradio launch — each recorded with its flag and reason in the audit).
* Tests: `pytest tests/ -q` → **65 passed, 2 warnings** (14.37 s; also 65 passed inside the notebook); `py_compile app/app.py` → OK; `pip check` → clean.
* QA evidence: PPTX **11/11**; Playwright/Firefox on the launcher-started server **29/29** (desktop + mobile, no console/page errors, no overflow); launcher CLI matrix — sh exits 0/2/3/4, bat (real `cmd.exe`) exits 0/0/4/5/5/2; **both launchers produced a live HTTP 200**.
* Frozen artefacts unchanged: `models/model.keras` SHA-256 `f5b3032121173c5d0cdaf1a72f85e95478abb09b5e2fd76005f070921d93fb93`; thresholds D00 0.50 / D10 0.30 / D20 0.20 / D40 0.25; `git status` shows no model, experiment, source or test change.
* ZIP integrity: **SHA-256 `3df46438e9864ab79c53c6f7570795563c72cfbfb8ad6c7c1dbb1f3097a742b6`**, 8 entries (11,710,428 B uncompressed), `unzip -t` → *No errors detected*, `zipfile.testzip()` → `None`, exclusion assertions passed, extracted copy re-opened (pptx 8 slides, ipynb 48 cells).

**Blockers unchanged plus two new:** remote/push authorization; student rewrite of DRAFT prose; **official deadline (21 Dec 2026) has passed** (late-submission handling is an instructor decision); **one manual Windows double-click run of `run_paveguard.bat`** (logic and a live server start verified via `cmd.exe` under WSL interop; the normal-console `start`/browser UX not observable from this environment).

**Not done, by rule:** no push, no deploy, no destructive cleanup, no system package install, no change to frozen model/thresholds/preprocessing/experiment results, no fabricated metric or citation.
