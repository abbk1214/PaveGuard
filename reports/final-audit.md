# PaveGuard — final correction & delivery audit

**Audit date:** 19 Dec 2026 (pre-deadline, local repository)
**Deadline:** 21 Dec 2026, 11:59 PM
**Framework:** TensorFlow 2.22.0 (CPU wheel), Keras 3.16.0, Python 3.12
**Pre-audit Git state:** branch `main`, HEAD `45e83f7198311b02b5f2a745014b7c213d31fbac`, 11 commits, clean tree, **no remote configured**.
**Status:** corrections applied and verified; **submission remains BLOCKED on the four-member commit requirement, remote/push authorization and student rewrite of DRAFT prose.** Nothing has been pushed or deployed.

All checks below were executed with observed output. Nothing is marked verified without evidence.

---

## A. Corrections made in this audit

| # | Correction | Detail | Files |
| ---: | --- | --- | --- |
| 1 | **R1 reporting error (P0)** | `comparison_row` combined truthy `"yes"/"no"` strings with Python `and`, so only the **last** operand was rendered: MobileNetV2 and EfficientNetB0 showed `R1 yes` although macro-F1 0.622/0.624 < 0.65 (min-class-F1 check was the last operand and passed). Replaced with a boolean `all_mark()` conjunction. Regenerated report + PDF: **all three candidates now read `R1 no`** (R2: MobileNetV2/EfficientNetB0 yes, Custom CNN no; R3 all no; R4 all yes). `reports/experiments/comparison.md` (per-column) and the slides were already correct and were re-verified. Frozen thresholds and experiment results were **not** touched; no training was re-run. | `scripts/build_reports.py`, `reports/ccp-report.md`, `reports/submission/F2024AI046_CCP_AI335.pdf` |
| 2 | **Team metadata (confirmed roster)** | Abbas `F2024AI046` (Group Leader; sole developer/committer; GitHub `abbk1214`), Abdul Rafey `F2024AI047`, Hamza Rehan `F2024AI019`, Muhammad Ahmad `F2024AI009`; `LeaderRegID = F2024AI046`. Placeholders replaced in both reports, slides, notebook header, README, proposal (+ rebuilt 2-page PDF), compliance matrix and execution status. No GitHub usernames were invented for teammates. | `scripts/build_reports.py`, `scripts/build_notebooks.py`, `README.md`, `reports/proposal.md/.pdf`, `reports/compliance-matrix.md`, `reports/execution-status.md`, regenerated reports/notebooks/PDFs |
| 3 | **Contribution honesty** | Contribution tables now state verified repository evidence only: Abbas = sole author of every commit (code, experiments, tests, documentation, packaging); the other three rows read `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]`. The **unmet four-member commit requirement** is documented as an explicit compliance gap in both reports, README, proposal and this audit — no commits were fabricated, no identities simulated, no history rewritten. | report/notebook generators, `README.md`, `reports/proposal.md`, `reports/compliance-matrix.md` |
| 4 | **Literature wording** | Corrected to **"26 scholarly literature entries, including at least 21 conservative qualifying research papers"** everywhere (rows 1 data article, 19/20 book chapters, 25 review, 26 perspective/editorial are entries but not strict research papers). Added explicit statement that **no paper PDFs are bundled** — DOI/stable publisher links only, no paywalled redistribution. | `reports/research/literature-table.md`, `verified-references.md`, `literature-matrix.{md,csv,xlsx,docx}` (regenerated), `README.md`, `reports/compliance-matrix.md`, `reports/execution-status.md` |
| 5 | **Hash-method wording** | "dHash" → **16×16 average-hash (aHash)** and "8×8 NCC" → **64×64 grayscale NCC**, matching `paveguard.dataset_audit.perceptual_hash` / `normalised_cross_correlation` and the committed split policy (Hamming ≤ 8, NCC ≥ 0.75). | `README.md`, `scripts/build_reports.py` (dataset section + slides), regenerated report/PDF/slides |
| 6 | **Dataset/technical claim statements** | Added: China_MotorBike ≈ **10%** of the downloaded corpus with **no motorcycle-specific evaluation** (model not proven motorcycle-specific); **all-zero output ≠ clean/undamaged/safe**; Gradio demo is **local-only**. Verified: no Pakistan/GPS/severity/repair-cost/safety/field-deployment/SSA claims; RDD2022 official figures (47,420 images, 38,385 train, 9,035 test, 55,007 instances, six countries, Figshare DOI `10.6084/m9.figshare.21431547.v1`, CC BY-SA 4.0) and all corpus/split counts match the committed manifest. | report generators, `README.md`, regenerated reports |
| 7 | **Near-duplicate / leakage audit (new)** | Reproducible audit re-deriving split evidence from the image corpus with the *same* functions/thresholds as `scripts/build_split_manifest.py`. See §B for results and §E for artefacts. Honest limitations stated: scene grouping is reconstructed (RDD2022 has no sequence IDs), five of seven subsets only — passing is not proof the dataset is leakage-free. | `scripts/audit_near_duplicates.py`, `reports/research/near-duplicate-audit.{json,md}` |

---

## B. Verification (commands and observed results)

| Check | Command / method | Observed result | Verdict |
| --- | --- | --- | --- |
| Unit tests | `.venv/bin/python -m pytest tests/ -q` | **48 passed, 1 warning in 13.18 s** | PASS |
| Syntax | `.venv/bin/python -m py_compile scripts/*.py src/paveguard/*.py src/paveguard/classification/*.py app/*.py` | exit 0, no errors | PASS |
| Dependencies | `.venv/bin/pip check` | `No broken requirements found.` | PASS |
| CCP report R1 fix | `grep` on regenerated `reports/ccp-report.md` | rows: Custom CNN `R1 no`, MobileNetV2 `R1 no`, EfficientNetB0 `R1 no`; R2/R3/R4 as per frozen results | PASS |
| PDF pages / DRAFT / roster | `pypdf` extraction | CCP **10 pp** (≤12), AI335L **5 pp** (≤8), slides **8 pp** (≤8); DRAFT on every page (10/5/8); roster names present in all three; `"R1 yes"` absent; **0** replacement glyphs | PASS |
| Notebooks | `scripts/build_notebooks.py --execute` | `PaveGuard_AI335L_Project.ipynb` 23 cells / **34 outputs / 0 errors**; `F2024AI046_CCP_AI335.ipynb` 23 cells / **33 outputs / 0 errors**; roster present, no stale R1 claim | PASS |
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
| AI335L report ≤ 8 pages | PASS | `F2024AI046_AI335L_Report.pdf` = 5 pp | — |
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
| Regular genuine commits by **all 4 members** | **BLOCKED** | All 12 local commits are Abbas-authored; no teammate GitHub accounts exist | Requires instructor clarification/exception or real teammate activity — never faked |
| Remote repository / pushed final commit | **BLOCKED** | No remote configured; nothing pushed or deployed | Requires explicit user authorization |
| Student review & rewrite of DRAFT prose | **BLOCKED** | Every page/section carries DRAFT markers | Students must rewrite reports/slides/notebook prose in their own words |
| Original paper PDFs attached | **FAIL (accepted)** | Only DOI/stable links included; paywalled full texts cannot be redistributed | Documented; not claimed anywhere |

---

## D. Known unresolved blockers

1. **Four-member genuine-commit requirement (course compliance).** The AI335L brief requires genuine commits from all four members; only Abbas has a GitHub account and only Abbas has committed. This cannot be met honestly right now. Do **not** fabricate teammate commits, identities or empty commits. → Instructor clarification or a documented exception is required.
2. **Instructor approval/clarification** on item 1 (and on GitHub-handle access if the repository will be private — visibility is not to be changed without authorization).
3. **No remote repository / no push.** Proposed URL `https://github.com/abbk1214/paveguard-road-damage-detection.git` is a proposal, not proof of existence. `GIT_LINK.txt` must keep stating **NOT YET PUSHED** until a real, authorized push succeeds; then rebuild the ZIP.
4. **Student authorship.** Reports, slides and notebooks are DRAFT/AI-assisted. The team must verify every number and rewrite the prose themselves before submission; draft markers must not be removed as a shortcut.
5. **Leakage-audit evidence limits.** The audit is complete and found 0 cross-partition pairs, but scene grouping is *reconstructed* from perceptual hashes (RDD2022 publishes no sequence/video identifiers) and only five of seven subsets were downloaded. Near-duplicates outside the hash threshold would be missed. The repository therefore does **not** claim a leakage-free dataset.
6. **Original paper PDFs unavailable.** Full texts of paywalled cited papers are not bundled; only verified DOI/stable links are included, and nothing claims PDFs are attached.

---

## E. Final artefact inventory

| Artefact | Path | Size (bytes) | Note |
| --- | --- | ---: | --- |
| CCP report (DRAFT) | `reports/submission/F2024AI046_CCP_AI335.pdf` | 2,795,214 | 10 pages, DRAFT every page |
| AI335L report (DRAFT) | `reports/submission/F2024AI046_AI335L_Report.pdf` | 2,775,458 | 5 pages, DRAFT every page |
| CCP slides (DRAFT) | `reports/submission/F2024AI046_CCP_AI335_slides.pdf` | 2,915,353 | 8 slides, DRAFT |
| CCP notebook (executed) | `reports/submission/F2024AI046_CCP_AI335.ipynb` | 6,784,093 | 23 cells, 33 outputs, 0 errors |
| AI335L notebook (executed) | `notebooks/PaveGuard_AI335L_Project.ipynb` | 6,784,152 | 23 cells, 34 outputs, 0 errors |
| Selected model | `models/model.keras` | 17,109,790 | SHA-256 `f5b3032121173c5d0cdaf1a72f85e95478abb09b5e2fd76005f070921d93fb93` (matches metadata) |
| Near-duplicate audit (JSON) | `reports/research/near-duplicate-audit.json` | 4,371,037 | SHA-256 `e2ad7b1534450bb355a3369c1ba1d82faa8039093999dd977df537c94af3c0f3` |
| Near-duplicate audit (MD) | `reports/research/near-duplicate-audit.md` | 72,956 | human-readable summary |
| Near-duplicate audit script | `scripts/audit_near_duplicates.py` | — | re-runnable; command in the MD |
| Report sources | `reports/ccp-report.md` (38,103 B), `reports/ai335l-report.md` (17,207 B) | | generated by `scripts/build_reports.py` |
| Proposal (2 pp) | `reports/proposal.pdf` | 13,006 | rebuilt with confirmed roster |
| Literature package | `reports/research/literature-table.{md,xlsx,docx}`, `literature-matrix.{md,csv}`, `verified-references.md` | | 26 entries / ≥21 conservative papers, DOI links only |
| Frozen protocol | `reports/research/ccp-protocol.md` | | unchanged (16 Dec 2026) |
| Split manifest | `reports/research/split-manifest.json` | | SHA-256 recorded inside the audit JSON |
| Compliance / status | `reports/compliance-matrix.md`, `reports/execution-status.md`, `reports/final-audit.md` | | this document |
| Submission ZIP | `reports/submission/AI335L_F2024AI046_Project.zip` | rebuilt at final HEAD (size reported in delivery report) | `testzip()` None, 207 entries; `GIT_LINK.txt` = local commit + **NOT YET PUSHED**; git-ignored; rebuilt from the final commit (see §B addendum) |

---

## F. Submission readiness

**Technically verified (evidence in §B):** tests, syntax, dependencies, R1–R4 reporting accuracy, PDF page limits and DRAFT markers, executed notebooks, model size/checksum, near-duplicate/leakage audit (0 cross-partition pairs), literature exports, proposal page limit, Git history intact with no push.

**Documentally verified:** confirmed 4-member roster and LeaderRegID in all deliverables; literature wording; hash-method wording; dataset/technical claim statements; contribution tables honest about the sole-committer reality; DRAFT markers preserved.

**Course-compliance blockers (must be resolved by the team/instructor):**
1. four-member genuine-commit requirement (unmet, not faked);
2. instructor clarification/exception on item 1 and on private-repo access if applicable;
3. remote repository creation/push (explicit authorization required; `GIT_LINK.txt` stays NOT YET PUSHED until then);
4. student rewrite of all DRAFT prose and verification of every number.

**User actions still required:** see §D and the delivery report's "Next user actions".

**Overall:** the project is **technically accurate, internally consistent and evidence-backed**, but it is **not** labelled fully compliant: mandatory course requirements (four-member commits, pushed remote, student-authored prose) remain unmet.
