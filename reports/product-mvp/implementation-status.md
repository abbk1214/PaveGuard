# PaveGuard MVP — Implementation Status

**Date:** 2026-12-28 · **Baseline:** `a82136d` → HEAD (see `git log`)
**Verdict:** Core MVP (P0–P3) and P4 video sampling implemented and fully
tested. P5 (YOLO) deferred — CPU-only environment.

> **Round 2 update (2026-12-30).** The enhancement program is complete:
> classification reliability work (baseline audit + separately versioned
> improved **V2** classifier), an **Ultralytics YOLO object-detection
> pipeline** trained and evaluated on three splits, a **unified five-tab UI
> redesign** (Dashboard · AI Analysis · Field log · Video · Map & reports)
> with an explicit classifier/detector choice, and full regression testing —
> **186 pytest checks** and **80/80 browser-QA checks** (phase1 75 +
> phase2 5). The rows below marked *Round 2* and the five-way section at
> the end of this file are the current status; the original Round 1 rows
> are kept verbatim as the record of the first delivery.

---

## ✅ Implemented AND fully tested

| Requirement | Where | Evidence |
|---|---|---|
| P0 existing demo preserved, no regressions | `app/app.py` Tab 1 (verbatim wrap) | 17 baseline `test_app_demo.py` pass; browser checks: classify upload → probabilities → summary → no invented ground truth; `./run_paveguard.sh --check` exit 0; live launch HTTP 200 |
| P1 manual lat/lon entry | Tab 2 → `field_save` → `validate_location` | unit tests (range/partial/NaN/boolean/boundary) + workflow save tests + browser save with `38.249400,-122.010000` |
| P1 browser geolocation | `_HEAD_HTML` `pgUseDeviceLocation()` → `navigator.geolocation` | browser check: fix filled `38.249400,-122.010000`, recorded in `pg-device-coords` |
| P1 GPS source labelling (manual vs device) | match-typed-vs-fix within 1e-6 | tests: fix match → `device` + accuracy; edited coords → `manual`; never inferred |
| P1 coordinate-range validation, missing-GPS handling | `geo.validate_location` | unit + workflow tests: out-of-range/partial rejected before insert; both blank → NULL coords, saved |
| P1 timestamp validation | `geo.parse_observed_at` | blank/garbage/pre-2000/>24h-future rejected; ISO/space/date-only/Z accepted |
| P2 SQLite observations with full column set | `field/store.py` | insert/read roundtrip, persistence across restarts (unit + browser phase 2), verification update |
| P2 parameterized queries, no huge blobs | `store.py` (all SQL bound; images as files) | injection-attempt test raises without executing; image file asserted on disk, size > 0 |
| P3 interactive map with real coordinates | Tab 3 + head-script Leaflet renderer | browser: map container + `window.L` + OSM tiles; workflow test asserts `[lon,lat]` payload equals saved values |
| P3 category/date filters | `store.list` + Tab 3 | unit + workflow + browser (date filter empties/restores list) |
| P3 report list + detail with image | `reports_refresh` / `report_detail` | browser: detail shows evidence image (served file loads), probabilities vs frozen thresholds, coordinates, model version, notes |
| P3 empty/loading/error states | `reports_refresh`, `_map_html`, handler messages | tests: empty DB state, no-match state, bad-filter error, missing-image message |
| P3 CSV export | `export.rows_to_csv` → `DownloadButton` | unit tests + real browser download, file contains saved coordinates |
| P3 GeoJSON export | `export.rows_to_geojson` | unit tests (`[lon,lat]`, null geometry) + real browser download with correct geometry |
| Duplicate suppression (exact image within window) | `store.add(allow_duplicate=…)` | unit tests (suppressed → points at existing; override → new row; different hash → new row) + workflow test + duplicate status message |
| P4 video upload + probe (size/type/fps validation) | `video.py probe_video` → `video_on_upload` | unit tests (missing/empty/non-video/oversized) + workflow tests + browser check (`Ready: … 2.0 s @ 24.0 fps`) |
| P4 frame sampling at a chosen interval with exact offsets | `video.py sample_video` (sequential decode) | unit tests: offsets `[0.0, 0.5, 1.0, 1.5]` at 0.5 s, max-frames cap, interval > clip → first frame only, invalid params rejected |
| P4 duplicate frame suppression (identical bytes) | hash-set at sampling + content-hash window in store | unit test: static 48-frame clip → 1 kept / 3 suppressed; workflow test; store re-save suppression with *Allow duplicate* override |
| P4 per-frame progress UI | `video_analyze` generator yields `Analyzing frame i/N` | workflow test asserts per-frame yields + monotonic staged accumulation; browser check `Video analysis complete … 2 frame(s) analyzed` + populated results table |
| P4 frames saved as observations (shared GPS/timestamp, offset in notes) | `video_save` (same `_resolve_timestamp`/`_resolve_location` rules) | workflow tests: persist, no-GPS, duplicate override, bad timestamp/partial GPS abort with 0 rows, device-source match; browser: map count `3 observation(s)`, detail shows `video frame t=1.0s` + coordinates |
| Startup / launcher | `run_paveguard.sh` / `.bat` | `--check` exit 0; full launch 200; imports OK |
| Automated test suite | `tests/` (6 new files) | **185 passed, 2 warnings** (`pytest -q`) |
| Browser QA suite | `scripts/qa_mvp_browser.js` | **58/58 checks** (phase1 53 + phase2 5), no unexpected console errors |
| Responsive / no overflow | QA script | 1920/1440/1366/768/390/360 — all pass |
| `.gitignore` runtime data | `data/paveguard/` | verified: no DB/images/exports committed |
| Screenshots | `reports/product-mvp/screenshots/` | 9 committed, visually inspected (map marker at true fix, full evidence chain, video sampling + frame detail) |

## ⚠️ Implemented, not fully tested

| Item | State |
|---|---|
| Gradio DownloadButton **two-step UX** (prepare → click again to download) | Works and is browser-tested, but the two-click flow is a Gradio framework behaviour we only *explain* in a status message — a one-click UX would need a custom component |
| Map marker **click popups** (id/class/GPS/status) | Rendered by tested code and the map itself is verified; popup content not individually asserted in QA |
| Windows launcher (`run_paveguard.bat`) | Unchanged from baseline and `--check` logic shared with the shell launcher; **not executed on Windows in this environment** |
| Export files served from custom `PAVEGUARD_DB` dirs | Server-side route verified by HTTP 200 probe during QA; not a separate automated test |

## 🔶 Partially implemented

| Item | State |
|---|---|
| Verification status workflow | Set + persisted + shown in detail; **no bulk review UI, no reviewer identity, no audit trail** (single-user demo) |
| Map | Real coordinates, filters, zoom-fit, offline text fallback. **No clustering, no basemap choice, no drawing/measuring tools** |
| Video sampling (P4) | Interval-based sampling with exact offsets, dedup and progress. **No scene-change detection, no per-frame timestamps (frames share the entered save time; offset lives in notes), no UI grouping of frames from one clip** |
| `allowed_paths` file serving | Covers the default runtime dir and the `PAVEGUARD_DB` parent; arbitrary paths intentionally not served |

## ❌ Not implemented (by scope decision)

| Item | Reason |
|---|---|
| ~~P5 YOLO/Ultralytics detection experiment~~ **DONE in Round 2** — see the five-way section below | Was deferred in Round 1 (CPU-only env); Round 2 installed CUDA torch and trained `yolo11n` (16 ep × 512 px), evaluated on val/test/held-out and wired into the UI as a **separate** model |
| Backend, auth, multi-user, cloud sync | Explicitly out of scope (demo-first, local-only) |
| Deployment / domain / remote push | Prohibited without explicit authorisation (repo has 0 remotes) |
| Seeded demo observations | Prohibited — empty state on first run by design |
| Editing/deleting observations | Not required by P0–P3; export + verification cover the demo need |

## 🔮 Future work (next milestone candidates)

1. **P5 — detection experiment:** YOLO/Ultralytics on GPU hardware;
   results kept strictly separate from classifier output.
2. One-click export (custom component or browser download endpoint).
3. Observation edit/delete with confirm dialog; bulk verification.
4. Video refinements: per-frame timestamps instead of a shared save
   time, video ↔ observation grouping in the UI, background sampling
   for long clips.
5. Offline tile caching for true field use; map clustering at scale.
6. Report PDF export; time-range slider on the map.

---

# Round 2 — enhancement program (2026-12-29/30)

## ✅ Implemented AND fully tested

| Requirement | Where | Evidence |
|---|---|---|
| Classification reliability audit (decode → RGB → resize → normalise → class mapping → thresholds) | `src/paveguard/classification/predict.py` (untouched), `scripts/audit_false_negatives.py` | Recomputed baseline metrics match the committed figures exactly (val 0.616 / test 0.624 / held-out 0.185) → `reports/model-improvement/baseline-error-analysis.{md,json}` |
| All four classes exercised, external images included | `tests/test_app_demo.py`, gallery samples | D00/D10/D20/D40 probability bars asserted for every run; multi-label outputs verified |
| Baseline preserved, never retrained | `models/model.keras` SHA-256 `f5b30321…93fb93` | `scripts/export_v2_model.py` prints `baseline untouched: True`; baseline artefacts byte-identical after every step |
| Improved classifier **V2** trained + calibrated on **validation only** | `scripts/train_classifier_v2.py`, thresholds from the val F1 grid search (D00 0.50/D10 0.40/D20 0.65/D40 0.50) | test macro-F1 **0.624 → 0.675** (+0.051), val 0.616 → 0.670, held-out 0.185 → 0.211; per-class P/R/F1 + confusion counts in `reports/model-improvement/v2-comparison.md` |
| V2 shipped separately, only where measurable | `models/v2/{model.keras, model_metadata.json, thresholds.json}` | Model selector offers Baseline V1 (default) and V2; V2 fails pre-registered R4 size (40.43 MB > 25 MB) and R3 held-out — reported, not hidden |
| "No damage class detected" / "Uncertain — manual review recommended" wording | `ALL_ZERO_MESSAGE`, `UNCERTAIN_MESSAGE` (margin 0.10 below threshold) | Exact-string test; banned-phrase test; **no threshold was tuned to make an image trigger** |
| YOLO VOC → YOLO conversion with audited splits | `scripts/voc_to_yolo.py` → `data/yolo/` (train 11 820 / val 2 534 / test 2 534 / held-out 2 829) | Independent re-derivation of labels matched exactly; leakage-audited partitions shared with the classifier |
| YOLO training + independent evaluation | `scripts/train_yolo.py`, `scripts/evaluate_yolo.py`, `src/paveguard/detection/evaluation.py` (one shared scorer) | yolo11n 16 ep × 512 px: test mAP50 **0.398**, mAP50-95 **0.201**, P 0.516, R 0.367; held-out mAP50 0.042; per-class table → `reports/experiments/yolo/yolo11n-report.md` |
| Detector size + inference-speed measurement | `summary.json` (`timing_basis` recorded) | **19.51 ms/image** warm, in-memory BGR, disk I/O excluded; 5.23 MB weights; speed/size table vs both classifiers |
| Classifier vs detector separation in the product | `model_registry()`, `analyze_selected()`/`_analyze_impl()` | Dropdown labels state the kind; classifier runs never produce boxes, detector runs never produce sigmoid probabilities; detector results are **never** written to the observation DB |
| Annotated image + boxes/labels/confidences display | `_write_annotation`, `detection_table`, `#pg-annotated`, `#pg-detections` | Browser QA: boxes drawn on the sample image, table populated, explicit "object detection" wording |
| Unified 5-tab UI redesign | `app/app.py` `build_demo()` + `_CSS` + `_HEAD_HTML` | Dashboard (totals/distribution/recent/map preview), AI Analysis (model + progress + results + detector panels), Field log, Video (own lat/lon/observed/notes), Map & reports (search + filters + exports) |
| Loading / empty / error / offline states | `_analysis_note`, `DASHBOARD_TOTALS_PLACEHOLDER`, `_map_html` fallback, handler messages | Empty store, no-match filter, invalid upload, unavailable model, offline map fallback all asserted in QA/tests |
| Free-text search over id / file name / notes | `store.list(search=…)`, `filter_search` | Browser QA: hit, miss → empty state, clear → restore |
| Regression suite | `tests/` | **186 passed** (`pytest -q`) |
| Browser QA (6 viewports, console gate, restart persistence) | `scripts/qa_mvp_browser.js` | **phase1 75/75 + phase2 5/5 = 80/80**; no horizontal overflow at 1920/1440/1366/768/390/360; no unexpected console errors |

## ⚠️ Implemented, not fully tested

| Item | State |
|---|---|
| V2 as a *shipped* inference path | Exercised end-to-end in Python (`analyze_selected('classifier_v2')`) and by unit tests, but the browser QA flow runs Baseline V1 + YOLO only — V2 is offered in the dropdown and was not clicked through in the automated browser pass |
| Keyboard-only navigation and visible focus of every control | Gradio's own focus styles are used and no `outline:none` overrides exist in `_CSS`; a full keyboard walkthrough of all five tabs was not automated |
| Detector behaviour when weights are absent | Registry logic (offer only what exists) is unit-tested by construction; the "weights deleted" path was not exercised in the browser |
| `requirements-detection.txt` on a CPU-only host | Written from the verified CUDA versions with a documented CPU fallback; only the CUDA install path was actually run here |
| GPU training reproducibility (V2, yolo11n) | Single run each, fixed seeds recorded in `run.json`; no second seed replicate for V2 or the detector |

## 🔶 Partially implemented

| Item | State |
|---|---|
| Cross-country generalisation | Measured honestly and **poor** for every model (classifier 0.211, detector mAP50 0.042 on the Czech held-out set) — reported everywhere, not solved |
| Model-size/speed comparison across detector sizes | Compared yolo11n vs both classifiers; a second detector size (yolo11s) was **not** trained (see future work) |
| Accessibility (WCAG AA) | Semantic landmarks come from Gradio, contrast checked on the custom `_CSS` tokens, reduced-motion honoured by not animating; no automated axe/contrast audit was run |
| Map | Real coordinates, filters, search, dashboard preview + reports map (independent Leaflet instances), offline text fallback; still no clustering, no offline tile cache |

## ❌ Not implemented (by scope decision)

| Item | Reason |
|---|---|
| Backend, auth, multi-user, cloud sync, deployment | Demo-first, local-only; no push/deploy without explicit authorisation (repo has 0 remotes) |
| Seeded demo observations / fabricated GPS or metrics | Prohibited — first run is an honest empty state |
| Editing/deleting observations | Not required by the brief |
| Presenting detector output as classification (or vice versa) | Explicitly prohibited; the two are separate models with separate metrics |

## 🔮 Future work

1. **yolo11s (or yolo11m) size/speed comparison** — one more training run to complete the detector size table; only yolo11n was trained within the deadline budget.
2. Longer detector training (60+ epochs at 640 px on bigger hardware) — the current 16 ep × 512 px recipe is budget-limited and says so.
3. Cross-country adaptation (fine-tuning on the held-out country) for both model families — the dominant weakness.
4. One-click export, observation edit/delete, bulk verification.
5. Offline tile caching and map clustering for real field use; on-device map library instead of the CDN.
6. Automated accessibility audit (axe) and a full keyboard walkthrough.
