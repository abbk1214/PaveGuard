# PaveGuard MVP — Implementation Status

**Date:** 2026-12-28 · **Baseline:** `a82136d` → HEAD (see `git log`)
**Verdict:** Core MVP (P0–P3) and P4 video sampling implemented and fully
tested. P5 (YOLO) deferred — CPU-only environment.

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
| P5 YOLO/Ultralytics detection experiment | Deferred — TF and torch wheels in this environment are **CPU-only**; training would be impractical here. Classifier outputs are never presented as boxes |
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
