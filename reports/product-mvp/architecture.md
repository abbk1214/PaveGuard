# PaveGuard MVP — Architecture

**Project:** PaveGuard — Road Damage Monitoring and Geospatial Reporting (MVP)
**Date:** 2026-12-28
**Status:** Implemented and verified locally (client demo — not production)

---

## 1. Design principles

- **Baseline V1 is frozen.** `models/model.keras`, `models/thresholds.json`,
  `src/paveguard/classification/predict.py` and the preprocessing pipeline
  (decode → bilinear 128 → float32 0–255) were not modified. All new
  functionality lives in separate modules and consumes the classifier only
  through its existing public API.
- **Additive UI.** The original Gradio demo was preserved verbatim as
  Tab 1; Tabs 2 and 3 were added around it with no changes to the
  existing wiring.
- **Local-first, no accounts, no cloud.** All data stays on disk in the
  repository working tree. No secrets, no paid APIs, no telemetry
  (`analytics_enabled=False`).
- **Never fabricate.** Coordinates come only from explicit input or the
  browser geolocation fix; missing GPS is stored as NULL and exported as
  null geometry. No seeded/fabricated observations exist anywhere.

## 2. Component map

```
app/app.py                      Gradio app (single process)
├── Tab 1 · Classify            original demo, unchanged behaviour
├── Tab 2 · Field log           upload → frozen inference → GPS/timestamp → save
├── Tab 3 · Map & reports       Leaflet map, filters, detail, verification, exports
└── _HEAD_HTML                  page-head script:
                                ├── browser geolocation (navigator.geolocation)
                                └── map renderer (Leaflet + honest text fallback)

src/paveguard/field/            new MVP package (all new logic)
├── geo.py                      coordinate/timestamp validation, GPS source rules
├── store.py                    SQLite store + content-addressed image files
├── export.py                   CSV and GeoJSON builders
└── video.py                    (P4) video probing + interval frame sampling,
                                exact-byte-hash duplicate suppression

src/paveguard/classification/   FROZEN Baseline V1 (untouched)
└── predict.py                  load_saved_model / preprocess_image_bytes / predict_array
```

## 3. Data flow (one observation)

1. **Upload** — `field_on_upload` validates size/type, stages the path.
2. **Inference** — `field_analyze` calls the same frozen pipeline as
   Tab 1 (`load_bundle` → `preprocess_image_bytes` → `predict_array`)
   and stages `{path, result, elapsed_ms, model_version}`.
3. **Location** — operator types lat/lon (source `manual`) or clicks
   *Use device location*; the head script fills the fields via DOM input
   events and records the raw fix in `pg-device-coords`. On save, the
   source is recorded as `device` **only if** the typed coordinates match
   the browser fix within 1e-6 — any manual edit downgrades to `manual`.
   Blank fields → saved with NULL coordinates (never invented).
4. **Timestamp** — `parse_observed_at` normalises to
   `YYYY-MM-DDTHH:MM:SS`; rejects blank, unparseable, pre-2000 and
   >24 h-future values.
5. **Persist** — `ObservationStore.add` (parameterised SQL) writes one
   row; the image bytes are written as a content-addressed file
   (SHA-256 prefix) under `images/` — no blobs in the DB. Exact
   duplicates of the same hash within 10 minutes are suppressed and
   point at the existing observation (overridable via *Allow duplicate*).
6. **View** — Tab 3 refreshes on open (`reports_tab.select`) and on
   *Apply filters*; the map payload is passed as an HTML
   `data-features` attribute and rendered by a `MutationObserver` in the
   head script (no reliance on inline script execution from `gr.HTML`).
7. **Export** — CSV/GeoJSON built from the filtered rows only;
   unlocated records export with empty CSV coordinates and
   `"geometry": null` + `"has_location": false` in GeoJSON.

## 4. Storage schema (`observations` table)

| Column | Type | Notes |
|---|---|---|
| id | INTEGER PK | autoincrement |
| image_ref | TEXT | relative/absolute path to stored file (no blob) |
| image_sha256 | TEXT | content address, indexed (duplicate suppression) |
| predicted_classes | TEXT (JSON array) | e.g. `["D00","D10"]` |
| probabilities | TEXT (JSON map) | four floats |
| thresholds | TEXT (JSON map) | frozen thresholds as applied |
| model_version | TEXT | `baseline-v1:<selected_run>` |
| inference_ms | REAL | measured, nullable |
| latitude / longitude | REAL | NULL when GPS missing (paired) |
| gps_source | TEXT | `manual` \| `device` \| NULL |
| gps_accuracy_m | REAL | browser-reported accuracy, device only |
| observed_at | TEXT | normalised, sortable, indexed |
| created_at | TEXT | save time |
| notes | TEXT | free text, nullable |
| verification_status | TEXT | `unverified`/`reviewed`/`rejected` |

**Database location:** `data/paveguard/observations.db` (gitignored),
overridable with `PAVEGUARD_DB`. The images directory and exports
directory are derived from the resolved DB path, so tests and custom
deployments never write into the repo tree.

## 5. Video flow (P4)

1. **Upload** — `probe_video` validates size (≤200 MB) and readability
   (OpenCV containers: MP4/AVI/MOV) and reports duration/fps/dimensions.
2. **Sample** — `sample_video` decodes sequentially (no seeking, so
   offsets are exact presentation times) and keeps one frame every
   *interval* seconds (0.1–3600 s, max 200 frames). Exact-duplicate
   frame bytes (e.g. a static shot) are suppressed at sampling time;
   the store's content-hash window provides a second layer on save.
3. **Analyse** — each sampled frame runs through the same frozen
   Baseline V1 pipeline as Tab 1/Tab 2; the UI generator yields
   `Analyzing frame i/N` progress after every frame.
4. **Save** — `video_save` persists each unique frame as its own
   observation sharing the single location/timestamp entered in the
   form (same `_resolve_timestamp` / `_resolve_location` rules as the
   image path); the frame offset is recorded in the notes
   (`video frame t=X.Xs`). GPS/timestamp problems abort before any
   row is written.

## 6. Map & offline behaviour

- Leaflet 1.9.4 + OpenStreetMap tiles from pinned CDNs.
- If `window.L` is unavailable (offline/CDN blocked), the renderer
  degrades to an honest text list of the real saved coordinates —
  no fake tiles, no fabricated markers.
- Marker popups show only stored fields (id, timestamp, flagged classes,
  GPS source, verification status).

## 7. Testing architecture

- **Unit:** `tests/test_field_geo.py`, `test_field_store.py`,
  `test_field_export.py`, `test_field_video.py` — validation,
  persistence, filters, injection attempts, duplicate window,
  content-addressed storage, CSV/GeoJSON geometry honesty, video
  probe/sampling/dedup/parameter bounds.
- **Workflow:** `tests/test_mvp_workflow.py` and
  `tests/test_video_workflow.py` drive the exact handlers wired into
  the Gradio UI end-to-end (real Baseline V1 inference, temp DB via
  `PAVEGUARD_DB`).
- **Regression:** `tests/test_app_demo.py` (17 baseline tests) proves
  the original demo behaviour is untouched.
- **Browser:** `scripts/qa_mvp_browser.js` (Firefox/Playwright) —
  53-check phase 1 workflow (incl. the video block) + 5-check phase 2
  restart persistence, including 6-viewport overflow and a
  console-error gate.

## 8. Explicit non-goals (MVP)

No backend/auth, no deployment, no SSA/government affiliation, no
bounding boxes or severity, no YOLO (P5), no fabricated data of any
kind.
