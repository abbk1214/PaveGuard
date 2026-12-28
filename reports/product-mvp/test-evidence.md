# PaveGuard MVP — Test Evidence

All commands run from the repository root (`/home/abbk/Projects/DLLPRO`)
on 2026-12-28. Outputs are transcribed exactly.

---

## 1. Automated test suite

```
$ .venv/bin/python -m pytest -q
...
185 passed, 2 warnings in 36.40s
```

Breakdown: **65 baseline** tests (pre-existing, untouched) + **120 new**:

| File | Tests | Covers |
|---|---|---|
| `tests/test_field_geo.py` | 21 | coordinate validation (range, partial, NaN/inf/boolean, boundary), missing GPS → None, GPS source rules, timestamp parsing/rejection |
| `tests/test_field_store.py` | 25 | insert/read/update roundtrip, persistence across connections, NULL coordinates, filters (category/date/location/combined), SQL-injection attempt, duplicate window + override, content-addressed image storage, `PAVEGUARD_DB` override |
| `tests/test_field_export.py` | 14 | CSV header/quoting/empty cells, GeoJSON `[lon,lat]` order, null geometry for unlocated, evidence properties, stats |
| `tests/test_mvp_workflow.py` | 32 | full UI handler chain with real Baseline V1 inference: analyse → save (manual/device/partial/rejected GPS, bad timestamps) → filters → map payload → detail → verification → CSV/GeoJSON export → empty/error states |
| `tests/test_field_video.py` | 15 | video probe (missing/empty/non-video/oversized), interval/max-frames/quality bounds, exact sampling offsets, JPEG payload validity, static-clip dedup (1 kept + 3 suppressed) |
| `tests/test_video_workflow.py` | 17 | video upload probe UI, analysis generator (per-frame progress, monotonic staging, frozen evidence per frame, static-clip dedup message), frame save (persist, no-GPS, duplicate override, bad timestamp/partial GPS abort with 0 rows, device-source match) |

The 2 warnings are pre-existing (deprecation warnings from fastapi/opentelemetry
telemetry imports — present at baseline).

## 2. Dependency integrity

```
$ .venv/bin/pip check
No broken requirements found.
```

## 3. Syntax / import verification

```
$ .venv/bin/python -m py_compile app/app.py src/paveguard/field/*.py
(exit 0 — PY_COMPILE_OK)
```

## 4. Browser QA (Firefox via Playwright)

Server (QA database in `/tmp`, repo database untouched):

```
$ PAVEGUARD_DB=/tmp/opencode/paveguard_qa.db .venv/bin/python app/app.py
... Loaded efficientnet_b0 (16.317 MB) from model.keras
```

Phase 1 — fresh database, full workflow (incl. the P4 video block):

```
$ NODE_PATH=/home/abbk/node_modules node scripts/qa_mvp_browser.js phase1
...
--- SUMMARY ---
53/53 checks passed
```

Phase 1 was run three times on the final build: **53/53, 53/53, 53/53**
(one earlier run was 52/53 — see the intermittent console note in
`known-limitations.md`).

Phase 2 — after a **real server restart** (persistence):

```
$ NODE_PATH=/home/abbk/node_modules node scripts/qa_mvp_browser.js phase2
PASS  observations survive restart (1 image + 2 video frames)
PASS  video frame detail works after restart
PASS  detail works after restart
PASS  coordinates persist after restart
PASS  no unexpected console errors (restart)
--- SUMMARY ---
5/5 checks passed
```

**Browser total: 58/58 green.** Selected checks with observed values:

- `device fix matches granted position [38.249400,-122.010000]`
- `leaflet initialises [L=true]` (OSM tiles loaded, marker at true fix)
- `detail evidence image loads (served file)` (512×512 decode)
- `CSV export downloads [paveguard_observations_20261228_122522.csv]`
- `GeoJSON geometry is [lon,lat] of saved fix [-122.01, 38.2494]`
- `video upload probed (duration/fps)` → `Ready: … 2.0 s @ 24.0 fps (160×160)`
- `default interval samples 2 frames` (2.0 s clip @ 1 s → offsets 0.0 s, 1.0 s)
- `per-frame results table populated` (2 rows with real D00/D10/D20/D40 probabilities)
- `video frames saved as observations` → `Saved 2 frame observation(s)`
- `map count includes video frames (1 image + N frames)` → `3 observation(s)`
- `video frame detail shows provenance note` → `video frame t=1.0s`
- `no horizontal overflow @ 1920/1440/1366/768/390/360`
- `no unexpected console errors` (known Gradio 5.49.1
  `upload_progress?upload_id=undefined` 404 filtered and documented)

The P4 QA clip is synthetic and reproducible:

```
$ .venv/bin/python - <<'PY'
import cv2, numpy as np
w = cv2.VideoWriter('/tmp/opencode/qa_clip.avi',
                    cv2.VideoWriter_fourcc(*'MJPG'), 24.0, (160, 160))
for i in range(48):
    f = np.full((160, 160, 3), 30, np.uint8)
    f[40:120, (i * 5) % 140:(i * 5) % 140 + 20] = (200, 180, 60)
    cv2.putText(f, str(i), (5, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)
    w.write(f)
w.release()
PY
```

## 5. Launcher regression (P0)

```
$ ./run_paveguard.sh --check
PaveGuard launcher
  project : /home/abbk/Projects/DLLPRO
  python  : 3.12.3
  checks  : OK (project, venv, model, thresholds, app, imports)
--check requested: not starting the server.
check-exit=0

$ ./run_paveguard.sh          # live launch, then stopped
Starting the PaveGuard demo -> http://127.0.0.1:7860
... INFO: Loaded efficientnet_b0 (16.317 MB) from model.keras
LAUNCHER HTTP 200
```

## 6. Frozen-baseline integrity

- `git diff a82136d --stat` for `src/paveguard/classification/`,
  `models/`: **no changes** (new work confined to `field/`, `app/`, `tests/`,
  `scripts/`, docs).
- Thresholds asserted unchanged in `tests/test_app_demo.py`
  (`EXPECTED_THRESHOLDS = {D00 0.5, D10 0.3, D20 0.2, D40 0.25}`).
- Model SHA-256 `f5b30321…d93fb93` unchanged; baseline metrics
  (EfficientNetB0 0.624 / 0.185 macro-F1) untouched.

## 7. Screenshot evidence

Committed under `reports/product-mvp/screenshots/` (9 files), captured
by the QA run itself and visually inspected:

| File | Shows |
|---|---|
| `01-classify-tab.png` | original classify tab working (regression) |
| `02-field-log-saved.png` | observation saved with manual GPS |
| `03-field-log-geolocation.png` | browser geolocation filled the form |
| `04-map-reports.png` | real OSM map, marker at the true saved fix, honest legend |
| `05-report-detail.png` | evidence chain: probabilities vs frozen thresholds, coordinates, model version, notes |
| `06-mobile-390.png` | mobile viewport, no overflow |
| `07-after-restart.png` | observations after server restart (incl. video frames) |
| `08-video-sampling.png` | P4 video block: `2 frame(s) analyzed`, per-frame results table |
| `09-video-frame-detail.png` | video frame as a report detail: stored frame image, `video frame t=1.0s`, device GPS, probabilities vs frozen thresholds |

## 8. Environment

- Python 3.12.3, TensorFlow 2.22.0 (CPU wheel), Gradio 5.49.1,
  Playwright 1.65.0 (Firefox).
- Internet available during QA (CDN + OSM reachable); offline fallback
  path tested in unit tests (text-list fallback when `window.L` missing).
