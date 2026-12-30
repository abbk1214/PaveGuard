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

---

# Round 2 evidence (2026-12-30)

All commands run from the repository root in `.venv` (Python 3.12.3).
Nothing below is paraphrased: each block is the observed output.

## 1. Unit / integration suite

```
$ .venv/bin/python -m pytest -q
........................................................................ [ 38%]
........................................................................ [ 77%]
..........................................                               [100%]
186 passed, 2 warnings in 108.79s (0:01:48)
```

Covers the 65 baseline tests, the 120 MVP tests and the Round 2 additions
(model registry, V2 bundle, detector dispatch, wording rules, dashboard,
search).

## 2. Environment integrity

```
$ .venv/bin/pip check
No broken requirements found.

$ ./run_paveguard.sh --check
PaveGuard launcher
  project : /home/abbk/Projects/DLLPRO
  python  : 3.12.3
  checks  : OK (project, venv, model, thresholds, app, imports)
--check requested: not starting the server.
```

## 3. Browser QA (Firefox via Playwright)

```
$ PAVEGUARD_DB=/tmp/opencode/paveguard_qa.db .venv/bin/python app/app.py &
$ NODE_PATH=/home/abbk/node_modules node scripts/qa_mvp_browser.js phase1
...
--- SUMMARY ---
75/75 checks passed

# server restarted against the same DB, then:
$ NODE_PATH=/home/abbk/node_modules node scripts/qa_mvp_browser.js phase2
--- SUMMARY ---
5/5 checks passed
```

**80/80 total.** Phase 1 highlights (full list in the log):

| Area | Checks |
|---|---|
| Tabs | 5 tabs visible (Dashboard, AI Analysis, Field log, Video, Map & reports) |
| Dashboard | empty-state on a fresh DB, counts/distribution/newest after a save, map preview |
| Classifier | upload accepted, preview loads, four probability bars vs thresholds, "Model prediction" summary, no invented ground truth, detector panel states **Not applicable** |
| YOLO detector | offered in the model list, explicit box state, annotated image renders, labelled as object detection |
| Field log | upload, analyse, manual GPS saved, out-of-range GPS rejected, browser geolocation fills `38.249400,-122.010000`, device source recorded |
| Map & reports | report count, report map container, Leaflet init, search hit/miss/clear, date filter empty/restore, detail evidence image + coordinates + probabilities, verification update, CSV and GeoJSON real downloads with correct `[lon,lat]` |
| Video | upload probed, progress, 2 frames at the default interval, per-frame table, **own** coordinate fields, frames saved, map count 1+2, frame detail shows `video frame t=` |
| Responsive | no horizontal overflow at 1920×1080, 1440×900, 1366×768, 768×1024, 390×844, 360×800 |
| Console | no unexpected errors (documented Gradio `upload_progress` 404 and framework `AbortError` filtered with comments) |

Phase 2: observations survive a restart (1 image + 2 video frames), detail
and coordinates persist, no unexpected console errors.

## 4. Classifier comparison (baseline vs V2)

```
$ .venv/bin/python scripts/compare_classifiers.py
Wrote /home/abbk/Projects/DLLPRO/reports/experiments/comparison.md (6 runs)
{
  "selected_run": "efficientnet_b0_seed20241208",
  "fallback_used": true,
  "candidates_meeting_R1_R2": []
}
```

V2 is the only run passing R1+R2; it still fails R3 (held-out) and R4
(size), so the frozen selection rule keeps the baseline as the default.

```
$ .venv/bin/python scripts/export_v2_model.py
Exported V2 -> models/v2/model.keras (aa5426b38c8d…)
  image_size  : 192 px
  thresholds  : {'D00': 0.5, 'D10': 0.4, 'D20': 0.65, 'D40': 0.5}
  test macro-F1: 0.6751  held-out: 0.2107
  baseline untouched: True
```

## 5. Detector evaluation

```
$ .venv/bin/python scripts/evaluate_yolo.py --weights models/yolo/best.pt \
    --data data/yolo/data.yaml --imgsz 512 --batch 16 \
    --out reports/experiments/yolo/yolo11n_rdd2022_16ep512f060/summary.json
exit=0
```

| Split | Images | mAP50 | mAP50-95 | P | R |
|---|---:|---:|---:|---:|---:|
| val | 2 534 | 0.396 | 0.193 | 0.544 | 0.357 |
| test | 2 534 | 0.398 | 0.201 | 0.516 | 0.367 |
| held-out (Czech) | 2 829 | 0.042 | 0.014 | 0.096 | 0.121 |

`single_image_inference_ms: 19.51` (warm, in-memory BGR, disk I/O
excluded — `timing_basis` recorded in `summary.json`).

## 6. Shipped artefacts

| Artefact | SHA-256 / note |
|---|---|
| `models/model.keras` (baseline, frozen) | `f5b3032121173c5d0cdaf1a72f85e95478abb09b5e2fd76005f070921d93fb93` — unchanged |
| `models/v2/model.keras` | `aa5426b38c8d…` (recorded in `models/v2/model_metadata.json`) |
| `models/yolo/best.pt` | `657cbe1e013ea490811fe21d1e6574ec22d508e40167e6ac4e7f39cf46fb1514` — **not committed** (`*.pt` ignored), regenerate with `scripts/train_yolo.py` |
