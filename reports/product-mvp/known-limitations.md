# PaveGuard MVP — Known Limitations

**Honest constraints of the current build.** Nothing here is hidden in
the UI: the app surfaces these states in its own messaging.

---

## Data honesty (by design, not defects)

1. **No seeded observations.** First run shows an empty state. Every
   marker/row/export comes from a save the user performed.
2. **No invented coordinates.** Missing GPS is stored as NULL, shown as
   "not recorded (saved without GPS)", exported as empty CSV cells and
   GeoJSON `"geometry": null`. There is no default/fallback position.
3. **GPS source is labelled, never inferred.** `device` only when the
   typed coordinates still match the browser fix (±1e-6); anything else
   is `manual`. Accuracy (`gps_accuracy_m`) is recorded only for device fixes.
4. **Classifier scope.** Baseline V1 is image-level multi-label only —
   no bounding boxes, no severity, no cost, no road-safety judgement.
   Probabilities are always shown next to the frozen thresholds.
5. **No affiliation claims.** The app is a private local prototype; no
   SSA/government logos, seals or partnership implications anywhere.

## Functional limitations

1. **Export is a two-step click.** Gradio's `DownloadButton` stores the
   prepared file on the first selection and starts the browser download
   on the second. The status line explains this ("…select again to
   download"). A one-click export would require a custom component.
2. **Duplicate suppression is time-boxed.** The same image hash saved
   within 10 minutes is suppressed (points at the existing observation);
   after that window a re-save creates a new row. Exact-window tuning is
   a product decision left open.
3. **No edit/delete for observations.** Records can be re-verified
   (status update) but not edited or removed in the UI. Recovery is via
   the SQLite file directly.
4. **Single-user.** No authentication, reviewer identity or audit trail
   on verification-status changes.
5. **`navigator.geolocation` needs a secure context.** Works on
   `localhost`/`127.0.0.1` (verified) or HTTPS. On plain-HTTP LAN
   addresses browsers block it — the button reports the failure and the
   manual-entry path always remains available.

## Environmental / platform limitations

1. **Map tiles need internet.** Leaflet 1.9.4 and OpenStreetMap tiles
   load from pinned CDNs. Offline, the app degrades to an honest text
   list of the real saved coordinates (no fake tiles, no fabricated
   markers). Unit tests cover the fallback logic.
2. **CPU-only inference.** TensorFlow is a CPU wheel in this
   environment; inference runs at ~tens of ms per image on the demo
   sample — fine for interactive use, not evaluated for throughput at
   field scale.
3. **YOLO/detection (P5) not run here.** torch is a `+cpu` build;
   training would be impractical on this hardware. Deferred to the next
   milestone on GPU hardware. Classifier outputs are never drawn as boxes.
4. **Video (P4) constraints.** Sampling is interval-based only (0.1–3600 s,
   max 200 frames, ≤200 MB) — no scene-change detection. All frames from
   one save share the single timestamp/location entered in the form (the
   real frame offset is stored in the notes as `video frame t=X.Xs`);
   frames are not grouped as a "video" in the UI. Long clips are decoded
   sequentially in one process, so very long videos will take
   proportional time.
5. **Windows launcher not executed in this environment.**
   `run_paveguard.bat` mirrors the verified shell launcher but was not
   run on a Windows host during QA.
6. **QA screenshots embed absolute `/tmp` image references.** Evidence
   images in the screenshots were served from the QA database directory;
   on a fresh machine the same flow uses `data/paveguard/images/`.

## Cosmetic (documented, non-blocking)

1. **Empty `gr.Image` placeholder** shows a small broken-image icon
   before any file is selected (Gradio 5 default rendering of a null
   image). Cosmetic only; disappears on upload.
2. **Known Gradio console noise.** Gradio 5.49.1 logs a
   `upload_progress?upload_id=undefined` 404 (`console.error(Response)`)
   on file uploads. Harmless, filtered in the QA console gate, and
   attributable to the framework — not the MVP code.
3. **One intermittent SSE console error observed during QA.** A single
   phase-1 run (of four on the final build) recorded an Error originating
   from Gradio's own `Blocks-*.js` SSE/stream path
   (`index-*.js onmessage` → `Blocks-*.js`), after which the very next
   run and two further full runs were clean (53/53 each). It never
   affected any check or UI behaviour. Most likely transient Gradio
   streaming teardown noise; recorded here honestly rather than
   filtered away.

## Security posture (local demo)

- No secrets in code or git; no remote configured; nothing deployed.
- All SQL is parameterised; export/filter inputs are validated against
  an allow-list (unknown category → error, never interpolated).
- Map payload is HTML-attribute-escaped (quotes/`<`/`&` asserted by test).
- `allowed_paths` restricts file serving to the runtime data directory.
- Uploads are size-limited (`MAX_UPLOAD_BYTES`), verified as decodable
  images, and stored content-addressed with atomic writes.
- Out of scope by requirement: never collect SSNs, dates of birth,
  medical records, claim numbers or any personal/sensitive data.

---

## Round 2 additions (2026-12-30)

1. **Domain shift is the dominant limitation of both models.** On the held-out country (Czech Republic) the classifier's macro-F1 falls from 0.675 (V2, in-country) to 0.211 and the detector's mAP50 from 0.398 to 0.042. Nothing in this repository should be read as a cross-country result.
2. **V2 is optional and larger.** 40.43 MB vs 16.32 MB, 66.6 ms vs 21.6 ms per image; it fails the pre-registered R4 size budget (≤ 25 MB), which is why Baseline V1 remains the default selection.
3. **The detector is recall-limited.** Test recall 0.367 at the untuned ultralytics default (conf 0.25 / IoU 0.7): most damage instances are *not* localised. "No boxes" is therefore never presented as "no damage".
4. **Detector weights are not committed.** `*.pt` is git-ignored by repository policy, so a fresh clone needs `scripts/train_yolo.py` (or a copied `models/yolo/best.pt`) before the detector appears in the UI. The app reports it as unavailable rather than failing.
5. **`data/yolo/` is not committed** either — it is hard-linked images plus derived labels (≈19 700 files) regenerable with `scripts/voc_to_yolo.py`; `data/yolo/data.yaml` also contains a machine-specific absolute `held_out` path.
6. **Model metrics are single-run.** One seed for V2 and one for yolo11n; the baseline has three seeds (documented). No confidence intervals are claimed.
7. **The YOLO recipe is budget-limited** (16 epochs, 512 px, 60 % of the training data) — chosen because the original 60 ep × 640 px estimate was ~62 h/model on this hardware (the first attempt thrashed swap). Numbers are what that budget produced, not a state-of-the-art claim.
8. **Video frames share one save time.** The frame offset lives in the notes (`video frame t=1.0s`); there is still no per-frame timestamp column or clip grouping.
9. **Two console messages are known framework noise** and are filtered with comments in `scripts/qa_mvp_browser.js`: Gradio's `upload_progress` 404 and an `AbortError` raised when a newer tab-select/demo.load supersedes an in-flight event (the server log shows no corresponding error). Uncaught page errors are never filtered.
10. **Accessibility is best-effort.** Gradio's semantics and focus styles are relied upon; no automated axe/contrast audit and no full keyboard walkthrough were run.
11. **Map tiles come from the OpenStreetMap CDN** — offline the map degrades to an honest text list of coordinates (tested); no offline tile cache.
12. **No thresholds were tuned to make any image trigger.** Classifier thresholds come from a validation-only grid search; detector conf/IoU are untuned defaults, and both are printed with every result.
