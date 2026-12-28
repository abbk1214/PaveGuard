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
