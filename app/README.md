# app/ — PaveGuard Gradio demo

A **local** Gradio interface over the selected TensorFlow/Keras Sequential
classifier. It is an educational screening prototype, not a deployment.

## Run

```bash
# from the repository root, with .venv active and the exported model present
python app/app.py
# open http://127.0.0.1:7860
```

Prerequisites: `models/model.keras`, `models/model_metadata.json` and
`models/thresholds.json`. Regenerate them with:

```bash
python scripts/export_selected_model.py
```

The app reads the model once at startup (`load_bundle`) and caches it; if the
files are missing or corrupt it shows a clear banner and disables **Analyze
Road** instead of crashing. Hardware: CPU-only in this environment
(`tensorflow-cpu==2.22.0`; no GPU device is visible), about 1 GB RAM, model
load ≈ 1.5 s, steady-state inference ≈ 230 ms per image on this machine.

## Interface walkthrough

1. **Header** — project identity and a one-paragraph description of what the
   demo does and does not do.
2. **1 · Choose an image** — two tabs:
   * **Upload** — pick a JPG / PNG / WebP road photograph (up to 20 MB);
   * **Sample gallery** — 8 curated RDD2022 examples (see below).
   Whichever you choose appears in the **Selected image preview** panel.
3. **Analyze Road** runs real EfficientNetB0 inference; **Clear** resets
   input, preview, ground truth and every result panel.
4. **2 · Results**:
   * a summary stating how many of the four supported classes are above their
     validation-tuned thresholds (or the fixed all-zero wording);
   * four probability bars — raw probability, threshold marker, numeric
     threshold and a text status badge (`above threshold` / `below threshold`),
     so colour is never the only signal;
   * the **ground-truth panel**, shown only for gallery examples, kept
     separate from the model output with an explicit agreement note;
   * measured inference time and interpretation notes.
5. **Model information** — architecture, parameters, input size, seed,
   dataset/DOI/licence, the four frozen thresholds, and the frozen evaluation
   results explicitly labelled "research record, not live app performance".
6. **Limitations and scope** — the disclaimer reproduced on every page.

## Sample gallery (8 items)

Every ground-truth label is read from a committed annotation record — nothing
is invented:

| # | Source | Labels |
|---|--------|--------|
| 1–5 | `data/samples/classification/` + `MANIFEST.json` | negative, D10, D00, D20, D40 (one each, official XML) |
| 6 | `reports/experiments/runs/efficientnet_b0_seed20241208/failure_cases/` | in-country test multi-label (D00+D10+D20) — difficult example |
| 7 | same | in-country test negative with model false positives — difficult example |
| 8 | same | held-out Czech image with all four classes — domain-shift example |

Images are referenced in place (no copies); the full dataset is not bundled.
The gallery therefore covers: one example per class, a negative, a multi-label
image and a held-out difficult case.

## Input validation and error handling

Empty input, missing/unreadable files, empty files, files over 20 MB and
non-image uploads return a clear message in the status area and never a
fabricated prediction or a probability chart. Unexpected inference errors are
logged in full to the console running the app; the UI shows only the error
type and "technical details were written to the console" — no filesystem
paths or tracebacks are ever displayed.

## What the demo deliberately does NOT do

* No bounding boxes, localisation, severity, repair-cost or road-safety
  assessment; image-level multi-label classification only.
* No claim that "no class above threshold" means the road is undamaged —
  the exact all-zero message is: *"No target damage category was flagged by
  the model. This does not establish that road is clean or safe."*
* No collection, storage or transmission of uploaded images; the Gradio
  server runs locally only (telemetry disabled via `analytics_enabled=False`).
* No affiliation with any government agency; not legal, insurance,
  engineering or safety advice.

## Verified evidence (this build)

* **Unit/integration tests:** `python -m pytest tests/ -q` → **65 passed**
  (17 of them in `tests/test_app_demo.py`, exercising the real model, the
  gallery records, the exact all-zero wording, threshold/class-order
  preservation, invalid inputs and error sanitisation).
* **Browser QA (Playwright 1.64.1 + Firefox, 1440×1000 and 390×844):**
  **29/29 checks passed** — page load, 8-thumbnail gallery, gallery select +
  preview, four probability rows with threshold markers and text badges,
  ground truth separated from prediction, upload workflow, invalid upload
  (friendly message, no bars, no error toast, no paths), Clear, 3
  consecutive re-inferences, no page/console errors, no horizontal overflow
  at either viewport (including with results rendered).
* **Measured performance (this machine, CPU):** model load 1.44 s; first
  inference 319.6 ms (includes one-off TensorFlow tracing); steady state
  n=24 mean 229.5 ms / median 227.5 ms / min 222.2 ms / max 263.6 ms; a
  4000×3000 image completed in 269.2 ms; 50 cached `load_bundle()` calls
  took 0.0 ms total (no reload); peak RSS 877 MB; GPU devices: `[]`.
* **Consistency:** app probabilities for the three difficult gallery images
  match the recorded `failure_cases.json` values to within 0.0055.
* Screenshots from the QA run are in `/tmp/opencode/demo_qa/` (not committed).

## Model scope and limitations

The model is a **draft research prototype**, selected by the frozen fallback
rule after no candidate met the in-country accuracy (R1) or cross-country
generalisation (R3) requirements. In-country test macro-F1 is 0.624;
held-out Czech macro-F1 is only 0.185. Do not use it outside coursework or
to make real road-maintenance decisions. See `models/model-card.md` and the
repository `README.md`.
