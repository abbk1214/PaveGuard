# app/ — PaveGuard Gradio demo

A minimal **local** Gradio interface over the selected TensorFlow/Keras Sequential classifier. It is an educational screening prototype, not a deployment.

## Run

```bash
# from the repository root, with .venv active and the exported model present
python app/app.py
# open http://127.0.0.1:7860
```

Prerequisites: `models/model.keras`, `models/model_metadata.json` and `models/thresholds.json`. Regenerate them with:

```bash
python scripts/export_selected_model.py
```

The app reads the model once at startup (`load_bundle`); if the files are missing it raises a clear error telling you to export the selected model.

## What the demo does

1. Upload a road photograph (JPG / PNG / WebP) in the image box.
2. Click **Analyze Road**.
3. The selected `efficientnet_b0` classifier (seed 20241208, 128×128 input) returns:
   * a screening summary stating how many of the four supported classes are above their validation-tuned thresholds;
   * a table of D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole with probability, threshold and pass/fail;
   * measured inference time on the host CPU (resize + forward pass, batch size 1) — first call includes one-off TensorFlow tracing, so it is slower than subsequent calls;
   * the model identity and demo limitations.

**Input validation:** empty input, missing/unreadable files, empty files, files over 20 MB and non-image uploads return a clear message and never a fabricated prediction. **Clear** resets the image and output.

## What the demo deliberately does NOT do

* No bounding boxes, localisation, severity, repair-cost or road-safety assessment.
* No claim that "no class above threshold" means the road is undamaged.
* No collection, storage or transmission of uploaded images by any backend of this repository; the Gradio server runs locally only.
* No affiliation with any government agency; not legal, insurance, engineering or safety advice.

## Verified evidence

* Headless inference checks: invalid inputs rejected; sample D00 image returned D00 0.782 and D10 0.389 above thresholds.
* Browser test (Playwright + Firefox, 1440×1000 and 390×844): page loaded with title "PaveGuard — Road Damage Analysis"; empty **Analyze Road** showed a validation message; uploading `data/samples/classification/03_D00_China_Drone_000007.jpg` and clicking **Analyze Road** displayed D00 0.782 and D10 0.389 (2 of 4 classes flagged) with inference time; uploading a text file as an invalid image was rejected without producing a screening summary; no page errors and zero horizontal overflow at 390 px.
* Screenshots from the test run are in `/tmp/opencode/gradio-*.png` (not committed).

## Model scope and limitations

The model is a **draft research prototype**, selected by the frozen fallback rule after no candidate met the in-country accuracy or cross-country generalisation requirements. Held-out Czech macro-F1 is only 0.185. Do not use it outside coursework or to make real road-maintenance decisions. See `models/model-card.md` and `README.md`.
