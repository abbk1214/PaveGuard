# app/ — deployment code (Week 4)

**Nothing in this directory is built yet, by design.**

The course brief schedules deployment for **Week 4**:

> Week 4 — Deploy online, write final report, present — *Live app + report + slides*

Week 1 stops at the specification and the repository scaffold. Building the
Gradio app now would mean shipping an interface over a model that does not
exist yet, and any such stub would be untestable and misleading.

## What will be built here (Week 4)

| File | Purpose |
| --- | --- |
| `app.py` | Gradio application: image upload → annotated image + class/confidence table |
| `predictor.py` | Loads the selected checkpoint and runs inference with the same preprocessing used in evaluation |
| `requirements-app.txt` | Deployment-only dependencies (if they diverge from the training environment) |
| `README.md` | How to run locally and how the hosted instance was deployed |

## Pre-registered specification

Carried over from `reports/research/research-gap.md` §4, Objective 3:

* **Input:** one uploaded road image.
* **Output:** the annotated image plus the detected damage class, bounding
  box and confidence score for each detection, for the four RDD2022 classes
  (`D00`, `D10`, `D20`, `D40`).
* **Checkpoint:** selected by the pre-registered rule — Arm B unless it fails
  Objective 2's success criterion, in which case Arm A is deployed. The
  selection is made from the recorded metrics, not by preference.
* **Reported latency:** the measured inference latency of the *deployed*
  model, on the hardware it is actually running on — not the training-time
  benchmark.
* **Failure behaviour:** the app must state clearly when a model file is
  missing or an image cannot be read, rather than failing silently.

## Constraints carried into Week 4

* The deployment handles **road images only**. No personal, medical or
  government identifier is requested, stored or displayed — the form takes an
  image and returns a damage class, a bounding box and a confidence score.
* The app is a **demonstration of a student research prototype**. It must
  not present itself as a certified road-inspection product or as affiliated
  with any government agency.
* Deployment happens only with explicit authorisation.
