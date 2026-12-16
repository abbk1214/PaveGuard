# models/ — trained weights

**No trained weights exist yet.** This directory is intentionally empty in
Week 1: no model has been trained as part of this project so far.

## What will land here (Week 2–3)

| File | Produced in | Notes |
| --- | --- | --- |
| `yolov8n_armA_best.pt` | Week 2 | Arm A — standard Ultralytics augmentation, leakage-aware split |
| `yolov8n_armB_best.pt` | Week 3 | Arm B — identical, plus the targeted road-condition pipeline |
| `runs/` | Week 2–3 | Full Ultralytics training artefacts (metrics, curves, `results.csv`) |

## Why nothing is committed

`.gitignore` excludes `*.pt`, `*.pth`, `*.onnx`, `*.engine`, `*.torchscript`
and `models/**/*.pt`. Git history is not a good place for binary artefacts:
they bloat every clone and every commit that touches them.

If the selected model needs to be shared, the Week 3/4 delivery will link to
it from a release asset or a Google Drive folder and record the **SHA-256**
digest of the file here, so the exact checkpoint used for the reported
numbers can be verified:

```markdown
| Checkpoint | SHA-256 | Link |
| --- | --- | --- |
| `yolov8n_armB_best.pt` | `<to be filled in Week 3>` | `<release URL>` |
```

## Reproducibility

A weight file is only meaningful together with the manifest that produced
it. Every trained checkpoint must be accompanied by:

* the split manifest (`reports/splits/split_manifest.json`) — the exact
  train/val/test file lists and the seed;
* the experiment configuration (`src/paveguard/config.py`) — model, image
  size, epochs, batch size, seed, workers, device;
* the training log (`runs/<name>/results.csv`) — the per-epoch metrics.

A checkpoint without its manifest cannot be reproduced, so it is not treated
as a result.
