# notebooks/ — experiments

Notebooks are the Week 2+ experiment record required by the course brief
("Notebook + baseline results" for Week 2, "Results, graphs, saved model" for
Week 3).

**Week 1 contains no notebook.** The baseline notebook can only be written
after the data is downloaded, the split manifest exists and a first training
run has produced real numbers. Writing it now would mean committing a
notebook whose outputs are invented.

## Planned notebooks

| Notebook | Week | Content |
| --- | --- | --- |
| `01_dataset_audit.ipynb` | 2 | Load the official release, run the audit, reproduce the per-country / per-class tables from `reports/research/dataset-assessment.md` |
| `02_split_manifest.ipynb` | 2 | Build the leakage-aware split, show the cluster structure, the negative-fraction balance and the held-out country |
| `03_baseline_yolov8n.ipynb` | 2 | **Arm A** — train `yolov8n.pt` on the split, record mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class AP, params, GFLOPs and latency over ≥ 3 seeds |
| `04_augmented_yolov8n.ipynb` | 3 | **Arm B** — same everything, plus the targeted road-condition pipeline; the corruption benchmark (5 families × 3 severities) and the held-out-country evaluation |
| `05_results_and_graphs.ipynb` | 3 | Result tables and plots, including the leaky-vs-grouped split comparison |

## Rules for these notebooks

* **Executed outputs only.** Every cell that produces a number must have been
  run. If a cell was not run, its output is cleared — no typed-in values.
* **Fixed seed at the top**, and the seed printed in the first cell, so a
  reader can reproduce the run.
* **No absolute local paths.** Use the repository-relative layout or the
  `PAVEGUARD_DATA_ROOT` environment variable (see `src/paveguard/config.py`).
* **No dataset or checkpoint payloads inside the notebook.** Reference them
  by path and digest.
* **A conclusion cell** at the end that states what the numbers mean, with
  the uncertainty (mean ± std over seeds, and bootstrap confidence intervals
  over scene clusters) attached — not just the best run.

## Environment note

The Week 1 environment has **CPU-only PyTorch** wheels installed and
import-verified. Training must run on a GPU host (Colab or similar); the
notebook must record which host and which device produced the numbers.
