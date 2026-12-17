# PaveGuard model card (selected classifier)

**Selected run:** `efficientnet_b0_seed20241208` · **Architecture:** `efficientnet_b0`
(**TensorFlow/Keras Sequential**) · **Seed:** 20241208
**Model file:** `models/model.keras` (16.32 MB, SHA-256 `f5b3032121173c5d…`)
**Parameters:** 4,054,695 total
(5,124 trainable; frozen transfer base where applicable)

## Intended use

Educational image-level screening of a road photograph for the **presence** of
the four RDD2022 damage classes (D00 longitudinal crack, D10 transverse crack,
D20 alligator crack, D40 pothole). The model outputs four independent
probabilities and thresholds; it does **not** draw boxes, measure severity or
cost, or decide whether a road is safe.

## Selected-run metrics (validation-tuned thresholds, frozen before test)

In-country test macro-F1: **0.624** (micro-F1 0.666,
exact-match 0.421, Hamming loss 0.193).
Held-out Czech macro-F1: **0.185** — a negative domain-shift
result, not evidence of cross-country reliability. Requirement thresholds and
shortfalls are recorded in `reports/experiments/comparison.md` and the CCP report.

| Class | Name | Precision | Recall | F1 | Threshold |
| --- | --- | ---: | ---: | ---: | ---: |
| D00 | longitudinal crack | 0.777 | 0.798 | 0.788 | 0.50 |
| D10 | transverse crack | 0.541 | 0.856 | 0.663 | 0.30 |
| D20 | alligator crack | 0.439 | 0.642 | 0.521 | 0.20 |
| D40 | pothole | 0.507 | 0.540 | 0.523 | 0.25 |

Batch-1 CPU latency measured during the run: 21.6 ms/image at 128×128.

## Data and licence

Derived from the official RDD2022 release (DOI `10.6084/m9.figshare.21431547.v1`),
licence **CC BY-SA 4.0**. The model is a derived artefact; retain attribution and
share-alike terms when redistributing.

## Limitations and misuse

- Classification only; it cannot localise damage or prioritise repairs.
- Trained on a five-subset RDD2022 extract (China_MotorBike, China_Drone,
  United_States, India, Czech held out); not validated worldwide.
- Held-out-country performance is poor; thresholds are calibrated on the
  in-country validation split and may not transfer.
- Not for legal, insurance, engineering, safety or government decisions.
  Independent student project; no government or SSA affiliation.
- Demo only: not a deployed service. Review predictions before acting.
