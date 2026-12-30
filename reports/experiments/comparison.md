# PaveGuard classification — candidate comparison

Thresholds frozen in `reports/research/ccp-protocol.md` (16 Dec 2026, before training).

| Run | Arch | Seed | Epochs | Train min | In-country macro-F1 | In-country min class F1 | Min recall | Held-out macro-F1 | Drop (pp) | Latency ms | Model MB | Params |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom_cnn_seed20241208 | custom_cnn | 20241208 | 16 | 42.0 | 0.559 | 0.402 | 0.453 | 0.058 | 50.1 | 4.0 | 1.30 | 106,916 |
| efficientnet_b0_seed7 | efficientnet_b0 | 7 | 20 | 40.1 | 0.621 | 0.512 | 0.491 | 0.183 | 43.9 | 19.2 | 16.32 | 4,054,695 |
| efficientnet_b0_seed19 | efficientnet_b0 | 19 | 20 | 41.5 | 0.629 | 0.524 | 0.564 | 0.173 | 45.6 | 20.4 | 16.32 | 4,054,695 |
| efficientnet_b0_seed20241208 | efficientnet_b0 | 20241208 | 20 | 44.0 | 0.624 | 0.521 | 0.540 | 0.185 | 43.9 | 21.6 | 16.32 | 4,054,695 |
| efficientnet_b0_v2_seed20241208 | efficientnet_b0 | 20241208 | 27 | 200.8 | 0.675 | 0.566 | 0.606 | 0.211 | 46.4 | 66.6 | 40.43 | 4,054,695 |
| mobilenet_v2_seed20241208 | mobilenet_v2 | 20241208 | 17 | 21.4 | 0.622 | 0.531 | 0.610 | 0.140 | 48.2 | 15.0 | 9.24 | 2,263,108 |

## Requirement checks

| Run | R1 macro-F1 ≥0.65 | R1 min class F1 ≥0.45 | R2 recall ≥0.50 | R3 held-out ≥0.45 | R3 drop ≤20 pp | R4 size ≤25 MB | R4 latency ≤150 ms | R4 params ≤5M |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| custom_cnn_seed20241208 | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS | PASS |
| efficientnet_b0_seed7 | FAIL | PASS | FAIL | FAIL | FAIL | PASS | PASS | PASS |
| efficientnet_b0_seed19 | FAIL | PASS | PASS | FAIL | FAIL | PASS | PASS | PASS |
| efficientnet_b0_seed20241208 | FAIL | PASS | PASS | FAIL | FAIL | PASS | PASS | PASS |
| efficientnet_b0_v2_seed20241208 | PASS | PASS | PASS | FAIL | FAIL | FAIL | PASS | PASS |
| mobilenet_v2_seed20241208 | FAIL | PASS | PASS | FAIL | FAIL | PASS | PASS | PASS |

**Selection rule:** R4-compliant candidate with highest held-out-country macro-F1 among those meeting R1/R2; if none meets R1/R2, best R4-compliant held-out macro-F1 with shortfalls reported.
**Selected run:** `efficientnet_b0_seed20241208` (efficientnet_b0, seed 20241208)
**Selection applies to the pre-registered primary seed 20241208**; additional seeds are stability replicates and do not change the architecture choice.
**Fallback used:** True

## Replicate-seed stability (selected architecture)

| Architecture | Seed | Epochs | Train min | In-country macro-F1 | Held-out macro-F1 | Latency ms | Model MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| efficientnet_b0 | 7 | 20 | 40.1 | 0.621 | 0.183 | 19.2 | 16.32 |
| efficientnet_b0 | 19 | 20 | 41.5 | 0.629 | 0.173 | 20.4 | 16.32 |
| efficientnet_b0 | 20241208 | 20 | 44.0 | 0.624 | 0.185 | 21.6 | 16.32 |
| efficientnet_b0 | 20241208 | 27 | 200.8 | 0.675 | 0.211 | 66.6 | 40.43 |

Across seeds for `efficientnet_b0` (n=4): in-country macro-F1 mean 0.637 (sd 0.025); held-out macro-F1 mean 0.188 (sd 0.016).
