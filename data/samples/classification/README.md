# RDD2022 classification sample

Small deterministic sample copied from the official RDD2022 training data
for quick inspection and smoke tests. **Not for training evaluation.**

| File | Subset | Labels | Names |
| --- | --- | --- | --- |
| `01_negative_China_Drone_000023.jpg` | China_Drone | none (negative) | negative road image |
| `02_D10_China_Drone_000000.jpg` | China_Drone | D10 | transverse crack |
| `03_D00_China_Drone_000007.jpg` | China_Drone | D00 | longitudinal crack |
| `04_D20_China_Drone_000012.jpg` | China_Drone | D20 | alligator crack |
| `05_D40_China_Drone_000048.jpg` | China_Drone | D40 | pothole |

**Source:** RDD2022 Figshare release, DOI `10.6084/m9.figshare.21431547.v1`.
**Licence:** CC BY-SA 4.0 (images and annotations).
These files remain under CC BY-SA 4.0; attribution to the RDD2022 authors is required.
The full corpus is not included; obtain it with `data/download_rdd2022.py`
or the per-country range helper `scripts/fetch_rdd2022_country.py`.
