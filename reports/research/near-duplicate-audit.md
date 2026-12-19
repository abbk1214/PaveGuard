# PaveGuard — near-duplicate / data-leakage audit

**Generated:** 2026-12-19T09:15:48+00:00 · **Script:** `scripts/audit_near_duplicates.py` ·
**Status:** LEAKAGE CHECK PASSED

**No cross-partition near-duplicate contamination detected.** Every NCC-confirmed near-duplicate cluster is confined to a single partition (train / validation / in-country test / held-out Czech).

This audit re-derives the leakage evidence from the extracted image corpus
using the *same* functions and thresholds as the committed split builder
(`scripts/build_split_manifest.py`). It does not modify the split or any
experiment result.

## Evidence

| # | Required evidence | Result |
| ---: | --- | --- |
| 1 | Total images examined | **19,718** images (SHA-256 + 16x16 aHash computed for each) |
| 2 | Exact SHA-256 duplicate count | **1** duplicate group(s); **1** image dropped: `United_States/train/images/United_States_003917.jpg` |
| 3 | Perceptual-hash candidate pairs | **25,873** pairs (16x16 average-hash / aHash, Hamming <= 8, within sub-dataset) |
| 4 | NCC-verified near-duplicate pairs | **25,213** pairs at 64x64 grayscale NCC >= 0.75 (660 candidate pairs rejected by pixel confirmation) |
| 5 | Cluster count and membership | **386** multi-member cluster(s) before NCC confirmation, **380** after (16,889 total groups incl. singletons) — full membership in the JSON |
| 6 | Cross-partition near-duplicate pairs | **0** |
| 7 | Removed image IDs and reasons | `United_States/train/images/United_States_003917.jpg` — byte-identical (SHA-256) duplicate |
| 8 | Final split membership | train 11,820 · val 2,534 · test 2,534 · held-out 2,829 = 19,717 (per-image lists in `split-manifest.json`, SHA-256 `79151f4bc31e1cce…`) |
| 9 | Script / configuration | `scripts/audit_near_duplicates.py`; thresholds from the committed split policy: aHash Hamming <= 8, min cluster size 2, NCC >= 0.75 (64x64), held-out `Czech`, seed 20241208 |
| 10 | Output hashes | `near-duplicate-audit.json` SHA-256 `e2ad7b1534450bb355a3369c1ba1d82faa8039093999dd977df537c94af3c0f3` |

## Confirmed near-duplicate clusters (after NCC confirmation)

| Cluster | Size | Partitions | Members (first 12; full list in JSON) |
| --- | ---: | --- | --- |
| `India/cluster/00167` | 1037 | train | India/train/images/India_000010.jpg<br>India/train/images/India_000014.jpg<br>India/train/images/India_000017.jpg<br>India/train/images/India_000019.jpg<br>India/train/images/India_000024.jpg<br>India/train/images/India_000027.jpg<br>India/train/images/India_000028.jpg<br>India/train/images/India_000038.jpg<br>India/train/images/India_000042.jpg<br>India/train/images/India_000047.jpg<br>India/train/images/India_000055.jpg<br>India/train/images/India_000075.jpg<br>… +1025 more |
| `Czech/cluster/00069` | 659 | held_out | Czech/train/images/Czech_000010.jpg<br>Czech/train/images/Czech_000013.jpg<br>Czech/train/images/Czech_000020.jpg<br>Czech/train/images/Czech_000024.jpg<br>Czech/train/images/Czech_000027.jpg<br>Czech/train/images/Czech_000032.jpg<br>Czech/train/images/Czech_000047.jpg<br>Czech/train/images/Czech_000050.jpg<br>Czech/train/images/Czech_000066.jpg<br>Czech/train/images/Czech_000077.jpg<br>Czech/train/images/Czech_000083.jpg<br>Czech/train/images/Czech_000105.jpg<br>… +647 more |
| `United_States/cluster/00030` | 207 | test | United_States/train/images/United_States_000002.jpg<br>United_States/train/images/United_States_000011.jpg<br>United_States/train/images/United_States_000029.jpg<br>United_States/train/images/United_States_000031.jpg<br>United_States/train/images/United_States_000067.jpg<br>United_States/train/images/United_States_000098.jpg<br>United_States/train/images/United_States_000108.jpg<br>United_States/train/images/United_States_000129.jpg<br>United_States/train/images/United_States_000136.jpg<br>United_States/train/images/United_States_000138.jpg<br>United_States/train/images/United_States_000157.jpg<br>United_States/train/images/United_States_000232.jpg<br>… +195 more |
| `Czech/cluster/00070` | 109 | held_out | Czech/train/images/Czech_000000.jpg<br>Czech/train/images/Czech_000009.jpg<br>Czech/train/images/Czech_000017.jpg<br>Czech/train/images/Czech_000054.jpg<br>Czech/train/images/Czech_000062.jpg<br>Czech/train/images/Czech_000101.jpg<br>Czech/train/images/Czech_000107.jpg<br>Czech/train/images/Czech_000108.jpg<br>Czech/train/images/Czech_000197.jpg<br>Czech/train/images/Czech_000208.jpg<br>Czech/train/images/Czech_000250.jpg<br>Czech/train/images/Czech_000370.jpg<br>… +97 more |
| `China_Drone/cluster/00011` | 32 | train | China_Drone/train/images/China_Drone_000091.jpg<br>China_Drone/train/images/China_Drone_000191.jpg<br>China_Drone/train/images/China_Drone_000220.jpg<br>China_Drone/train/images/China_Drone_000271.jpg<br>China_Drone/train/images/China_Drone_000279.jpg<br>China_Drone/train/images/China_Drone_000366.jpg<br>China_Drone/train/images/China_Drone_000404.jpg<br>China_Drone/train/images/China_Drone_000641.jpg<br>China_Drone/train/images/China_Drone_000726.jpg<br>China_Drone/train/images/China_Drone_000741.jpg<br>China_Drone/train/images/China_Drone_000759.jpg<br>China_Drone/train/images/China_Drone_000985.jpg<br>… +20 more |
| `China_Drone/cluster/00048` | 29 | train | China_Drone/train/images/China_Drone_000010.jpg<br>China_Drone/train/images/China_Drone_000196.jpg<br>China_Drone/train/images/China_Drone_000261.jpg<br>China_Drone/train/images/China_Drone_000297.jpg<br>China_Drone/train/images/China_Drone_000351.jpg<br>China_Drone/train/images/China_Drone_000394.jpg<br>China_Drone/train/images/China_Drone_000499.jpg<br>China_Drone/train/images/China_Drone_000744.jpg<br>China_Drone/train/images/China_Drone_000746.jpg<br>China_Drone/train/images/China_Drone_000911.jpg<br>China_Drone/train/images/China_Drone_001035.jpg<br>China_Drone/train/images/China_Drone_001059.jpg<br>… +17 more |
| `China_Drone/cluster/00001` | 27 | train | China_Drone/train/images/China_Drone_000005.jpg<br>China_Drone/train/images/China_Drone_000134.jpg<br>China_Drone/train/images/China_Drone_000408.jpg<br>China_Drone/train/images/China_Drone_000476.jpg<br>China_Drone/train/images/China_Drone_000478.jpg<br>China_Drone/train/images/China_Drone_000756.jpg<br>China_Drone/train/images/China_Drone_000987.jpg<br>China_Drone/train/images/China_Drone_001291.jpg<br>China_Drone/train/images/China_Drone_001377.jpg<br>China_Drone/train/images/China_Drone_001383.jpg<br>China_Drone/train/images/China_Drone_001456.jpg<br>China_Drone/train/images/China_Drone_001460.jpg<br>… +15 more |
| `China_Drone/cluster/00018` | 26 | train | China_Drone/train/images/China_Drone_000328.jpg<br>China_Drone/train/images/China_Drone_000500.jpg<br>China_Drone/train/images/China_Drone_000600.jpg<br>China_Drone/train/images/China_Drone_000626.jpg<br>China_Drone/train/images/China_Drone_000667.jpg<br>China_Drone/train/images/China_Drone_000706.jpg<br>China_Drone/train/images/China_Drone_000714.jpg<br>China_Drone/train/images/China_Drone_001056.jpg<br>China_Drone/train/images/China_Drone_001063.jpg<br>China_Drone/train/images/China_Drone_001215.jpg<br>China_Drone/train/images/China_Drone_001345.jpg<br>China_Drone/train/images/China_Drone_001351.jpg<br>… +14 more |
| `China_Drone/cluster/00037` | 18 | test | China_Drone/train/images/China_Drone_000387.jpg<br>China_Drone/train/images/China_Drone_000519.jpg<br>China_Drone/train/images/China_Drone_000633.jpg<br>China_Drone/train/images/China_Drone_000659.jpg<br>China_Drone/train/images/China_Drone_000692.jpg<br>China_Drone/train/images/China_Drone_000729.jpg<br>China_Drone/train/images/China_Drone_000784.jpg<br>China_Drone/train/images/China_Drone_000966.jpg<br>China_Drone/train/images/China_Drone_000975.jpg<br>China_Drone/train/images/China_Drone_001337.jpg<br>China_Drone/train/images/China_Drone_001420.jpg<br>China_Drone/train/images/China_Drone_001436.jpg<br>… +6 more |
| `India/cluster/00031` | 14 | train | India/train/images/India_000254.jpg<br>India/train/images/India_000928.jpg<br>India/train/images/India_002589.jpg<br>India/train/images/India_004454.jpg<br>India/train/images/India_005018.jpg<br>India/train/images/India_005226.jpg<br>India/train/images/India_005507.jpg<br>India/train/images/India_006525.jpg<br>India/train/images/India_006620.jpg<br>India/train/images/India_006625.jpg<br>India/train/images/India_006982.jpg<br>India/train/images/India_007126.jpg<br>… +2 more |
| `United_States/cluster/00032` | 12 | train | United_States/train/images/United_States_000935.jpg<br>United_States/train/images/United_States_000965.jpg<br>United_States/train/images/United_States_001150.jpg<br>United_States/train/images/United_States_002072.jpg<br>United_States/train/images/United_States_002173.jpg<br>United_States/train/images/United_States_002212.jpg<br>United_States/train/images/United_States_002420.jpg<br>United_States/train/images/United_States_003438.jpg<br>United_States/train/images/United_States_003481.jpg<br>United_States/train/images/United_States_003762.jpg<br>United_States/train/images/United_States_004115.jpg<br>United_States/train/images/United_States_004364.jpg |
| `China_MotorBike/cluster/00000` | 10 | val | China_MotorBike/train/images/China_MotorBike_000000.jpg<br>China_MotorBike/train/images/China_MotorBike_000276.jpg<br>China_MotorBike/train/images/China_MotorBike_000691.jpg<br>China_MotorBike/train/images/China_MotorBike_000936.jpg<br>China_MotorBike/train/images/China_MotorBike_001126.jpg<br>China_MotorBike/train/images/China_MotorBike_001223.jpg<br>China_MotorBike/train/images/China_MotorBike_001394.jpg<br>China_MotorBike/train/images/China_MotorBike_001436.jpg<br>China_MotorBike/train/images/China_MotorBike_001656.jpg<br>China_MotorBike/train/images/China_MotorBike_001765.jpg |
| `China_MotorBike/cluster/00018` | 10 | train | China_MotorBike/train/images/China_MotorBike_000017.jpg<br>China_MotorBike/train/images/China_MotorBike_000092.jpg<br>China_MotorBike/train/images/China_MotorBike_000251.jpg<br>China_MotorBike/train/images/China_MotorBike_000284.jpg<br>China_MotorBike/train/images/China_MotorBike_000470.jpg<br>China_MotorBike/train/images/China_MotorBike_000506.jpg<br>China_MotorBike/train/images/China_MotorBike_000983.jpg<br>China_MotorBike/train/images/China_MotorBike_001491.jpg<br>China_MotorBike/train/images/China_MotorBike_001496.jpg<br>China_MotorBike/train/images/China_MotorBike_001745.jpg |
| `China_MotorBike/cluster/00050` | 10 | test | China_MotorBike/train/images/China_MotorBike_000118.jpg<br>China_MotorBike/train/images/China_MotorBike_000292.jpg<br>China_MotorBike/train/images/China_MotorBike_001008.jpg<br>China_MotorBike/train/images/China_MotorBike_001265.jpg<br>China_MotorBike/train/images/China_MotorBike_001276.jpg<br>China_MotorBike/train/images/China_MotorBike_001492.jpg<br>China_MotorBike/train/images/China_MotorBike_001542.jpg<br>China_MotorBike/train/images/China_MotorBike_001667.jpg<br>China_MotorBike/train/images/China_MotorBike_001717.jpg<br>China_MotorBike/train/images/China_MotorBike_001796.jpg |
| `Czech/cluster/00026` | 10 | held_out | Czech/train/images/Czech_000652.jpg<br>Czech/train/images/Czech_000707.jpg<br>Czech/train/images/Czech_000740.jpg<br>Czech/train/images/Czech_001350.jpg<br>Czech/train/images/Czech_001818.jpg<br>Czech/train/images/Czech_002259.jpg<br>Czech/train/images/Czech_002375.jpg<br>Czech/train/images/Czech_002531.jpg<br>Czech/train/images/Czech_002943.jpg<br>Czech/train/images/Czech_003280.jpg |
| `Czech/cluster/00052` | 10 | held_out | Czech/train/images/Czech_000126.jpg<br>Czech/train/images/Czech_000895.jpg<br>Czech/train/images/Czech_001024.jpg<br>Czech/train/images/Czech_001721.jpg<br>Czech/train/images/Czech_001742.jpg<br>Czech/train/images/Czech_002142.jpg<br>Czech/train/images/Czech_002411.jpg<br>Czech/train/images/Czech_002568.jpg<br>Czech/train/images/Czech_002645.jpg<br>Czech/train/images/Czech_002699.jpg |
| `India/cluster/00150` | 10 | val | India/train/images/India_000519.jpg<br>India/train/images/India_000644.jpg<br>India/train/images/India_000718.jpg<br>India/train/images/India_002702.jpg<br>India/train/images/India_002847.jpg<br>India/train/images/India_005163.jpg<br>India/train/images/India_005473.jpg<br>India/train/images/India_005949.jpg<br>India/train/images/India_006896.jpg<br>India/train/images/India_009118.jpg |
| `Czech/cluster/00028` | 9 | held_out | Czech/train/images/Czech_000258.jpg<br>Czech/train/images/Czech_000302.jpg<br>Czech/train/images/Czech_000702.jpg<br>Czech/train/images/Czech_000719.jpg<br>Czech/train/images/Czech_000750.jpg<br>Czech/train/images/Czech_001039.jpg<br>Czech/train/images/Czech_001722.jpg<br>Czech/train/images/Czech_003238.jpg<br>Czech/train/images/Czech_003259.jpg |
| `China_Drone/cluster/00014` | 8 | train | China_Drone/train/images/China_Drone_000197.jpg<br>China_Drone/train/images/China_Drone_000464.jpg<br>China_Drone/train/images/China_Drone_000553.jpg<br>China_Drone/train/images/China_Drone_001092.jpg<br>China_Drone/train/images/China_Drone_001452.jpg<br>China_Drone/train/images/China_Drone_002002.jpg<br>China_Drone/train/images/China_Drone_002160.jpg<br>China_Drone/train/images/China_Drone_002339.jpg |
| `China_Drone/cluster/00032` | 8 | train | China_Drone/train/images/China_Drone_000710.jpg<br>China_Drone/train/images/China_Drone_000774.jpg<br>China_Drone/train/images/China_Drone_000916.jpg<br>China_Drone/train/images/China_Drone_001110.jpg<br>China_Drone/train/images/China_Drone_001146.jpg<br>China_Drone/train/images/China_Drone_001346.jpg<br>China_Drone/train/images/China_Drone_001431.jpg<br>China_Drone/train/images/China_Drone_001703.jpg |
| `China_MotorBike/cluster/00002` | 8 | train | China_MotorBike/train/images/China_MotorBike_000072.jpg<br>China_MotorBike/train/images/China_MotorBike_000181.jpg<br>China_MotorBike/train/images/China_MotorBike_000433.jpg<br>China_MotorBike/train/images/China_MotorBike_000514.jpg<br>China_MotorBike/train/images/China_MotorBike_000987.jpg<br>China_MotorBike/train/images/China_MotorBike_001106.jpg<br>China_MotorBike/train/images/China_MotorBike_001361.jpg<br>China_MotorBike/train/images/China_MotorBike_001741.jpg |
| `India/cluster/00042` | 8 | train | India/train/images/India_000552.jpg<br>India/train/images/India_001367.jpg<br>India/train/images/India_002563.jpg<br>India/train/images/India_004003.jpg<br>India/train/images/India_004065.jpg<br>India/train/images/India_005611.jpg<br>India/train/images/India_006318.jpg<br>India/train/images/India_009226.jpg |
| `India/cluster/00154` | 8 | val | India/train/images/India_000175.jpg<br>India/train/images/India_002517.jpg<br>India/train/images/India_005845.jpg<br>India/train/images/India_005979.jpg<br>India/train/images/India_006125.jpg<br>India/train/images/India_006161.jpg<br>India/train/images/India_007535.jpg<br>India/train/images/India_009585.jpg |
| `China_Drone/cluster/00002` | 7 | train | China_Drone/train/images/China_Drone_000006.jpg<br>China_Drone/train/images/China_Drone_000175.jpg<br>China_Drone/train/images/China_Drone_000907.jpg<br>China_Drone/train/images/China_Drone_001127.jpg<br>China_Drone/train/images/China_Drone_001886.jpg<br>China_Drone/train/images/China_Drone_002111.jpg<br>China_Drone/train/images/China_Drone_002188.jpg |
| `China_Drone/cluster/00042` | 7 | train | China_Drone/train/images/China_Drone_000032.jpg<br>China_Drone/train/images/China_Drone_000179.jpg<br>China_Drone/train/images/China_Drone_001159.jpg<br>China_Drone/train/images/China_Drone_001250.jpg<br>China_Drone/train/images/China_Drone_001271.jpg<br>China_Drone/train/images/China_Drone_001809.jpg<br>China_Drone/train/images/China_Drone_002297.jpg |
| `India/cluster/00082` | 7 | test | India/train/images/India_000525.jpg<br>India/train/images/India_001933.jpg<br>India/train/images/India_002819.jpg<br>India/train/images/India_004584.jpg<br>India/train/images/India_005006.jpg<br>India/train/images/India_006679.jpg<br>India/train/images/India_008825.jpg |
| `India/cluster/00101` | 7 | train | India/train/images/India_003608.jpg<br>India/train/images/India_005055.jpg<br>India/train/images/India_006089.jpg<br>India/train/images/India_007764.jpg<br>India/train/images/India_008222.jpg<br>India/train/images/India_008402.jpg<br>India/train/images/India_008692.jpg |
| `China_Drone/cluster/00026` | 6 | train | China_Drone/train/images/China_Drone_000117.jpg<br>China_Drone/train/images/China_Drone_000543.jpg<br>China_Drone/train/images/China_Drone_001191.jpg<br>China_Drone/train/images/China_Drone_001833.jpg<br>China_Drone/train/images/China_Drone_001935.jpg<br>China_Drone/train/images/China_Drone_002291.jpg |
| `China_Drone/cluster/00036` | 6 | train | China_Drone/train/images/China_Drone_000935.jpg<br>China_Drone/train/images/China_Drone_001119.jpg<br>China_Drone/train/images/China_Drone_001190.jpg<br>China_Drone/train/images/China_Drone_001595.jpg<br>China_Drone/train/images/China_Drone_001829.jpg<br>China_Drone/train/images/China_Drone_002316.jpg |
| `China_MotorBike/cluster/00013` | 6 | train | China_MotorBike/train/images/China_MotorBike_000207.jpg<br>China_MotorBike/train/images/China_MotorBike_000602.jpg<br>China_MotorBike/train/images/China_MotorBike_000697.jpg<br>China_MotorBike/train/images/China_MotorBike_000720.jpg<br>China_MotorBike/train/images/China_MotorBike_000972.jpg<br>China_MotorBike/train/images/China_MotorBike_001927.jpg |
| `Czech/cluster/00004` | 6 | held_out | Czech/train/images/Czech_000160.jpg<br>Czech/train/images/Czech_000856.jpg<br>Czech/train/images/Czech_001073.jpg<br>Czech/train/images/Czech_001738.jpg<br>Czech/train/images/Czech_002160.jpg<br>Czech/train/images/Czech_003464.jpg |
| `India/cluster/00032` | 6 | val | India/train/images/India_000945.jpg<br>India/train/images/India_002664.jpg<br>India/train/images/India_003143.jpg<br>India/train/images/India_008297.jpg<br>India/train/images/India_008544.jpg<br>India/train/images/India_009528.jpg |
| `India/cluster/00048` | 6 | train | India/train/images/India_001630.jpg<br>India/train/images/India_003495.jpg<br>India/train/images/India_004416.jpg<br>India/train/images/India_005625.jpg<br>India/train/images/India_005675.jpg<br>India/train/images/India_007074.jpg |
| `India/cluster/00086` | 6 | train | India/train/images/India_000036.jpg<br>India/train/images/India_002155.jpg<br>India/train/images/India_002998.jpg<br>India/train/images/India_005276.jpg<br>India/train/images/India_008673.jpg<br>India/train/images/India_009603.jpg |
| `India/cluster/00109` | 6 | train | India/train/images/India_000444.jpg<br>India/train/images/India_001863.jpg<br>India/train/images/India_002255.jpg<br>India/train/images/India_003841.jpg<br>India/train/images/India_004533.jpg<br>India/train/images/India_006813.jpg |
| `China_Drone/cluster/00008` | 5 | train | China_Drone/train/images/China_Drone_000047.jpg<br>China_Drone/train/images/China_Drone_000066.jpg<br>China_Drone/train/images/China_Drone_001252.jpg<br>China_Drone/train/images/China_Drone_001384.jpg<br>China_Drone/train/images/China_Drone_001819.jpg |
| `China_Drone/cluster/00010` | 5 | train | China_Drone/train/images/China_Drone_000083.jpg<br>China_Drone/train/images/China_Drone_000752.jpg<br>China_Drone/train/images/China_Drone_001134.jpg<br>China_Drone/train/images/China_Drone_001136.jpg<br>China_Drone/train/images/China_Drone_001492.jpg |
| `China_Drone/cluster/00024` | 5 | train | China_Drone/train/images/China_Drone_000383.jpg<br>China_Drone/train/images/China_Drone_000622.jpg<br>China_Drone/train/images/China_Drone_001093.jpg<br>China_Drone/train/images/China_Drone_002065.jpg<br>China_Drone/train/images/China_Drone_002215.jpg |
| `China_MotorBike/cluster/00004` | 5 | train | China_MotorBike/train/images/China_MotorBike_000083.jpg<br>China_MotorBike/train/images/China_MotorBike_000460.jpg<br>China_MotorBike/train/images/China_MotorBike_001017.jpg<br>China_MotorBike/train/images/China_MotorBike_001501.jpg<br>China_MotorBike/train/images/China_MotorBike_001782.jpg |
| `China_MotorBike/cluster/00005` | 5 | test | China_MotorBike/train/images/China_MotorBike_000090.jpg<br>China_MotorBike/train/images/China_MotorBike_000219.jpg<br>China_MotorBike/train/images/China_MotorBike_000867.jpg<br>China_MotorBike/train/images/China_MotorBike_001793.jpg<br>China_MotorBike/train/images/China_MotorBike_001883.jpg |
| `China_MotorBike/cluster/00025` | 5 | test | China_MotorBike/train/images/China_MotorBike_000378.jpg<br>China_MotorBike/train/images/China_MotorBike_000381.jpg<br>China_MotorBike/train/images/China_MotorBike_001252.jpg<br>China_MotorBike/train/images/China_MotorBike_001323.jpg<br>China_MotorBike/train/images/China_MotorBike_001620.jpg |
| `Czech/cluster/00009` | 5 | held_out | Czech/train/images/Czech_000220.jpg<br>Czech/train/images/Czech_000301.jpg<br>Czech/train/images/Czech_001143.jpg<br>Czech/train/images/Czech_002152.jpg<br>Czech/train/images/Czech_002848.jpg |
| `Czech/cluster/00013` | 5 | held_out | Czech/train/images/Czech_000315.jpg<br>Czech/train/images/Czech_000351.jpg<br>Czech/train/images/Czech_000909.jpg<br>Czech/train/images/Czech_001128.jpg<br>Czech/train/images/Czech_002840.jpg |
| `Czech/cluster/00038` | 5 | held_out | Czech/train/images/Czech_000798.jpg<br>Czech/train/images/Czech_001171.jpg<br>Czech/train/images/Czech_001259.jpg<br>Czech/train/images/Czech_001318.jpg<br>Czech/train/images/Czech_001389.jpg |
| `Czech/cluster/00049` | 5 | held_out | Czech/train/images/Czech_000403.jpg<br>Czech/train/images/Czech_000882.jpg<br>Czech/train/images/Czech_001111.jpg<br>Czech/train/images/Czech_001458.jpg<br>Czech/train/images/Czech_003478.jpg |
| `India/cluster/00002` | 5 | train | India/train/images/India_000046.jpg<br>India/train/images/India_003035.jpg<br>India/train/images/India_004319.jpg<br>India/train/images/India_006829.jpg<br>India/train/images/India_009390.jpg |
| `India/cluster/00164` | 5 | train | India/train/images/India_004110.jpg<br>India/train/images/India_004290.jpg<br>India/train/images/India_007595.jpg<br>India/train/images/India_008468.jpg<br>India/train/images/India_009842.jpg |
| `United_States/cluster/00007` | 5 | train | United_States/train/images/United_States_000781.jpg<br>United_States/train/images/United_States_001742.jpg<br>United_States/train/images/United_States_002528.jpg<br>United_States/train/images/United_States_003037.jpg<br>United_States/train/images/United_States_003857.jpg |
| `China_Drone/cluster/00004` | 4 | train | China_Drone/train/images/China_Drone_000034.jpg<br>China_Drone/train/images/China_Drone_000619.jpg<br>China_Drone/train/images/China_Drone_001599.jpg<br>China_Drone/train/images/China_Drone_002151.jpg |
| `China_Drone/cluster/00012` | 4 | train | China_Drone/train/images/China_Drone_000108.jpg<br>China_Drone/train/images/China_Drone_000505.jpg<br>China_Drone/train/images/China_Drone_001358.jpg<br>China_Drone/train/images/China_Drone_001537.jpg |
| `China_Drone/cluster/00023` | 4 | train | China_Drone/train/images/China_Drone_000369.jpg<br>China_Drone/train/images/China_Drone_000558.jpg<br>China_Drone/train/images/China_Drone_000645.jpg<br>China_Drone/train/images/China_Drone_002146.jpg |
| `China_Drone/cluster/00028` | 4 | train | China_Drone/train/images/China_Drone_000596.jpg<br>China_Drone/train/images/China_Drone_000979.jpg<br>China_Drone/train/images/China_Drone_001821.jpg<br>China_Drone/train/images/China_Drone_001823.jpg |
| `China_Drone/cluster/00030` | 4 | train | China_Drone/train/images/China_Drone_000693.jpg<br>China_Drone/train/images/China_Drone_001381.jpg<br>China_Drone/train/images/China_Drone_001912.jpg<br>China_Drone/train/images/China_Drone_002397.jpg |
| `China_Drone/cluster/00044` | 4 | train | China_Drone/train/images/China_Drone_000193.jpg<br>China_Drone/train/images/China_Drone_000527.jpg<br>China_Drone/train/images/China_Drone_000879.jpg<br>China_Drone/train/images/China_Drone_001088.jpg |
| `China_Drone/cluster/00046` | 4 | val | China_Drone/train/images/China_Drone_001502.jpg<br>China_Drone/train/images/China_Drone_001637.jpg<br>China_Drone/train/images/China_Drone_002267.jpg<br>China_Drone/train/images/China_Drone_002294.jpg |
| `China_MotorBike/cluster/00006` | 4 | val | China_MotorBike/train/images/China_MotorBike_000094.jpg<br>China_MotorBike/train/images/China_MotorBike_001388.jpg<br>China_MotorBike/train/images/China_MotorBike_001456.jpg<br>China_MotorBike/train/images/China_MotorBike_001623.jpg |
| `China_MotorBike/cluster/00009` | 4 | train | China_MotorBike/train/images/China_MotorBike_000127.jpg<br>China_MotorBike/train/images/China_MotorBike_000582.jpg<br>China_MotorBike/train/images/China_MotorBike_001047.jpg<br>China_MotorBike/train/images/China_MotorBike_001607.jpg |
| `China_MotorBike/cluster/00043` | 4 | train | China_MotorBike/train/images/China_MotorBike_000845.jpg<br>China_MotorBike/train/images/China_MotorBike_000857.jpg<br>China_MotorBike/train/images/China_MotorBike_000975.jpg<br>China_MotorBike/train/images/China_MotorBike_001463.jpg |
| `Czech/cluster/00024` | 4 | held_out | Czech/train/images/Czech_000618.jpg<br>Czech/train/images/Czech_001050.jpg<br>Czech/train/images/Czech_002309.jpg<br>Czech/train/images/Czech_003093.jpg |
| `Czech/cluster/00030` | 4 | held_out | Czech/train/images/Czech_000111.jpg<br>Czech/train/images/Czech_000758.jpg<br>Czech/train/images/Czech_001624.jpg<br>Czech/train/images/Czech_002397.jpg |
| `Czech/cluster/00033` | 4 | held_out | Czech/train/images/Czech_000809.jpg<br>Czech/train/images/Czech_001600.jpg<br>Czech/train/images/Czech_001869.jpg<br>Czech/train/images/Czech_002523.jpg |
| `Czech/cluster/00066` | 4 | held_out | Czech/train/images/Czech_002349.jpg<br>Czech/train/images/Czech_003192.jpg<br>Czech/train/images/Czech_003294.jpg<br>Czech/train/images/Czech_003508.jpg |
| `India/cluster/00010` | 4 | train | India/train/images/India_000329.jpg<br>India/train/images/India_003893.jpg<br>India/train/images/India_006036.jpg<br>India/train/images/India_007032.jpg |
| `India/cluster/00025` | 4 | train | India/train/images/India_000749.jpg<br>India/train/images/India_005579.jpg<br>India/train/images/India_007181.jpg<br>India/train/images/India_008775.jpg |
| `India/cluster/00027` | 4 | train | India/train/images/India_000797.jpg<br>India/train/images/India_004073.jpg<br>India/train/images/India_004633.jpg<br>India/train/images/India_008659.jpg |
| `India/cluster/00034` | 4 | val | India/train/images/India_001148.jpg<br>India/train/images/India_004721.jpg<br>India/train/images/India_005868.jpg<br>India/train/images/India_006832.jpg |
| `India/cluster/00035` | 4 | val | India/train/images/India_001192.jpg<br>India/train/images/India_004419.jpg<br>India/train/images/India_004525.jpg<br>India/train/images/India_006543.jpg |
| `India/cluster/00087` | 4 | test | India/train/images/India_001349.jpg<br>India/train/images/India_003018.jpg<br>India/train/images/India_004469.jpg<br>India/train/images/India_006844.jpg |
| `India/cluster/00095` | 4 | val | India/train/images/India_000142.jpg<br>India/train/images/India_000715.jpg<br>India/train/images/India_003296.jpg<br>India/train/images/India_003739.jpg |
| `India/cluster/00107` | 4 | train | India/train/images/India_003807.jpg<br>India/train/images/India_005782.jpg<br>India/train/images/India_005978.jpg<br>India/train/images/India_009160.jpg |
| `India/cluster/00114` | 4 | test | India/train/images/India_004050.jpg<br>India/train/images/India_005160.jpg<br>India/train/images/India_005483.jpg<br>India/train/images/India_009318.jpg |
| `India/cluster/00117` | 4 | train | India/train/images/India_002885.jpg<br>India/train/images/India_004144.jpg<br>India/train/images/India_008695.jpg<br>India/train/images/India_009238.jpg |
| `India/cluster/00124` | 4 | val | India/train/images/India_001970.jpg<br>India/train/images/India_004511.jpg<br>India/train/images/India_007915.jpg<br>India/train/images/India_009353.jpg |
| `India/cluster/00129` | 4 | train | India/train/images/India_004611.jpg<br>India/train/images/India_006029.jpg<br>India/train/images/India_009628.jpg<br>India/train/images/India_009654.jpg |
| `India/cluster/00145` | 4 | train | India/train/images/India_001262.jpg<br>India/train/images/India_004666.jpg<br>India/train/images/India_005746.jpg<br>India/train/images/India_007099.jpg |
| `United_States/cluster/00009` | 4 | train | United_States/train/images/United_States_000848.jpg<br>United_States/train/images/United_States_002040.jpg<br>United_States/train/images/United_States_002198.jpg<br>United_States/train/images/United_States_002282.jpg |
| `China_Drone/cluster/00003` | 3 | train | China_Drone/train/images/China_Drone_000028.jpg<br>China_Drone/train/images/China_Drone_001554.jpg<br>China_Drone/train/images/China_Drone_001883.jpg |
| `China_Drone/cluster/00006` | 3 | train | China_Drone/train/images/China_Drone_000057.jpg<br>China_Drone/train/images/China_Drone_002132.jpg<br>China_Drone/train/images/China_Drone_002189.jpg |
| `China_Drone/cluster/00007` | 3 | train | China_Drone/train/images/China_Drone_000062.jpg<br>China_Drone/train/images/China_Drone_001773.jpg<br>China_Drone/train/images/China_Drone_002080.jpg |
| `China_Drone/cluster/00009` | 3 | train | China_Drone/train/images/China_Drone_000082.jpg<br>China_Drone/train/images/China_Drone_001129.jpg<br>China_Drone/train/images/China_Drone_001832.jpg |
| `China_Drone/cluster/00019` | 3 | test | China_Drone/train/images/China_Drone_000331.jpg<br>China_Drone/train/images/China_Drone_000581.jpg<br>China_Drone/train/images/China_Drone_001827.jpg |
| `China_Drone/cluster/00022` | 3 | train | China_Drone/train/images/China_Drone_000338.jpg<br>China_Drone/train/images/China_Drone_000511.jpg<br>China_Drone/train/images/China_Drone_001900.jpg |
| `China_Drone/cluster/00035` | 3 | train | China_Drone/train/images/China_Drone_000930.jpg<br>China_Drone/train/images/China_Drone_000990.jpg<br>China_Drone/train/images/China_Drone_001118.jpg |
| `China_Drone/cluster/00039` | 3 | train | China_Drone/train/images/China_Drone_001057.jpg<br>China_Drone/train/images/China_Drone_001211.jpg<br>China_Drone/train/images/China_Drone_001650.jpg |
| `China_MotorBike/cluster/00001` | 3 | train | China_MotorBike/train/images/China_MotorBike_000010.jpg<br>China_MotorBike/train/images/China_MotorBike_001002.jpg<br>China_MotorBike/train/images/China_MotorBike_001217.jpg |
| `China_MotorBike/cluster/00007` | 3 | train | China_MotorBike/train/images/China_MotorBike_000096.jpg<br>China_MotorBike/train/images/China_MotorBike_001143.jpg<br>China_MotorBike/train/images/China_MotorBike_001750.jpg |
| `China_MotorBike/cluster/00011` | 3 | val | China_MotorBike/train/images/China_MotorBike_000158.jpg<br>China_MotorBike/train/images/China_MotorBike_000734.jpg<br>China_MotorBike/train/images/China_MotorBike_001379.jpg |
| `China_MotorBike/cluster/00037` | 3 | val | China_MotorBike/train/images/China_MotorBike_000743.jpg<br>China_MotorBike/train/images/China_MotorBike_001855.jpg<br>China_MotorBike/train/images/China_MotorBike_001963.jpg |
| `China_MotorBike/cluster/00038` | 3 | val | China_MotorBike/train/images/China_MotorBike_000744.jpg<br>China_MotorBike/train/images/China_MotorBike_000944.jpg<br>China_MotorBike/train/images/China_MotorBike_001790.jpg |
| `China_MotorBike/cluster/00039` | 3 | train | China_MotorBike/train/images/China_MotorBike_000793.jpg<br>China_MotorBike/train/images/China_MotorBike_000820.jpg<br>China_MotorBike/train/images/China_MotorBike_001677.jpg |
| `China_MotorBike/cluster/00048` | 3 | train | China_MotorBike/train/images/China_MotorBike_000170.jpg<br>China_MotorBike/train/images/China_MotorBike_001219.jpg<br>China_MotorBike/train/images/China_MotorBike_001713.jpg |
| `China_MotorBike/cluster/00052` | 3 | train | China_MotorBike/train/images/China_MotorBike_001380.jpg<br>China_MotorBike/train/images/China_MotorBike_001923.jpg<br>China_MotorBike/train/images/China_MotorBike_001958.jpg |
| `Czech/cluster/00001` | 3 | held_out | Czech/train/images/Czech_000071.jpg<br>Czech/train/images/Czech_000697.jpg<br>Czech/train/images/Czech_001746.jpg |
| `Czech/cluster/00003` | 3 | held_out | Czech/train/images/Czech_000144.jpg<br>Czech/train/images/Czech_001651.jpg<br>Czech/train/images/Czech_003493.jpg |
| `Czech/cluster/00006` | 3 | held_out | Czech/train/images/Czech_000189.jpg<br>Czech/train/images/Czech_001635.jpg<br>Czech/train/images/Czech_002861.jpg |
| `Czech/cluster/00017` | 3 | held_out | Czech/train/images/Czech_000434.jpg<br>Czech/train/images/Czech_000924.jpg<br>Czech/train/images/Czech_002265.jpg |
| `Czech/cluster/00027` | 3 | held_out | Czech/train/images/Czech_000695.jpg<br>Czech/train/images/Czech_000698.jpg<br>Czech/train/images/Czech_003224.jpg |
| `Czech/cluster/00029` | 3 | held_out | Czech/train/images/Czech_000725.jpg<br>Czech/train/images/Czech_001097.jpg<br>Czech/train/images/Czech_003448.jpg |
| `Czech/cluster/00035` | 3 | held_out | Czech/train/images/Czech_001062.jpg<br>Czech/train/images/Czech_002137.jpg<br>Czech/train/images/Czech_003502.jpg |
| `Czech/cluster/00036` | 3 | held_out | Czech/train/images/Czech_001079.jpg<br>Czech/train/images/Czech_002422.jpg<br>Czech/train/images/Czech_002527.jpg |
| `Czech/cluster/00042` | 3 | held_out | Czech/train/images/Czech_001279.jpg<br>Czech/train/images/Czech_001408.jpg<br>Czech/train/images/Czech_002857.jpg |
| `Czech/cluster/00046` | 3 | held_out | Czech/train/images/Czech_001219.jpg<br>Czech/train/images/Czech_001386.jpg<br>Czech/train/images/Czech_002992.jpg |
| `Czech/cluster/00050` | 3 | held_out | Czech/train/images/Czech_001478.jpg<br>Czech/train/images/Czech_002509.jpg<br>Czech/train/images/Czech_003572.jpg |
| `Czech/cluster/00056` | 3 | held_out | Czech/train/images/Czech_002030.jpg<br>Czech/train/images/Czech_002124.jpg<br>Czech/train/images/Czech_002725.jpg |
| `Czech/cluster/00057` | 3 | held_out | Czech/train/images/Czech_001206.jpg<br>Czech/train/images/Czech_002033.jpg<br>Czech/train/images/Czech_002485.jpg |
| `Czech/cluster/00061` | 3 | held_out | Czech/train/images/Czech_002129.jpg<br>Czech/train/images/Czech_002881.jpg<br>Czech/train/images/Czech_003373.jpg |
| `Czech/cluster/00067` | 3 | held_out | Czech/train/images/Czech_000852.jpg<br>Czech/train/images/Czech_002495.jpg<br>Czech/train/images/Czech_003586.jpg |
| `India/cluster/00005` | 3 | test | India/train/images/India_000131.jpg<br>India/train/images/India_002551.jpg<br>India/train/images/India_009283.jpg |
| `India/cluster/00018` | 3 | val | India/train/images/India_000348.jpg<br>India/train/images/India_000580.jpg<br>India/train/images/India_001666.jpg |
| `India/cluster/00021` | 3 | train | India/train/images/India_000663.jpg<br>India/train/images/India_004221.jpg<br>India/train/images/India_008328.jpg |
| `India/cluster/00029` | 3 | train | India/train/images/India_000582.jpg<br>India/train/images/India_000861.jpg<br>India/train/images/India_007122.jpg |
| `India/cluster/00036` | 3 | train | India/train/images/India_001213.jpg<br>India/train/images/India_001229.jpg<br>India/train/images/India_009180.jpg |
| `India/cluster/00041` | 3 | test | India/train/images/India_001321.jpg<br>India/train/images/India_003560.jpg<br>India/train/images/India_008800.jpg |
| `India/cluster/00043` | 3 | test | India/train/images/India_001407.jpg<br>India/train/images/India_001555.jpg<br>India/train/images/India_003693.jpg |
| `India/cluster/00047` | 3 | train | India/train/images/India_001582.jpg<br>India/train/images/India_004313.jpg<br>India/train/images/India_006360.jpg |
| `India/cluster/00052` | 3 | test | India/train/images/India_001733.jpg<br>India/train/images/India_007129.jpg<br>India/train/images/India_007962.jpg |
| `India/cluster/00054` | 3 | train | India/train/images/India_001809.jpg<br>India/train/images/India_003498.jpg<br>India/train/images/India_005317.jpg |
| `India/cluster/00064` | 3 | train | India/train/images/India_002271.jpg<br>India/train/images/India_004215.jpg<br>India/train/images/India_005051.jpg |
| `India/cluster/00066` | 3 | train | India/train/images/India_002284.jpg<br>India/train/images/India_007985.jpg<br>India/train/images/India_008382.jpg |
| `India/cluster/00071` | 3 | train | India/train/images/India_002481.jpg<br>India/train/images/India_006397.jpg<br>India/train/images/India_007630.jpg |
| `India/cluster/00083` | 3 | train | India/train/images/India_002836.jpg<br>India/train/images/India_005308.jpg<br>India/train/images/India_007421.jpg |
| `India/cluster/00088` | 3 | val | India/train/images/India_002207.jpg<br>India/train/images/India_003096.jpg<br>India/train/images/India_009129.jpg |
| `India/cluster/00090` | 3 | train | India/train/images/India_003169.jpg<br>India/train/images/India_004744.jpg<br>India/train/images/India_009759.jpg |
| `India/cluster/00092` | 3 | train | India/train/images/India_003201.jpg<br>India/train/images/India_005900.jpg<br>India/train/images/India_007651.jpg |
| `India/cluster/00097` | 3 | train | India/train/images/India_002558.jpg<br>India/train/images/India_003414.jpg<br>India/train/images/India_003496.jpg |
| `India/cluster/00100` | 3 | train | India/train/images/India_003565.jpg<br>India/train/images/India_008860.jpg<br>India/train/images/India_009171.jpg |
| `India/cluster/00103` | 3 | train | India/train/images/India_003674.jpg<br>India/train/images/India_008333.jpg<br>India/train/images/India_009358.jpg |
| `India/cluster/00104` | 3 | test | India/train/images/India_003586.jpg<br>India/train/images/India_003679.jpg<br>India/train/images/India_007597.jpg |
| `India/cluster/00106` | 3 | train | India/train/images/India_003712.jpg<br>India/train/images/India_005761.jpg<br>India/train/images/India_009095.jpg |
| `India/cluster/00113` | 3 | train | India/train/images/India_003999.jpg<br>India/train/images/India_004727.jpg<br>India/train/images/India_009640.jpg |
| `India/cluster/00120` | 3 | val | India/train/images/India_000475.jpg<br>India/train/images/India_004293.jpg<br>India/train/images/India_007817.jpg |
| `India/cluster/00122` | 3 | train | India/train/images/India_004375.jpg<br>India/train/images/India_004464.jpg<br>India/train/images/India_005433.jpg |
| `India/cluster/00128` | 3 | val | India/train/images/India_003522.jpg<br>India/train/images/India_004604.jpg<br>India/train/images/India_007291.jpg |
| `India/cluster/00132` | 3 | train | India/train/images/India_000923.jpg<br>India/train/images/India_004749.jpg<br>India/train/images/India_008421.jpg |
| `India/cluster/00137` | 3 | test | India/train/images/India_005099.jpg<br>India/train/images/India_005977.jpg<br>India/train/images/India_009695.jpg |
| `India/cluster/00140` | 3 | train | India/train/images/India_005398.jpg<br>India/train/images/India_006124.jpg<br>India/train/images/India_008037.jpg |
| `India/cluster/00142` | 3 | train | India/train/images/India_004679.jpg<br>India/train/images/India_005557.jpg<br>India/train/images/India_006696.jpg |
| `India/cluster/00143` | 3 | val | India/train/images/India_002955.jpg<br>India/train/images/India_005661.jpg<br>India/train/images/India_006141.jpg |
| `India/cluster/00144` | 3 | train | India/train/images/India_002549.jpg<br>India/train/images/India_005701.jpg<br>India/train/images/India_008872.jpg |
| `India/cluster/00166` | 3 | train | India/train/images/India_005804.jpg<br>India/train/images/India_007822.jpg<br>India/train/images/India_009693.jpg |
| `India/cluster/00168` | 3 | train | India/train/images/India_002930.jpg<br>India/train/images/India_008961.jpg<br>India/train/images/India_009761.jpg |
| `United_States/cluster/00004` | 3 | train | United_States/train/images/United_States_000580.jpg<br>United_States/train/images/United_States_000680.jpg<br>United_States/train/images/United_States_000806.jpg |
| `United_States/cluster/00005` | 3 | train | United_States/train/images/United_States_000646.jpg<br>United_States/train/images/United_States_002902.jpg<br>United_States/train/images/United_States_003339.jpg |
| `United_States/cluster/00023` | 3 | train | United_States/train/images/United_States_000253.jpg<br>United_States/train/images/United_States_001666.jpg<br>United_States/train/images/United_States_003542.jpg |
| `United_States/cluster/00029` | 3 | test | United_States/train/images/United_States_002104.jpg<br>United_States/train/images/United_States_002871.jpg<br>United_States/train/images/United_States_003505.jpg |
| `China_Drone/cluster/00000` | 2 | train | China_Drone/train/images/China_Drone_000001.jpg<br>China_Drone/train/images/China_Drone_001631.jpg |
| `China_Drone/cluster/00005` | 2 | train | China_Drone/train/images/China_Drone_000043.jpg<br>China_Drone/train/images/China_Drone_000637.jpg |
| `China_Drone/cluster/00013` | 2 | test | China_Drone/train/images/China_Drone_000161.jpg<br>China_Drone/train/images/China_Drone_000920.jpg |
| `China_Drone/cluster/00015` | 2 | train | China_Drone/train/images/China_Drone_000246.jpg<br>China_Drone/train/images/China_Drone_002371.jpg |
| `China_Drone/cluster/00016` | 2 | train | China_Drone/train/images/China_Drone_000262.jpg<br>China_Drone/train/images/China_Drone_001023.jpg |
| `China_Drone/cluster/00020` | 2 | val | China_Drone/train/images/China_Drone_000334.jpg<br>China_Drone/train/images/China_Drone_001313.jpg |
| `China_Drone/cluster/00021` | 2 | train | China_Drone/train/images/China_Drone_000335.jpg<br>China_Drone/train/images/China_Drone_001515.jpg |
| `China_Drone/cluster/00027` | 2 | val | China_Drone/train/images/China_Drone_000578.jpg<br>China_Drone/train/images/China_Drone_002205.jpg |
| `China_Drone/cluster/00029` | 2 | train | China_Drone/train/images/China_Drone_000648.jpg<br>China_Drone/train/images/China_Drone_001931.jpg |
| `China_Drone/cluster/00031` | 2 | val | China_Drone/train/images/China_Drone_000705.jpg<br>China_Drone/train/images/China_Drone_001898.jpg |
| `China_Drone/cluster/00033` | 2 | train | China_Drone/train/images/China_Drone_000852.jpg<br>China_Drone/train/images/China_Drone_001349.jpg |
| `China_Drone/cluster/00034` | 2 | test | China_Drone/train/images/China_Drone_000892.jpg<br>China_Drone/train/images/China_Drone_001374.jpg |
| `China_Drone/cluster/00038` | 2 | val | China_Drone/train/images/China_Drone_000977.jpg<br>China_Drone/train/images/China_Drone_001336.jpg |
| `China_Drone/cluster/00040` | 2 | val | China_Drone/train/images/China_Drone_001085.jpg<br>China_Drone/train/images/China_Drone_001144.jpg |
| `China_Drone/cluster/00041` | 2 | train | China_Drone/train/images/China_Drone_001111.jpg<br>China_Drone/train/images/China_Drone_001647.jpg |
| `China_Drone/cluster/00043` | 2 | train | China_Drone/train/images/China_Drone_001239.jpg<br>China_Drone/train/images/China_Drone_002234.jpg |
| `China_Drone/cluster/00045` | 2 | val | China_Drone/train/images/China_Drone_001585.jpg<br>China_Drone/train/images/China_Drone_001962.jpg |
| `China_MotorBike/cluster/00003` | 2 | train | China_MotorBike/train/images/China_MotorBike_000080.jpg<br>China_MotorBike/train/images/China_MotorBike_000438.jpg |
| `China_MotorBike/cluster/00008` | 2 | train | China_MotorBike/train/images/China_MotorBike_000108.jpg<br>China_MotorBike/train/images/China_MotorBike_001137.jpg |
| `China_MotorBike/cluster/00010` | 2 | test | China_MotorBike/train/images/China_MotorBike_000137.jpg<br>China_MotorBike/train/images/China_MotorBike_001284.jpg |
| `China_MotorBike/cluster/00012` | 2 | train | China_MotorBike/train/images/China_MotorBike_000164.jpg<br>China_MotorBike/train/images/China_MotorBike_001258.jpg |
| `China_MotorBike/cluster/00014` | 2 | train | China_MotorBike/train/images/China_MotorBike_000210.jpg<br>China_MotorBike/train/images/China_MotorBike_001152.jpg |
| `China_MotorBike/cluster/00015` | 2 | val | China_MotorBike/train/images/China_MotorBike_000212.jpg<br>China_MotorBike/train/images/China_MotorBike_001638.jpg |
| `China_MotorBike/cluster/00016` | 2 | train | China_MotorBike/train/images/China_MotorBike_000222.jpg<br>China_MotorBike/train/images/China_MotorBike_000387.jpg |
| `China_MotorBike/cluster/00017` | 2 | test | China_MotorBike/train/images/China_MotorBike_000240.jpg<br>China_MotorBike/train/images/China_MotorBike_000307.jpg |
| `China_MotorBike/cluster/00019` | 2 | train | China_MotorBike/train/images/China_MotorBike_000257.jpg<br>China_MotorBike/train/images/China_MotorBike_000955.jpg |
| `China_MotorBike/cluster/00020` | 2 | train | China_MotorBike/train/images/China_MotorBike_000285.jpg<br>China_MotorBike/train/images/China_MotorBike_000992.jpg |
| `China_MotorBike/cluster/00021` | 2 | train | China_MotorBike/train/images/China_MotorBike_000306.jpg<br>China_MotorBike/train/images/China_MotorBike_000637.jpg |
| `China_MotorBike/cluster/00022` | 2 | train | China_MotorBike/train/images/China_MotorBike_000312.jpg<br>China_MotorBike/train/images/China_MotorBike_000584.jpg |
| `China_MotorBike/cluster/00023` | 2 | train | China_MotorBike/train/images/China_MotorBike_000314.jpg<br>China_MotorBike/train/images/China_MotorBike_000483.jpg |
| `China_MotorBike/cluster/00024` | 2 | train | China_MotorBike/train/images/China_MotorBike_000348.jpg<br>China_MotorBike/train/images/China_MotorBike_001391.jpg |
| `China_MotorBike/cluster/00026` | 2 | test | China_MotorBike/train/images/China_MotorBike_000385.jpg<br>China_MotorBike/train/images/China_MotorBike_001181.jpg |
| `China_MotorBike/cluster/00027` | 2 | train | China_MotorBike/train/images/China_MotorBike_000440.jpg<br>China_MotorBike/train/images/China_MotorBike_001021.jpg |
| `China_MotorBike/cluster/00028` | 2 | train | China_MotorBike/train/images/China_MotorBike_000473.jpg<br>China_MotorBike/train/images/China_MotorBike_001016.jpg |
| `China_MotorBike/cluster/00029` | 2 | train | China_MotorBike/train/images/China_MotorBike_000480.jpg<br>China_MotorBike/train/images/China_MotorBike_001560.jpg |
| `China_MotorBike/cluster/00030` | 2 | train | China_MotorBike/train/images/China_MotorBike_000485.jpg<br>China_MotorBike/train/images/China_MotorBike_000913.jpg |
| `China_MotorBike/cluster/00031` | 2 | train | China_MotorBike/train/images/China_MotorBike_000486.jpg<br>China_MotorBike/train/images/China_MotorBike_001221.jpg |
| `China_MotorBike/cluster/00032` | 2 | train | China_MotorBike/train/images/China_MotorBike_000545.jpg<br>China_MotorBike/train/images/China_MotorBike_000703.jpg |
| `China_MotorBike/cluster/00033` | 2 | train | China_MotorBike/train/images/China_MotorBike_000577.jpg<br>China_MotorBike/train/images/China_MotorBike_000659.jpg |
| `China_MotorBike/cluster/00034` | 2 | val | China_MotorBike/train/images/China_MotorBike_000587.jpg<br>China_MotorBike/train/images/China_MotorBike_000837.jpg |
| `China_MotorBike/cluster/00035` | 2 | train | China_MotorBike/train/images/China_MotorBike_000633.jpg<br>China_MotorBike/train/images/China_MotorBike_001803.jpg |
| `China_MotorBike/cluster/00036` | 2 | train | China_MotorBike/train/images/China_MotorBike_000666.jpg<br>China_MotorBike/train/images/China_MotorBike_001660.jpg |
| `China_MotorBike/cluster/00040` | 2 | train | China_MotorBike/train/images/China_MotorBike_000809.jpg<br>China_MotorBike/train/images/China_MotorBike_001806.jpg |
| `China_MotorBike/cluster/00041` | 2 | val | China_MotorBike/train/images/China_MotorBike_000817.jpg<br>China_MotorBike/train/images/China_MotorBike_001561.jpg |
| `China_MotorBike/cluster/00042` | 2 | train | China_MotorBike/train/images/China_MotorBike_000828.jpg<br>China_MotorBike/train/images/China_MotorBike_001574.jpg |
| `China_MotorBike/cluster/00044` | 2 | train | China_MotorBike/train/images/China_MotorBike_000854.jpg<br>China_MotorBike/train/images/China_MotorBike_001925.jpg |
| `China_MotorBike/cluster/00045` | 2 | train | China_MotorBike/train/images/China_MotorBike_000960.jpg<br>China_MotorBike/train/images/China_MotorBike_001627.jpg |
| `China_MotorBike/cluster/00046` | 2 | train | China_MotorBike/train/images/China_MotorBike_000971.jpg<br>China_MotorBike/train/images/China_MotorBike_001842.jpg |
| `China_MotorBike/cluster/00047` | 2 | train | China_MotorBike/train/images/China_MotorBike_001063.jpg<br>China_MotorBike/train/images/China_MotorBike_001592.jpg |
| `China_MotorBike/cluster/00049` | 2 | val | China_MotorBike/train/images/China_MotorBike_001241.jpg<br>China_MotorBike/train/images/China_MotorBike_001317.jpg |
| `China_MotorBike/cluster/00051` | 2 | train | China_MotorBike/train/images/China_MotorBike_001328.jpg<br>China_MotorBike/train/images/China_MotorBike_001483.jpg |
| `China_MotorBike/cluster/00053` | 2 | test | China_MotorBike/train/images/China_MotorBike_001476.jpg<br>China_MotorBike/train/images/China_MotorBike_001498.jpg |
| `China_MotorBike/cluster/00054` | 2 | train | China_MotorBike/train/images/China_MotorBike_001648.jpg<br>China_MotorBike/train/images/China_MotorBike_001758.jpg |
| `Czech/cluster/00000` | 2 | held_out | Czech/train/images/Czech_000002.jpg<br>Czech/train/images/Czech_001936.jpg |
| `Czech/cluster/00002` | 2 | held_out | Czech/train/images/Czech_000100.jpg<br>Czech/train/images/Czech_000122.jpg |
| `Czech/cluster/00005` | 2 | held_out | Czech/train/images/Czech_000184.jpg<br>Czech/train/images/Czech_000255.jpg |
| `Czech/cluster/00007` | 2 | held_out | Czech/train/images/Czech_000203.jpg<br>Czech/train/images/Czech_002145.jpg |
| `Czech/cluster/00008` | 2 | held_out | Czech/train/images/Czech_000207.jpg<br>Czech/train/images/Czech_003290.jpg |
| `Czech/cluster/00010` | 2 | held_out | Czech/train/images/Czech_000247.jpg<br>Czech/train/images/Czech_000691.jpg |
| `Czech/cluster/00011` | 2 | held_out | Czech/train/images/Czech_000248.jpg<br>Czech/train/images/Czech_000458.jpg |
| `Czech/cluster/00012` | 2 | held_out | Czech/train/images/Czech_000293.jpg<br>Czech/train/images/Czech_001495.jpg |
| `Czech/cluster/00014` | 2 | held_out | Czech/train/images/Czech_000364.jpg<br>Czech/train/images/Czech_002353.jpg |
| `Czech/cluster/00015` | 2 | held_out | Czech/train/images/Czech_000423.jpg<br>Czech/train/images/Czech_002235.jpg |
| `Czech/cluster/00016` | 2 | held_out | Czech/train/images/Czech_000427.jpg<br>Czech/train/images/Czech_000631.jpg |
| `Czech/cluster/00018` | 2 | held_out | Czech/train/images/Czech_000494.jpg<br>Czech/train/images/Czech_001280.jpg |
| `Czech/cluster/00019` | 2 | held_out | Czech/train/images/Czech_000506.jpg<br>Czech/train/images/Czech_003133.jpg |
| `Czech/cluster/00020` | 2 | held_out | Czech/train/images/Czech_000526.jpg<br>Czech/train/images/Czech_003255.jpg |
| `Czech/cluster/00021` | 2 | held_out | Czech/train/images/Czech_000536.jpg<br>Czech/train/images/Czech_002005.jpg |
| `Czech/cluster/00022` | 2 | held_out | Czech/train/images/Czech_000541.jpg<br>Czech/train/images/Czech_003287.jpg |
| `Czech/cluster/00023` | 2 | held_out | Czech/train/images/Czech_000545.jpg<br>Czech/train/images/Czech_000850.jpg |
| `Czech/cluster/00025` | 2 | held_out | Czech/train/images/Czech_000641.jpg<br>Czech/train/images/Czech_001215.jpg |
| `Czech/cluster/00031` | 2 | held_out | Czech/train/images/Czech_000771.jpg<br>Czech/train/images/Czech_001783.jpg |
| `Czech/cluster/00032` | 2 | held_out | Czech/train/images/Czech_000803.jpg<br>Czech/train/images/Czech_001302.jpg |
| `Czech/cluster/00034` | 2 | held_out | Czech/train/images/Czech_000832.jpg<br>Czech/train/images/Czech_001139.jpg |
| `Czech/cluster/00037` | 2 | held_out | Czech/train/images/Czech_001090.jpg<br>Czech/train/images/Czech_001956.jpg |
| `Czech/cluster/00039` | 2 | held_out | Czech/train/images/Czech_001193.jpg<br>Czech/train/images/Czech_003009.jpg |
| `Czech/cluster/00040` | 2 | held_out | Czech/train/images/Czech_001238.jpg<br>Czech/train/images/Czech_003328.jpg |
| `Czech/cluster/00041` | 2 | held_out | Czech/train/images/Czech_001241.jpg<br>Czech/train/images/Czech_003305.jpg |
| `Czech/cluster/00043` | 2 | held_out | Czech/train/images/Czech_001283.jpg<br>Czech/train/images/Czech_003111.jpg |
| `Czech/cluster/00044` | 2 | held_out | Czech/train/images/Czech_001306.jpg<br>Czech/train/images/Czech_003209.jpg |
| `Czech/cluster/00045` | 2 | held_out | Czech/train/images/Czech_001374.jpg<br>Czech/train/images/Czech_003474.jpg |
| `Czech/cluster/00047` | 2 | held_out | Czech/train/images/Czech_001404.jpg<br>Czech/train/images/Czech_002011.jpg |
| `Czech/cluster/00048` | 2 | held_out | Czech/train/images/Czech_001413.jpg<br>Czech/train/images/Czech_003368.jpg |
| `Czech/cluster/00051` | 2 | held_out | Czech/train/images/Czech_001724.jpg<br>Czech/train/images/Czech_001987.jpg |
| `Czech/cluster/00053` | 2 | held_out | Czech/train/images/Czech_001777.jpg<br>Czech/train/images/Czech_003226.jpg |
| `Czech/cluster/00054` | 2 | held_out | Czech/train/images/Czech_001950.jpg<br>Czech/train/images/Czech_001952.jpg |
| `Czech/cluster/00055` | 2 | held_out | Czech/train/images/Czech_002010.jpg<br>Czech/train/images/Czech_003342.jpg |
| `Czech/cluster/00058` | 2 | held_out | Czech/train/images/Czech_002075.jpg<br>Czech/train/images/Czech_002595.jpg |
| `Czech/cluster/00059` | 2 | held_out | Czech/train/images/Czech_002103.jpg<br>Czech/train/images/Czech_002361.jpg |
| `Czech/cluster/00060` | 2 | held_out | Czech/train/images/Czech_002112.jpg<br>Czech/train/images/Czech_003416.jpg |
| `Czech/cluster/00062` | 2 | held_out | Czech/train/images/Czech_002178.jpg<br>Czech/train/images/Czech_003197.jpg |
| `Czech/cluster/00063` | 2 | held_out | Czech/train/images/Czech_002256.jpg<br>Czech/train/images/Czech_002555.jpg |
| `Czech/cluster/00064` | 2 | held_out | Czech/train/images/Czech_002289.jpg<br>Czech/train/images/Czech_003580.jpg |
| `Czech/cluster/00065` | 2 | held_out | Czech/train/images/Czech_002300.jpg<br>Czech/train/images/Czech_003257.jpg |
| `Czech/cluster/00068` | 2 | held_out | Czech/train/images/Czech_002577.jpg<br>Czech/train/images/Czech_003068.jpg |
| `Czech/cluster/00071` | 2 | held_out | Czech/train/images/Czech_002998.jpg<br>Czech/train/images/Czech_003473.jpg |
| `Czech/cluster/00072` | 2 | held_out | Czech/train/images/Czech_003011.jpg<br>Czech/train/images/Czech_003256.jpg |
| `Czech/cluster/00073` | 2 | held_out | Czech/train/images/Czech_003144.jpg<br>Czech/train/images/Czech_003395.jpg |
| `India/cluster/00000` | 2 | train | India/train/images/India_000000.jpg<br>India/train/images/India_003101.jpg |
| `India/cluster/00001` | 2 | train | India/train/images/India_000041.jpg<br>India/train/images/India_000321.jpg |
| `India/cluster/00003` | 2 | val | India/train/images/India_000052.jpg<br>India/train/images/India_006977.jpg |
| `India/cluster/00004` | 2 | test | India/train/images/India_000108.jpg<br>India/train/images/India_006922.jpg |
| `India/cluster/00006` | 2 | val | India/train/images/India_000138.jpg<br>India/train/images/India_009704.jpg |
| `India/cluster/00007` | 2 | train | India/train/images/India_000144.jpg<br>India/train/images/India_000443.jpg |
| `India/cluster/00008` | 2 | train | India/train/images/India_000205.jpg<br>India/train/images/India_001339.jpg |
| `India/cluster/00009` | 2 | val | India/train/images/India_000255.jpg<br>India/train/images/India_000487.jpg |
| `India/cluster/00011` | 2 | val | India/train/images/India_000343.jpg<br>India/train/images/India_005254.jpg |
| `India/cluster/00012` | 2 | train | India/train/images/India_000369.jpg<br>India/train/images/India_001668.jpg |
| `India/cluster/00013` | 2 | train | India/train/images/India_000432.jpg<br>India/train/images/India_008239.jpg |
| `India/cluster/00014` | 2 | test | India/train/images/India_000437.jpg<br>India/train/images/India_007484.jpg |
| `India/cluster/00015` | 2 | train | India/train/images/India_000495.jpg<br>India/train/images/India_003970.jpg |
| `India/cluster/00016` | 2 | train | India/train/images/India_000528.jpg<br>India/train/images/India_006244.jpg |
| `India/cluster/00017` | 2 | train | India/train/images/India_000545.jpg<br>India/train/images/India_008413.jpg |
| `India/cluster/00019` | 2 | train | India/train/images/India_000593.jpg<br>India/train/images/India_006583.jpg |
| `India/cluster/00020` | 2 | train | India/train/images/India_000659.jpg<br>India/train/images/India_003774.jpg |
| `India/cluster/00022` | 2 | train | India/train/images/India_000690.jpg<br>India/train/images/India_002585.jpg |
| `India/cluster/00023` | 2 | train | India/train/images/India_000697.jpg<br>India/train/images/India_002548.jpg |
| `India/cluster/00024` | 2 | train | India/train/images/India_000702.jpg<br>India/train/images/India_007049.jpg |
| `India/cluster/00026` | 2 | test | India/train/images/India_000789.jpg<br>India/train/images/India_002989.jpg |
| `India/cluster/00028` | 2 | test | India/train/images/India_000839.jpg<br>India/train/images/India_004181.jpg |
| `India/cluster/00030` | 2 | test | India/train/images/India_000911.jpg<br>India/train/images/India_004918.jpg |
| `India/cluster/00033` | 2 | test | India/train/images/India_001097.jpg<br>India/train/images/India_009488.jpg |
| `India/cluster/00037` | 2 | train | India/train/images/India_001222.jpg<br>India/train/images/India_003272.jpg |
| `India/cluster/00038` | 2 | train | India/train/images/India_001238.jpg<br>India/train/images/India_009155.jpg |
| `India/cluster/00039` | 2 | val | India/train/images/India_001247.jpg<br>India/train/images/India_003083.jpg |
| `India/cluster/00040` | 2 | train | India/train/images/India_001318.jpg<br>India/train/images/India_009270.jpg |
| `India/cluster/00044` | 2 | train | India/train/images/India_001445.jpg<br>India/train/images/India_004665.jpg |
| `India/cluster/00045` | 2 | test | India/train/images/India_001456.jpg<br>India/train/images/India_006549.jpg |
| `India/cluster/00046` | 2 | train | India/train/images/India_001560.jpg<br>India/train/images/India_002544.jpg |
| `India/cluster/00049` | 2 | train | India/train/images/India_001665.jpg<br>India/train/images/India_002421.jpg |
| `India/cluster/00050` | 2 | train | India/train/images/India_001693.jpg<br>India/train/images/India_006759.jpg |
| `India/cluster/00051` | 2 | train | India/train/images/India_001716.jpg<br>India/train/images/India_007742.jpg |
| `India/cluster/00053` | 2 | train | India/train/images/India_001772.jpg<br>India/train/images/India_005474.jpg |
| `India/cluster/00055` | 2 | train | India/train/images/India_001849.jpg<br>India/train/images/India_002922.jpg |
| `India/cluster/00056` | 2 | train | India/train/images/India_001858.jpg<br>India/train/images/India_005028.jpg |
| `India/cluster/00058` | 2 | train | India/train/images/India_002033.jpg<br>India/train/images/India_009271.jpg |
| `India/cluster/00059` | 2 | train | India/train/images/India_002075.jpg<br>India/train/images/India_007608.jpg |
| `India/cluster/00060` | 2 | test | India/train/images/India_002137.jpg<br>India/train/images/India_005280.jpg |
| `India/cluster/00061` | 2 | train | India/train/images/India_002162.jpg<br>India/train/images/India_009131.jpg |
| `India/cluster/00062` | 2 | train | India/train/images/India_002203.jpg<br>India/train/images/India_005760.jpg |
| `India/cluster/00063` | 2 | test | India/train/images/India_002219.jpg<br>India/train/images/India_004689.jpg |
| `India/cluster/00065` | 2 | train | India/train/images/India_002283.jpg<br>India/train/images/India_003593.jpg |
| `India/cluster/00067` | 2 | val | India/train/images/India_002293.jpg<br>India/train/images/India_003619.jpg |
| `India/cluster/00068` | 2 | train | India/train/images/India_002352.jpg<br>India/train/images/India_003292.jpg |
| `India/cluster/00069` | 2 | train | India/train/images/India_002392.jpg<br>India/train/images/India_008381.jpg |
| `India/cluster/00070` | 2 | train | India/train/images/India_002439.jpg<br>India/train/images/India_003465.jpg |
| `India/cluster/00072` | 2 | test | India/train/images/India_002543.jpg<br>India/train/images/India_009730.jpg |
| `India/cluster/00073` | 2 | train | India/train/images/India_002576.jpg<br>India/train/images/India_003993.jpg |
| `India/cluster/00074` | 2 | train | India/train/images/India_002598.jpg<br>India/train/images/India_005038.jpg |
| `India/cluster/00075` | 2 | val | India/train/images/India_002622.jpg<br>India/train/images/India_007047.jpg |
| `India/cluster/00076` | 2 | val | India/train/images/India_002662.jpg<br>India/train/images/India_007429.jpg |
| `India/cluster/00077` | 2 | train | India/train/images/India_002710.jpg<br>India/train/images/India_006705.jpg |
| `India/cluster/00078` | 2 | train | India/train/images/India_002724.jpg<br>India/train/images/India_007018.jpg |
| `India/cluster/00079` | 2 | train | India/train/images/India_002735.jpg<br>India/train/images/India_007987.jpg |
| `India/cluster/00080` | 2 | train | India/train/images/India_002753.jpg<br>India/train/images/India_007231.jpg |
| `India/cluster/00081` | 2 | test | India/train/images/India_002784.jpg<br>India/train/images/India_008188.jpg |
| `India/cluster/00084` | 2 | test | India/train/images/India_002898.jpg<br>India/train/images/India_003767.jpg |
| `India/cluster/00085` | 2 | test | India/train/images/India_002917.jpg<br>India/train/images/India_005114.jpg |
| `India/cluster/00089` | 2 | val | India/train/images/India_003136.jpg<br>India/train/images/India_006860.jpg |
| `India/cluster/00091` | 2 | test | India/train/images/India_003193.jpg<br>India/train/images/India_008577.jpg |
| `India/cluster/00093` | 2 | train | India/train/images/India_003233.jpg<br>India/train/images/India_005520.jpg |
| `India/cluster/00094` | 2 | train | India/train/images/India_003247.jpg<br>India/train/images/India_005619.jpg |
| `India/cluster/00096` | 2 | train | India/train/images/India_003366.jpg<br>India/train/images/India_008279.jpg |
| `India/cluster/00098` | 2 | test | India/train/images/India_003444.jpg<br>India/train/images/India_007281.jpg |
| `India/cluster/00099` | 2 | train | India/train/images/India_003535.jpg<br>India/train/images/India_009213.jpg |
| `India/cluster/00102` | 2 | train | India/train/images/India_003673.jpg<br>India/train/images/India_007454.jpg |
| `India/cluster/00105` | 2 | val | India/train/images/India_003701.jpg<br>India/train/images/India_004297.jpg |
| `India/cluster/00108` | 2 | test | India/train/images/India_003831.jpg<br>India/train/images/India_007955.jpg |
| `India/cluster/00110` | 2 | val | India/train/images/India_003882.jpg<br>India/train/images/India_009884.jpg |
| `India/cluster/00111` | 2 | train | India/train/images/India_003900.jpg<br>India/train/images/India_008702.jpg |
| `India/cluster/00112` | 2 | train | India/train/images/India_003902.jpg<br>India/train/images/India_004022.jpg |
| `India/cluster/00115` | 2 | val | India/train/images/India_004069.jpg<br>India/train/images/India_006931.jpg |
| `India/cluster/00116` | 2 | train | India/train/images/India_004109.jpg<br>India/train/images/India_004199.jpg |
| `India/cluster/00118` | 2 | val | India/train/images/India_004187.jpg<br>India/train/images/India_004239.jpg |
| `India/cluster/00119` | 2 | train | India/train/images/India_004266.jpg<br>India/train/images/India_004480.jpg |
| `India/cluster/00121` | 2 | train | India/train/images/India_004411.jpg<br>India/train/images/India_006628.jpg |
| `India/cluster/00123` | 2 | train | India/train/images/India_004471.jpg<br>India/train/images/India_007740.jpg |
| `India/cluster/00125` | 2 | val | India/train/images/India_004532.jpg<br>India/train/images/India_009236.jpg |
| `India/cluster/00126` | 2 | val | India/train/images/India_004551.jpg<br>India/train/images/India_007706.jpg |
| `India/cluster/00127` | 2 | train | India/train/images/India_004572.jpg<br>India/train/images/India_008355.jpg |
| `India/cluster/00130` | 2 | train | India/train/images/India_004688.jpg<br>India/train/images/India_006894.jpg |
| `India/cluster/00131` | 2 | train | India/train/images/India_004697.jpg<br>India/train/images/India_005372.jpg |
| `India/cluster/00133` | 2 | test | India/train/images/India_004750.jpg<br>India/train/images/India_008677.jpg |
| `India/cluster/00134` | 2 | train | India/train/images/India_004928.jpg<br>India/train/images/India_006167.jpg |
| `India/cluster/00135` | 2 | train | India/train/images/India_004934.jpg<br>India/train/images/India_008083.jpg |
| `India/cluster/00136` | 2 | train | India/train/images/India_005073.jpg<br>India/train/images/India_008048.jpg |
| `India/cluster/00138` | 2 | val | India/train/images/India_005183.jpg<br>India/train/images/India_008387.jpg |
| `India/cluster/00139` | 2 | train | India/train/images/India_005266.jpg<br>India/train/images/India_005704.jpg |
| `India/cluster/00141` | 2 | train | India/train/images/India_005505.jpg<br>India/train/images/India_009348.jpg |
| `India/cluster/00146` | 2 | train | India/train/images/India_005806.jpg<br>India/train/images/India_007121.jpg |
| `India/cluster/00147` | 2 | train | India/train/images/India_005842.jpg<br>India/train/images/India_009753.jpg |
| `India/cluster/00148` | 2 | train | India/train/images/India_005853.jpg<br>India/train/images/India_008582.jpg |
| `India/cluster/00149` | 2 | test | India/train/images/India_005857.jpg<br>India/train/images/India_007052.jpg |
| `India/cluster/00151` | 2 | train | India/train/images/India_005989.jpg<br>India/train/images/India_006034.jpg |
| `India/cluster/00152` | 2 | train | India/train/images/India_006026.jpg<br>India/train/images/India_008886.jpg |
| `India/cluster/00153` | 2 | train | India/train/images/India_006062.jpg<br>India/train/images/India_006229.jpg |
| `India/cluster/00155` | 2 | train | India/train/images/India_006127.jpg<br>India/train/images/India_008933.jpg |
| `India/cluster/00156` | 2 | val | India/train/images/India_006262.jpg<br>India/train/images/India_006961.jpg |
| `India/cluster/00157` | 2 | train | India/train/images/India_006282.jpg<br>India/train/images/India_008433.jpg |
| `India/cluster/00158` | 2 | test | India/train/images/India_006317.jpg<br>India/train/images/India_009279.jpg |
| `India/cluster/00159` | 2 | train | India/train/images/India_006551.jpg<br>India/train/images/India_009530.jpg |
| `India/cluster/00160` | 2 | train | India/train/images/India_006672.jpg<br>India/train/images/India_008244.jpg |
| `India/cluster/00161` | 2 | train | India/train/images/India_006766.jpg<br>India/train/images/India_007890.jpg |
| `India/cluster/00162` | 2 | val | India/train/images/India_006815.jpg<br>India/train/images/India_008430.jpg |
| `India/cluster/00163` | 2 | test | India/train/images/India_007442.jpg<br>India/train/images/India_009843.jpg |
| `India/cluster/00165` | 2 | test | India/train/images/India_007704.jpg<br>India/train/images/India_008039.jpg |
| `India/cluster/00169` | 2 | test | India/train/images/India_008977.jpg<br>India/train/images/India_009738.jpg |
| `India/cluster/00170` | 2 | test | India/train/images/India_009302.jpg<br>India/train/images/India_009621.jpg |
| `United_States/cluster/00000` | 2 | train | United_States/train/images/United_States_000109.jpg<br>United_States/train/images/United_States_000912.jpg |
| `United_States/cluster/00001` | 2 | train | United_States/train/images/United_States_000168.jpg<br>United_States/train/images/United_States_003638.jpg |
| `United_States/cluster/00002` | 2 | val | United_States/train/images/United_States_000536.jpg<br>United_States/train/images/United_States_001493.jpg |
| `United_States/cluster/00006` | 2 | val | United_States/train/images/United_States_000659.jpg<br>United_States/train/images/United_States_001190.jpg |
| `United_States/cluster/00008` | 2 | train | United_States/train/images/United_States_000805.jpg<br>United_States/train/images/United_States_004592.jpg |
| `United_States/cluster/00010` | 2 | test | United_States/train/images/United_States_000992.jpg<br>United_States/train/images/United_States_001198.jpg |
| `United_States/cluster/00011` | 2 | train | United_States/train/images/United_States_001041.jpg<br>United_States/train/images/United_States_003142.jpg |
| `United_States/cluster/00012` | 2 | train | United_States/train/images/United_States_001076.jpg<br>United_States/train/images/United_States_004789.jpg |
| `United_States/cluster/00013` | 2 | train | United_States/train/images/United_States_001177.jpg<br>United_States/train/images/United_States_002578.jpg |
| `United_States/cluster/00014` | 2 | train | United_States/train/images/United_States_001220.jpg<br>United_States/train/images/United_States_001509.jpg |
| `United_States/cluster/00015` | 2 | train | United_States/train/images/United_States_001231.jpg<br>United_States/train/images/United_States_001730.jpg |
| `United_States/cluster/00016` | 2 | train | United_States/train/images/United_States_001288.jpg<br>United_States/train/images/United_States_002359.jpg |
| `United_States/cluster/00017` | 2 | test | United_States/train/images/United_States_001404.jpg<br>United_States/train/images/United_States_004757.jpg |
| `United_States/cluster/00018` | 2 | train | United_States/train/images/United_States_001413.jpg<br>United_States/train/images/United_States_002031.jpg |
| `United_States/cluster/00019` | 2 | val | United_States/train/images/United_States_001524.jpg<br>United_States/train/images/United_States_001892.jpg |
| `United_States/cluster/00020` | 2 | train | United_States/train/images/United_States_001565.jpg<br>United_States/train/images/United_States_001963.jpg |
| `United_States/cluster/00021` | 2 | not-in-manifest, train | United_States/train/images/United_States_001623.jpg<br>United_States/train/images/United_States_003917.jpg |
| `United_States/cluster/00022` | 2 | train | United_States/train/images/United_States_001633.jpg<br>United_States/train/images/United_States_002337.jpg |
| `United_States/cluster/00024` | 2 | test | United_States/train/images/United_States_002001.jpg<br>United_States/train/images/United_States_002542.jpg |
| `United_States/cluster/00025` | 2 | train | United_States/train/images/United_States_002172.jpg<br>United_States/train/images/United_States_003567.jpg |
| `United_States/cluster/00026` | 2 | train | United_States/train/images/United_States_002612.jpg<br>United_States/train/images/United_States_004573.jpg |
| `United_States/cluster/00027` | 2 | train | United_States/train/images/United_States_002769.jpg<br>United_States/train/images/United_States_004267.jpg |
| `United_States/cluster/00028` | 2 | train | United_States/train/images/United_States_002812.jpg<br>United_States/train/images/United_States_004100.jpg |
| `United_States/cluster/00031` | 2 | train | United_States/train/images/United_States_003244.jpg<br>United_States/train/images/United_States_003935.jpg |
| `United_States/cluster/00033` | 2 | train | United_States/train/images/United_States_004268.jpg<br>United_States/train/images/United_States_004430.jpg |
| `United_States/cluster/00034` | 2 | train | United_States/train/images/United_States_004292.jpg<br>United_States/train/images/United_States_004530.jpg |
| `United_States/cluster/00035` | 2 | val | United_States/train/images/United_States_004636.jpg<br>United_States/train/images/United_States_004791.jpg |

## Method (matches the committed split builder)

1. **Audit** — every image is read once: SHA-256 digest, dimensions and a
   16x16 **average-hash (aHash)** 256-bit perceptual fingerprint
   (`paveguard.dataset_audit.audit_dataset`, `hash_images=True`).
2. **Exact-duplicate scrub** — byte-identical files (same SHA-256) keep only
   the lexicographically first path; the rest are dropped before splitting
   (`paveguard.splits.scrub_exact_duplicates`).
3. **Candidate generation** — within each sub-dataset, pairs whose aHash
   Hamming distance is <= 8 are candidate
   same-scene pairs; single-linkage clustering groups them
   (`paveguard.dataset_audit.cluster_scenes`).
4. **Pixel confirmation** — every candidate pair is compared on actual
   pixels via 64x64 grayscale normalised cross-correlation; only pairs with
   NCC >= 0.75 are accepted
   (`paveguard.dataset_audit.confirm_clusters_with_ncc` +
   `normalised_cross_correlation`).
5. **Split check** — every confirmed cluster member is mapped onto its
   committed partition (train / val / test / held-out) and any cluster
   spanning partitions would be reported above as contamination.

## Honest limitations

* The perceptual-hash step is a **candidate generator**; RDD2022 ships no
  sequence or video identifiers, so scene grouping is *reconstructed*, not
  observed. Near-duplicates whose aHash distance exceeds
  8 would be missed by this audit (they
  would also have been missed by the split builder, so the audit is
  consistent with the split it verifies).
* NCC confirmation compares members against the cluster representative;
  the audit additionally recomputes NCC for **every** candidate pair
  pairwise, which is stricter than the split builder itself.
* The audit covers the **downloaded corpus** (five of seven official
  sub-datasets; Japan and Norway were not downloaded), not the full 47,420
  image release.
* Passing this audit means no *detected* near-duplicate crosses the
  partitions; it is not a proof that the dataset is leakage-free.

## Reproduce

```bash
python scripts/audit_near_duplicates.py \
    --root data/raw/RDD2022 \
    --manifest reports/research/split-manifest.json
```

Outputs: `reports/research/near-duplicate-audit.json` and this file.
