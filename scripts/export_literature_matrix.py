"""Export the verified literature evidence as a structured matrix.

Reads the curated summary table in ``reports/research/literature-table.md``
and adds the structured fields requested for the PaveGuard research record:
problem, dataset, country, capture method, architecture, preprocessing,
split, metrics, results, limitations and relevance. Values that were not
independently confirmed are written explicitly as such rather than guessed.

Outputs
-------
* ``reports/research/literature-matrix.csv``
* ``reports/research/literature-matrix.md``
* ``reports/research/verified-references.md``
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLE = REPO_ROOT / "reports" / "research" / "literature-table.md"
OUT_DIR = REPO_ROOT / "reports" / "research"

# Structured fields curated from the verified rows. Where a field was not
# stated or could not be checked in the accessible text, it is marked
# "Not independently confirmed" rather than inferred.
FIELDS: dict[int, dict[str, str]] = {
    1: dict(
        problem="Multi-national road-damage dataset for automatic detection",
        country="Japan, India, Czech Republic, Norway, United States, China",
        capture="Road images from seven sub-datasets (vehicle/UAV/motorbike sources described in the dataset paper)",
        preprocessing="Dataset paper; images annotated with Pascal VOC XML; no model preprocessing",
        split="Official 38,385 training images + 9,035 unlabelled test images",
        metrics="F1 on official challenge test server",
    ),
    2: dict(
        problem="Road-damage detection/localisation (4 classes)",
        country="RDD2022 all six countries",
        capture="Multi-country road imagery (subsets not separated in abstract)",
        preprocessing="Not stated in abstract (architecture modifications: SimAM, GhostConv, bilinear upsampling)",
        split="RDD2022 train/validation plus official challenge test server",
        metrics="mAP@0.5, mAP@0.5:0.95, F1",
    ),
    3: dict(
        problem="Lightweight road-damage detection incl. potholes",
        country="RDD2022 (multi-country) plus second unnamed dataset",
        capture="Not specified in abstract",
        preprocessing="Architecture: BOT transformer block, LSKA attention, C2fGhost neck, LSCD head; dataset preprocessing not confirmed",
        split="RDD2022 protocol (details not confirmed in abstract)",
        metrics="mAP@0.5, FPS, parameters, GFLOPs",
    ),
    4: dict(
        problem="Lightweight pothole/road-damage detection",
        country="Not independently confirmed",
        capture="Not independently confirmed",
        preprocessing="Architecture: Slim-Neck (GSConv), VoV-GSCSP, shared lightweight head",
        split="Not independently confirmed (paywalled)",
        metrics="mAP",
    ),
    5: dict(
        problem="Road-damage detection/classification",
        country="RDD2022 (countries not separated in abstract)",
        capture="Not specified in abstract",
        preprocessing="Architecture: Deformable Attention Transformer, GSConv slim neck, MPDIoU loss",
        split="Not independently confirmed",
        metrics="mAP, comparison with Faster R-CNN and SSD",
    ),
    6: dict(
        problem="Pothole detection under adverse weather / low light",
        country="Not specified (purpose-built pothole dataset)",
        capture="Clear Full-HD and adverse-weather/low-light images (?); close-up imagery noted as a caveat",
        preprocessing="MUNIT synthetic weather translation (rain/fog/overcast/dawn/night) plus YOLOv8 + ADASP + ViT + GAM",
        split="Not independently confirmed",
        metrics="mAP@0.5",
    ),
    7: dict(
        problem="Object-detection robustness to common corruptions",
        country="Aerial tracking benchmark (not road-specific)",
        capture="Air-to-air tracking video frames",
        preprocessing="Seven named camera corruptions at multiple severities; fine-tuning on augmented synthetic corruption",
        split="AOT-C corruption benchmark; train/test splits detailed in paper (not confirmed in abstract)",
        metrics="Detection robustness/accuracy across corruption types and severities",
    ),
    8: dict(
        problem="Road-damage/obstacle detection in adverse weather for driving",
        country="Not specified (WEDGE + dashcam highway footage)",
        capture="Vehicle dashcam highway footage",
        preprocessing="Architecture: EMA attention, RepGDNeck, SIoU; weather augmentation details not confirmed in abstract",
        split="Not independently confirmed",
        metrics="Accuracy under rain/snow/fog, parameters, FLOPs",
    ),
    9: dict(
        problem="Object-detection robustness on aerial images",
        country="Aerial imagery (DOTA-v1.0; not road-specific)",
        capture="Aerial/satellite imagery",
        preprocessing="19 corruption types + cloud-corruption benchmark; rotation-invariant modelling and backbone ablations",
        split="DOTA-v1.0 corrupted benchmarks (details not independently confirmed)",
        metrics="Robustness/accuracy across corruption types and detector families",
    ),
    10: dict(
        problem="Road-damage detection for pavement maintenance",
        country="Japan (RDD2022 Japanese subset after cleaning)",
        capture="Not specified in abstract",
        preprocessing="Architecture: Star Operation Module backbone, MAF-PAFPN neck, Wavelet Transform Convolution; data cleaning used",
        split="Single-country Japanese RDD2022 subset; 7,900 images (exact ratios not confirmed)",
        metrics="Detection accuracy (metric definition not confirmed in abstract); small-object improvement",
    ),
    11: dict(
        problem="Road-damage detection with improved YOLOv8n",
        country="RDD2022 (countries not confirmed)",
        capture="Not independently confirmed",
        preprocessing="Architecture: EIEStem, multi-scale fusion attention neck, DySample, lightweight head",
        split="Not independently confirmed (SPIE full text blocked)",
        metrics="mAP@0.5, computation cost",
    ),
    12: dict(
        problem="Road-surface damage detection",
        country="RDD2022 (all countries; same protocol as row 2)",
        capture="Not specified in abstract",
        preprocessing="Architecture: SBS module, EMA_Faster_C2, adaptive-attention FEAT pyramid, LSC-Detect head; augmentation limited to Mosaic",
        split="RDD2022 7:3 train/val + official test set (same protocol as row 2)",
        metrics="mAP@0.5",
    ),
    13: dict(
        problem="Real-time lightweight road-crack detection",
        country="LCrack UAV dataset; cross-dataset validation on RDD2022",
        capture="UAV imagery (LCrack); RDD2022 cross-dataset test",
        preprocessing="Architecture: GhostPercepC2f, SAFPN, SC2f; not confirmed in abstract",
        split="LCrack training/validation plus RDD2022 cross-dataset validation",
        metrics="mAP, parameters",
    ),
    14: dict(
        problem="Road-damage detection on RDD2022-China",
        country="China (RDD2022-China subset)",
        capture="Not specified in abstract",
        preprocessing="Architecture: ODConv, BoTNet at backbone end, coordinate attention neck",
        split="RDD2022-China subset (details not independently confirmed)",
        metrics="mAP@0.5, F1",
    ),
    15: dict(
        problem="Lightweight pavement-distress detection",
        country="Not independently confirmed as RDD2022",
        capture="Not independently confirmed",
        preprocessing="Architecture: SENet after SPPF, PANet-to-BiFPN multi-scale fusion, SCConv sharing",
        split="Not independently confirmed",
        metrics="mAP@0.5, parameters, FLOPs",
    ),
    16: dict(
        problem="Crack detection with custom vs pre-trained CNN models and augmentation",
        country="Not specified (concrete-surface images)",
        capture="High-resolution concrete-surface images",
        preprocessing="Five separate augmentation strategies tested per model; images resized to 120x120; normalization details not confirmed",
        split="Not independently confirmed in abstract",
        metrics="Accuracy",
    ),
    17: dict(
        problem="Cross-domain road-defect detection transfer (South Africa vs RDD2022-India)",
        country="South Africa and India",
        capture="Windshield-mounted camera (RDD2024_SA); RDD2022_India imagery",
        preprocessing="Five train/test scenarios incl. intra-domain, cross-domain, 20% fine-tune; augmentation not confirmed",
        split="Five designed scenarios with bootstrap 95% CIs over test images",
        metrics="mAP@0.5",
    ),
    18: dict(
        problem="Multi-scale road-crack detection under extreme weather",
        country="Purpose-built extreme-weather dataset (country not specified)",
        capture="Road imagery under fog, rain and snow",
        preprocessing="CCM-DETR architecture; weather augmentation/augmentation details not confirmed in abstract",
        split="Not independently confirmed",
        metrics="AP@0.5, AP@0.5:0.95, scale-wise AP, cross-environment fluctuation",
    ),
    19: dict(
        problem="Road-damage detection with hybrid augmentation",
        country="RDD2022 (subset selected; country mix not confirmed)",
        capture="Not specified in abstract",
        preprocessing="K-Means selection of 200 images per class; hybrid data augmentation (components not confirmed)",
        split="800 selected images; train/validation details not confirmed",
        metrics="mAP@50, mAP@50:0.95, model size",
    ),
    20: dict(
        problem="Leakage-aware road-damage detection",
        country="China (RDD2022-China subset)",
        capture="Not specified in abstract",
        preprocessing="Sequence-aware split, dHash duplicate screening + pixel correlation/MSE, GAM-YOLOv8n with class rebalancing",
        split="Leakage-aware China subset split; clean validation set for headline numbers",
        metrics="mAP@0.5, mAP@0.5:0.95, precision, recall",
    ),
    21: dict(
        problem="Federated multi-country road-damage detection and domain shift",
        country="Six countries (RDD2022 multi-country clients)",
        capture="Multiple sensing modalities (UAV + vehicle-mounted)",
        preprocessing="Progressive federated YOLOv8 clients; synthetic augmentation for minority classes; feature cosine similarity",
        split="4-country vs 5-country federated configurations; cross-test evaluation",
        metrics="mean mAP@50, cross-test variability",
    ),
    22: dict(
        problem="Domain gap between public crack datasets and UAV imagery",
        country="Public crack datasets (train) + UAV-acquired road images (test)",
        capture="UAV imagery with non-overlapping 8x8 patch grid; public crack datasets",
        preprocessing="Nine segmentation configurations; confidence-based dataset refinement; training augmentation; threshold sensitivity analysis",
        split="Public validation and separate 148-image UAV field evaluation",
        metrics="Precision, recall, Dice, IoU",
    ),
    23: dict(
        problem="Pothole detection under low-light conditions",
        country="Purpose-built nighttime pothole dataset (country not specified)",
        capture="Street-level imagery with street/traffic lighting",
        preprocessing="Training augmentation for diversity; YOLOv11 + FPN + Grad-CAM++; comparative YOLO-family evaluation",
        split="Not independently confirmed",
        metrics="mAP@0.5, mAP@0.75, mAP@0.5:0.95",
    ),
    24: dict(
        problem="Pavement crack segmentation with synthetic data and unsupervised domain adaptation",
        country="CRACK500, AEL, GAPs384 (multiple datasets)",
        capture="Road-surface crack imagery",
        preprocessing="Automated synthetic crack generator; CycleGAN with SSIM; 6 segmentation nets and 10 UDA nets",
        split="CRACK500 primary; generalisation on AEL/GAPs384; synthetic-data ablation",
        metrics="mFscore, mIoU",
    ),
    25: dict(
        problem="Review of cross-country collaborations in road-damage detection",
        country="Multi-country RDD challenge practice",
        capture="Review; no new capture",
        preprocessing="Review; no new preprocessing",
        split="Not applicable (review)",
        metrics="Not applicable (review)",
    ),
    26: dict(
        problem="Perspective on road-damage challenge series",
        country="Multi-country challenge series",
        capture="Challenge perspective; no new capture",
        preprocessing="Not applicable (perspective)",
        split="Not applicable (perspective)",
        metrics="Not applicable (perspective)",
    ),
}

EXTRA_ROWS = [
    dict(
        ref_id="F1",
        ieee_citation=(
            'M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, '
            '"MobileNetV2: Inverted residuals and linear bottlenecks," in '
            '*Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, '
            '2018, pp. 4510-4520.'
        ),
        year="2018",
        window="Outside 2024-2026 window (foundational method citation)",
        doi_or_source="https://doi.org/10.1109/CVPR.2018.00474",
        problem="Efficient mobile vision architecture",
        dataset="ImageNet classification and transfer/object-detection benchmarks",
        country_or_region="Not applicable",
        capture_method="Not applicable",
        architecture_method="MobileNetV2 inverted residual blocks with linear bottlenecks",
        preprocessing_or_augmentation="ImageNet training preprocessing (not the PaveGuard pipeline)",
        split_evaluation_protocol="Standard ImageNet/transfer benchmarks reported in paper",
        metrics="Accuracy, parameters, multiply-adds, latency",
        best_reported_result="Paper reports ImageNet accuracy/parameter/latency improvements over MobileNet; exact figures not re-entered here",
        limitations="Foundational paper; domain is generic ImageNet, not road damage",
        relevance_to_paveguard="Primary architecture citation for the MobileNetV2 candidate (frozen ImageNet base + Sequential head)",
        verification_status="Stable publisher DOI cited; outside the 2024–2026 count",
    ),
    dict(
        ref_id="C1",
        ieee_citation=(
            'D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, H. Omata, '
            'T. Kashiyama, and Y. Sekimoto, "Crowdsensing-based Road Damage '
            'Detection Challenge (CRDDC\'2022)," in *Proc. IEEE Int. Conf. '
            'Big Data (Big Data)*, 2022, pp. 6378-6386.'
        ),
        year="2022",
        window="Outside 2024-2026 window (companion challenge paper)",
        doi_or_source="https://doi.org/10.1109/BigData55660.2022.10021040",
        problem="Crowdsensing-based road-damage detection challenge",
        dataset="RDD2022 challenge data across six countries",
        country_or_region="Six countries (RDD2022)",
        capture_method="Crowdsourced road images submitted through the challenge",
        architecture_method="Challenge overview (detector entries not a single proposed model)",
        preprocessing_or_augmentation="Not applicable (challenge overview)",
        split_evaluation_protocol="Official challenge train/test protocol with hidden test labels",
        metrics="Challenge F1 on hidden test server",
        best_reported_result="Describes challenge protocol and cross-country setup; not counted as a PaveGuard comparator",
        limitations="Challenge overview, not a peer-reviewed comparison of classifiers; outside 2024-2026 window",
        relevance_to_paveguard="Companion citation for crowdsensing-based road inspection and origin of RDD2022 (not counted toward 2024-2026 minimum)",
        verification_status="Stable IEEE DOI cited; outside the 2024–2026 count",
    ),
    dict(
        ref_id="F2",
        ieee_citation=(
            'M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for '
            'convolutional neural networks," in *Proc. 36th Int. Conf. Machine '
            'Learning (ICML)*, 2019, pp. 6105-6114.'
        ),
        year="2019",
        window="Outside 2024-2026 window (foundational method citation)",
        doi_or_source="https://arxiv.org/abs/1905.11946",
        problem="Efficient convolutional network scaling",
        dataset="ImageNet classification and transfer benchmarks",
        country_or_region="Not applicable",
        capture_method="Not applicable",
        architecture_method="EfficientNet compound scaling; EfficientNetB0 baseline",
        preprocessing_or_augmentation="Paper's ImageNet preprocessing (not the PaveGuard pipeline)",
        split_evaluation_protocol="ImageNet/transfer protocols reported in paper",
        metrics="Accuracy, parameters, FLOPs",
        best_reported_result="Paper reports EfficientNet scaling results; exact figures not re-entered here",
        limitations="Foundational paper; domain is generic ImageNet, not road damage",
        relevance_to_paveguard="Primary architecture citation for the EfficientNetB0 candidate (frozen ImageNet base + Sequential head)",
        verification_status="arXiv 1905.11946 stable; outside the 2024–2026 count",
    ),
]


def strip_markdown(text: str) -> str:
    text = text.replace("**", "").replace("*", "")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_table() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        if not re.match(r"^\|\s*\d+\s*\|", line):
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(cells) < 9:
            continue
        number = int(cells[0])
        link_match = re.search(r"\[(10\.[^\]]+)\]\(([^)]+)\)", cells[8])
        doi = link_match.group(1) if link_match else ""
        url = link_match.group(2) if link_match else ""
        rows.append(
            {
                "ref_id": str(number),
                "ieee_citation": strip_markdown(cells[1]),
                "year": cells[2],
                "doi_or_source": url,
                "problem": FIELDS[number]["problem"],
                "dataset": strip_markdown(cells[4]),
                "country_or_region": FIELDS[number]["country"],
                "capture_method": FIELDS[number]["capture"],
                "architecture_method": strip_markdown(cells[3]),
                "preprocessing_or_augmentation": FIELDS[number]["preprocessing"],
                "split_evaluation_protocol": FIELDS[number]["split"],
                "metrics": FIELDS[number]["metrics"],
                "best_reported_result": strip_markdown(cells[5]),
                "limitations": strip_markdown(cells[6]),
                "relevance_to_paveguard": strip_markdown(cells[7]),
                "verification_status": (
                    "Crossref + OpenAlex metadata verified; details marked not "
                    "independently confirmed in literature-table.md"
                    if "not independently confirmed" in cells[6].lower()
                    or "not confirmed" in cells[6].lower()
                    else "Crossref + OpenAlex metadata verified; abstract/full-text checks recorded in literature-table.md"
                ),
                "window": "2024-2026",
            }
        )
    return rows


def main() -> int:
    rows = parse_table()
    if len(rows) < 8:
        raise SystemExit(f"Only {len(rows)} verified 2024-2026 rows parsed")
    rows.extend(EXTRA_ROWS)
    columns = list(rows[0].keys())
    csv_path = OUT_DIR / "literature-matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    strict_count = sum(
        1 for row in rows if row["ref_id"] not in {"F1", "F2", "C1"}
    )
    md_lines = [
        "# PaveGuard — structured literature matrix",
        "",
        "Generated from the verified table in `literature-table.md`; do not "
        "edit by hand. Fields not independently confirmed in the source "
        "verification are explicitly marked.",
        "",
        f"**2024–2026 scholarly literature entries:** {strict_count} rows "
        "(26 scholarly literature entries in total across the table, "
        "including at least 21 conservative qualifying research papers; the "
        "remainder are a dataset article, book chapters, a review and a "
        "perspective/editorial), plus "
        f"{len(rows) - strict_count} foundational/companion citations "
        "outside the window.",
        "",
        "| Ref | Year | Citation | Problem | Dataset | Country/region | Capture | Architecture/method | Preprocessing/augmentation | Split | Metrics | Best reported result | Limitations | Relevance to PaveGuard | DOI/source |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    keys = [
        "ref_id",
        "year",
        "ieee_citation",
        "problem",
        "dataset",
        "country_or_region",
        "capture_method",
        "architecture_method",
        "preprocessing_or_augmentation",
        "split_evaluation_protocol",
        "metrics",
        "best_reported_result",
        "limitations",
        "relevance_to_paveguard",
        "doi_or_source",
    ]
    for row in rows:
        cells = [str(row[key]).replace("|", "/") for key in keys]
        md_lines.append("| " + " | ".join(cells) + " |")
    (OUT_DIR / "literature-matrix.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    ref_lines = [
        "# PaveGuard — verified IEEE references",
        "",
        "2024–2026 scholarly literature entries: "
        f"{strict_count} verified rows — 26 scholarly literature entries in "
        "total across the table, including at least 21 conservative qualifying "
        "research papers (the remainder are a dataset article, book chapters, "
        "a review and a perspective/editorial). Foundational method and "
        "companion papers (outside window) are listed separately and are not "
        "counted.",
        "",
        "## 2024–2026 scholarly literature entries",
        "",
    ]
    outside_ids = {"F1", "F2", "C1"}
    for row in rows:
        if row["ref_id"] in outside_ids:
            continue
        ref_lines.append(f"[{row['ref_id']}] {row['ieee_citation']} doi: {row['doi_or_source']}.")
        ref_lines.append("")
    ref_lines += [
        "## Foundational architecture and companion papers (outside the 2024–2026 window)",
        "",
    ]
    for row in rows:
        if row["ref_id"] in outside_ids:
            ref_lines.append(f"[{row['ref_id']}] {row['ieee_citation']} {row['doi_or_source']}.")
            ref_lines.append("")
    ref_lines += [
        "## Evidence map for the requested themes",
        "",
        "Every statement below points to a verified record above; where a paper "
        "does not directly study the theme, that limit is stated.",
        "",
        "- **Motorcycle-mounted cameras:** RDD2022 [1] is the multi-national "
        "dataset whose seven sub-datasets include China_MotorBike; our extracted "
        "corpus includes that official subset. The South Africa transfer study "
        "[17] uses windshield-mounted imagery and shows severe cross-domain "
        "degradation. No verified 2024–2026 paper in this table isolates a "
        "motorcycle-camera accuracy effect.",
        "- **MobileNetV2:** architecture and efficiency evidence is from "
        "Sandler et al. [F1] (outside window). Road-damage lightweight "
        "efficiency context is provided by [3], [13] and [15]; these papers use "
        "different detector families and do not validate our classifier.",
        "- **EfficientNetB0:** architecture/scaling evidence is from Tan and Le "
        "[F2] (outside window). Omoniyi et al. [16] explicitly include "
        "pre-trained EfficientNet-B0 among models evaluated for crack detection, "
        "but that study is binary crack classification on concrete imagery, "
        "not multi-label RDD2022 classification.",
        "- **Lightweight inference:** [3] reports 2.3 M parameters and 111.9 FPS "
        "for an improved YOLOv8n; [13] reports a 2.2 M-parameter lightweight "
        "crack detector; [15] reports parameter/FLOP reductions with minimal "
        "mAP change. These support the importance of the efficiency constraint "
        "R4, not our measured latency.",
        "- **Cross-country generalisation:** [1] defines the six-country "
        "benchmark; [17] reports cross-domain degradation/failure in a "
        "South Africa–India transfer study; [21] quantifies multi-country "
        "domain shift in federated detector experiments; [22] reports a public-"
        "to-UAV domain gap; [25] reviews cross-country collaborations. These "
        "motivate our held-out Czech evaluation and predict the drop we observe.",
        "- **Crowdsourced road inspection:** the CRDDC'2022 challenge paper [C1] "
        "and the RDD2022 dataset paper [1] describe the crowdsensing-based "
        "multi-country benchmark. This is provenance/context; it is not counted "
        "toward the conservative qualifying-research-paper count.",
        "",
        "**Comparison scope note:** none of the detector studies [2]–[24] "
        "validates our TensorFlow/Keras Sequential classifier results; they are "
        "used only for problem motivation, architecture evidence, methodological "
        "obligations and published-result context, with metric differences made "
        "explicit in the reports.",
        "",
    ]
    (OUT_DIR / "verified-references.md").write_text("\n".join(ref_lines), encoding="utf-8")
    print(f"Wrote {csv_path}, literature-matrix.md, verified-references.md ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
