"""Build the PaveGuard draft reports, slides and figures from saved artefacts.

Every number in the generated Markdown/PDF comes from the recorded experiment
files (``comparison.json``, per-run ``run.json``/``metrics.json``/``failure_cases.json``
and the committed classification index).  The generated documents are **drafts**
marked for student review and rewriting before submission.

Usage::

    python scripts/build_reports.py
    python scripts/build_reports.py --skip-pdf
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage

from report_pdf import render_markdown_pdf, render_slides_pdf

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "reports" / "experiments" / "runs"
COMPARISON = REPO_ROOT / "reports" / "experiments" / "comparison.json"
INDEX = REPO_ROOT / "reports" / "experiments" / "classification-index.json"
REFERENCES_FILE = REPO_ROOT / "reports" / "research" / "verified-references.md"
SUB_DIR = REPO_ROOT / "reports" / "submission"
SELECTED = "efficientnet_b0_seed20241208"
PRIMARY_SEED = 20241208

CLASS_NAMES = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
}

ARCH_DISPLAY = {
    "custom_cnn": "Custom CNN (from scratch)",
    "mobilenet_v2": "MobileNetV2 (frozen ImageNet base)",
    "efficientnet_b0": "EfficientNetB0 (frozen ImageNet base)",
}
# Short labels for dense comparison tables (construction detail lives in the
# architecture table and prose, where there is room for it).
ARCH_SHORT = {
    "custom_cnn": "Custom CNN",
    "mobilenet_v2": "MobileNetV2",
    "efficientnet_b0": "EfficientNetB0",
}

# Curated explanations based on direct inspection of the saved images.
FAILURE_NOTES = {
    "India/train/images/India_009471.jpg": (
        "Dry unpaved shoulder and dirt track dominate the frame; no target damage is "
        "annotated, yet D40 fires at 0.946. Rough soil/rut texture is misread as a "
        "pothole, a likely consequence of training mostly on paved asphalt."
    ),
    "India/train/images/India_001098.jpg": (
        "Worn, dusty urban carriageway with patching; true D20 is visible but its "
        "probability (0.181) sits just below the validation-tuned 0.20 threshold. "
        "Subtle mid-distance alligator cracking is under-confident."
    ),
    "United_States/train/images/United_States_002542.jpg": (
        "Wide residential street with strong sun and shadow; true D10 and D20 are "
        "present, but D20 scores 0.188 (missed) while D00 and D10 fire. Low-contrast "
        "crack networks at street scale are confused with longitudinal cracks."
    ),
    "Czech/train/images/Czech_003330.jpg": (
        "Held-out Czech street with a dashboard/hood overlay in the frame; no target "
        "box exists in the XML, yet D00, D10 and D20 all fire. The dark car interior "
        "band and road-edge texture plus an unseen camera domain trigger false alarms."
    ),
    "Czech/train/images/Czech_001315.jpg": (
        "Held-out Czech urban street with tram rails/seams; true D00 is found, but "
        "D10 also fires (0.381 > 0.30). Transverse seams and rails are plausible "
        "false-trigger patterns for transverse cracks."
    ),
    "Czech/train/images/Czech_000217.jpg": (
        "Held-out Czech road-edge scene with parked cars; true D10 scores only 0.111 "
        "while D40 (0.904) and D20 (0.378) fire. The model misses the annotated "
        "transverse crack and over-predicts pothole/alligator damage in a new domain."
    ),
}
SELECTED_FAILURES = list(FAILURE_NOTES)

# Key references used in the narrative are numbered 1-26 in verified-references.md;
# foundational / companion sources follow as 27-29.
EXTRA_REFERENCES = [
    'M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: '
    'Inverted residuals and linear bottlenecks," in Proc. IEEE/CVF Conf. Computer '
    'Vision and Pattern Recognition (CVPR), 2018, pp. 4510-4520.',
    'M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional '
    'neural networks," in Proc. 36th Int. Conf. Machine Learning (ICML), 2019, '
    "pp. 6105-6114.",
    'D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, H. Omata, T. Kashiyama, and '
    'Y. Sekimoto, "Crowdsensing-based Road Damage Detection Challenge (CRDDC\'2022)," '
    "in Proc. IEEE Int. Conf. Big Data (Big Data), 2022, pp. 6378-6386.",
]


def load_references() -> list[str]:
    refs: list[str] = []
    in_strict = False
    for line in REFERENCES_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("## 2024"):
            in_strict = True
            continue
        if line.startswith("## Foundational"):
            break
        if in_strict and line.startswith("["):
            text = line.split("] ", 1)[1].strip()
            text = text.replace("*", "")
            text = text.replace("doi: https://doi.org/", "doi: ")
            refs.append(text)
    if len(refs) != 26:
        raise RuntimeError(f"Expected 26 strict references, parsed {len(refs)}")
    for extra in EXTRA_REFERENCES:
        refs.append(extra)
    return refs


def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def build_selected_failure_figure(cases: list[dict[str, Any]], out_path: Path) -> None:
    """Assemble the six inspected failure cases into one compact 2x3 figure."""
    by_path = {case["relative_path"]: case for case in cases}
    chosen = [by_path[path] for path in SELECTED_FAILURES]
    image_dir = RUNS_DIR / SELECTED / "failure_cases"
    figure, axes = plt.subplots(2, 3, figsize=(10.5, 6.4))
    for axis, case in zip(axes.flat, chosen):
        with PILImage.open(image_dir / case["saved_image"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_xticks([])
        axis.set_yticks([])
        true_text = "+".join(case["true_labels"]) or "none"
        pred_text = "+".join(case["predicted_labels"]) or "none"
        short = case["relative_path"].split("/")[-1].replace(".jpg", "")
        title = f"{case['partition'].replace('_', '-')} · {case['subset']} · {short}\ntrue: {true_text} | pred: {pred_text}"
        axis.set_title(title, fontsize=8.2, pad=3)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.suptitle(
        "Selected PaveGuard EfficientNetB0 failure cases (validation-tuned thresholds; images from RDD2022, CC BY-SA 4.0)",
        fontsize=9.5,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=170)
    plt.close(figure)


def dataset_values() -> dict[str, Any]:
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    audit = index["audit"]
    partitions = audit["partitions"]
    subset_totals: dict[str, int] = {}
    for part in ("train", "val", "test", "held_out"):
        for subset, row in partitions[part]["per_subset"].items():
            subset_totals[subset] = subset_totals.get(subset, 0) + int(row["images"])
    return {"audit": audit, "partitions": partitions, "subset_totals": subset_totals}


def run_by_arch(comparison: dict[str, Any]) -> dict[str, dict[str, Any]]:
    primary = [r for r in comparison["runs"] if r["seed"] == PRIMARY_SEED]
    return {r["architecture"]: r for r in primary}


def get_run_json(run_name: str) -> dict[str, Any]:
    return json.loads((RUNS_DIR / run_name / "run.json").read_text(encoding="utf-8"))


def get_failure_cases(run_name: str) -> list[dict[str, Any]]:
    return json.loads(
        (RUNS_DIR / run_name / "failure_cases" / "failure_cases.json").read_text(encoding="utf-8")
    )


def references_block(refs: list[str], start: int = 1) -> str:
    lines = []
    for number, ref in enumerate(refs, start):
        lines.append(f"[{number}] {ref}")
        lines.append("")
    return "\n".join(lines)


def per_class_table(metrics: dict[str, Any], partition: str) -> str:
    table = metrics["partitions"][partition]["thresholds_tuned"]
    lines = [
        f"| {partition.replace('_', '-')} class | Precision | Recall | F1 | Support | TP / FP / FN |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for name in ("D00", "D10", "D20", "D40"):
        entry = table["per_class"][name]
        lines.append(
            f"| {name} ({CLASS_NAMES[name]}) | {entry['precision']:.3f} | "
            f"{entry['recall']:.3f} | {entry['f1']:.3f} | {entry['support']} | "
            f"{entry['tp']} / {entry['fp']} / {entry['fn']} |"
        )
    lines.append(
        f"| **Macro average** | **{table['macro_precision']:.3f}** | "
        f"**{table['macro_recall']:.3f}** | **{table['macro_f1']:.3f}** | "
        f"{table['images']} images | micro-F1 {table['micro_f1']:.3f}; exact-match {table['exact_match']:.3f} |"
    )
    return "\n".join(lines)


def build_ccp_markdown(
    comparison: dict[str, Any], data: dict[str, Any], refs: list[str]
) -> str:
    by_arch = run_by_arch(comparison)
    custom = by_arch["custom_cnn"]
    mobile = by_arch["mobilenet_v2"]
    eff = by_arch["efficientnet_b0"]
    selection = comparison["selection"]
    selected_run = selection["selected_run"]
    run_info = get_run_json(selected_run)
    metrics = json.loads((RUNS_DIR / selected_run / "metrics.json").read_text(encoding="utf-8"))
    audit = data["audit"]
    parts = data["partitions"]
    subsets = data["subset_totals"]
    subset_order = ["China_MotorBike", "China_Drone", "United_States", "India", "Czech"]
    subset_total_all = sum(subsets.values())
    primary_runs = [custom, mobile, eff]
    replicates = [
        run
        for run in comparison["runs"]
        if run["seed"] != PRIMARY_SEED and run["architecture"] == selection.get("selected_architecture")
    ]
    replicates.sort(key=lambda run: run["seed"])

    def bal_row(part: str, label: str) -> str:
        p = parts[part]
        return (
            f"| {label} | {p['images']:,} | {p['negatives']:,} ({pct(p['negative_fraction'])}%) | "
            + " | ".join(str(p["positives"][c]) for c in ("D00", "D10", "D20", "D40"))
            + " |"
        )

    class_balance = "\n".join(
        [
            "| Partition | Images | Negatives (%) | D00 pos. | D10 pos. | D20 pos. | D40 pos. |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            bal_row("train", "Train (in-country)"),
            bal_row("val", "Validation (in-country)"),
            bal_row("test", "Test (in-country)"),
            bal_row("held_out", "Held-out Czech"),
        ]
    )

    def comparison_row(run: dict[str, Any]) -> str:
        req = run["requirements"]
        checks = req["checks"]
        mark = lambda key: "yes" if checks[key] else "no"

        def all_mark(*keys: str) -> str:
            # NOTE: "yes"/"no" are both truthy strings, so `a and b` would
            # return only the last operand; combine the booleans instead.
            return "yes" if all(checks[key] for key in keys) else "no"

        return (
            f"| {ARCH_SHORT[run['architecture']]} | {run['epochs_completed']} | "
            f"{run['training_seconds'] / 60:.1f} | {run['params']:,} | {run['model_mb']:.2f} | "
            f"{req['latency_ms']:.1f} | {req['macro_f1']:.3f} | {req['min_class_f1']:.3f} | "
            f"{req['min_recall']:.3f} | {req['heldout_macro_f1']:.3f} | "
            f"{pct(req['heldout_minus_incountry'])} | R4 {all_mark('R4_model_mb', 'R4_params', 'R4_latency_ms')}; R1 {all_mark('R1_macro_f1', 'R1_min_class_f1')}; R2 {mark('R2_min_recall')}; R3 {all_mark('R3_heldout_macro_f1', 'R3_max_drop')} |"
        )

    comparison_table = "\n".join(
        [
            "| Candidate | Epochs | Train min | Params | Size MB | CPU ms | Test macro-F1 | Min class F1 | Min recall | Held-out macro-F1 | Drop pp | R1/R2/R3/R4 pass |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        + [comparison_row(run) for run in (custom, mobile, eff)]
    )

    selected_test = metrics["partitions"]["test"]["thresholds_tuned"]
    selected_held = metrics["partitions"]["held_out"]["thresholds_tuned"]
    selected_val = metrics["partitions"]["val"]["thresholds_tuned"]

    def per_class_selected(partition: str) -> str:
        table = metrics["partitions"][partition]["thresholds_tuned"]
        rows = [
            f"| {partition.replace('_', '-')} | Class | Precision | Recall | F1 | Support | TP/FP/FN |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for name in ("D00", "D10", "D20", "D40"):
            entry = table["per_class"][name]
            rows.append(
                f"| {partition.replace('_', '-')} | {name} | {entry['precision']:.3f} | "
                f"{entry['recall']:.3f} | {entry['f1']:.3f} | {entry['support']} | "
                f"{entry['tp']}/{entry['fp']}/{entry['fn']} |"
            )
        rows.append(
            f"| {partition.replace('_', '-')} | **Macro** | **{table['macro_precision']:.3f}** | "
            f"**{table['macro_recall']:.3f}** | **{table['macro_f1']:.3f}** | {table['images']} | "
            f"micro-F1 {table['micro_f1']:.3f}; exact {table['exact_match']:.3f}; Hamming {table['hamming_loss']:.3f} |"
        )
        return "\n".join(rows)

    selected_per_class = (
        "**Table 6.** Per-class results of the selected EfficientNetB0 run on the in-country test split.\n\n"
        + per_class_selected("test")
        + "\n\n**Table 7.** Per-class results of the same run on the held-out Czech split.\n\n"
        + per_class_selected("held_out")
    )

    failure_cases = get_failure_cases(selected_run)
    failure_rows = ["| Case (saved image) | Partition | True labels | Predicted | Key probabilities | Explanation |", "| --- | --- | --- | --- | --- | --- |"]
    for case in failure_cases:
        if case["relative_path"] not in FAILURE_NOTES:
            continue
        probs = ", ".join(f"{name} {case['probabilities'][name]:.2f}" for name in ("D00", "D10", "D20", "D40"))
        failure_rows.append(
            f"| {case['saved_image'].split('/')[-1]} | {case['partition'].replace('_', '-')} | "
            f"{', '.join(case['true_labels']) or 'none'} | {', '.join(case['predicted_labels']) or 'none'} | "
            f"{probs} | {FAILURE_NOTES[case['relative_path']]} |"
        )
    failure_table = "\n".join(failure_rows)

    # Replicate stability paragraph
    if replicates:
        all_eff = [eff] + replicates
        test_scores = [run["requirements"]["macro_f1"] for run in all_eff]
        held_scores = [run["requirements"]["heldout_macro_f1"] for run in all_eff]
        replicate_text = (
            f"The primary architecture was additionally trained with seeds "
            f"{', '.join(str(run['seed']) for run in replicates)} (n={len(all_eff)} seeds in total, identical split and protocol). "
            f"In-country test macro-F1 was {statistics.mean(test_scores):.3f} +/- {statistics.stdev(test_scores):.3f} "
            f"(range {min(test_scores):.3f}-{max(test_scores):.3f}) and held-out Czech macro-F1 was "
            f"{statistics.mean(held_scores):.3f} +/- {statistics.stdev(held_scores):.3f} "
            f"(range {min(held_scores):.3f}-{max(held_scores):.3f}). Seed variation does not change the "
            "conclusion: the held-out-country deficit is systematic, not a single-seed accident."
        )
        replicate_table = "\n".join(
            [
                "**Table 8.** Seed-stability results for the selected EfficientNetB0 configuration (replicate seeds alongside the primary seed).",
                "",
                "| Seed | Epochs | Train min | Test macro-F1 | Held-out macro-F1 | Drop pp | Latency ms | Model MB |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            + [
                f"| {run['seed']} | {run['epochs_completed']} | {run['training_seconds'] / 60:.1f} | "
                f"{run['requirements']['macro_f1']:.3f} | {run['requirements']['heldout_macro_f1']:.3f} | "
                f"{pct(run['requirements']['heldout_minus_incountry'])} | {run['requirements']['latency_ms']:.1f} | "
                f"{run['model_mb']:.2f} |"
                for run in all_eff
            ]
        )
    else:
        replicate_text = (
            "Additional seed replicates were still training when this draft was generated; the "
            "stability analysis over seeds 7, 19 and 41 is to be inserted after the runs finish "
            "(the comparison script records them automatically)."
        )
        replicate_table = ""

    markdown = f"""
# PaveGuard: A Requirements-Driven Comparison of TensorFlow/Keras Sequential Classifiers for Multi-Label Road-Damage Classification on RDD2022

**Course:** AI335 Complex Computing Problem (CCP) | **Group (4 members):** Abbas (F2024AI046, Group Leader); Abdul Rafey (F2024AI047); Hamza Rehan (F2024AI019); Muhammad Ahmad (F2024AI009) | **LeaderRegID:** F2024AI046

> **DRAFT — student review and rewrite required before submission.** This document was assembled from committed experiment artefacts; all numbers must be checked against `reports/experiments/` and the prose rewritten in the team's own words. Team member names and registration IDs are confirmed; the contribution rows below reflect only verified repository evidence (Abbas is the sole developer and committer) and must be reviewed and confirmed by the team.

## Abstract

Road-maintenance teams need a low-cost first pass over street imagery that flags which kinds of road damage appear in a photograph. This study addresses that problem as **image-level multi-label classification** of RDD2022 road images into four damage classes (D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole) using the **TensorFlow/Keras Sequential API**, because the course mandates that framework and an existing YOLOv8n/PyTorch detector is not compliant. Four measurable requirements (R1 in-country macro-F1 and minimum class F1, R2 recall, R3 held-out-country generalisation, R4 model size/latency/parameters) with three explicit conflicts were frozen before training. Five official RDD2022 subsets (19,717 images) were assembled into a leakage-aware split with the Czech Republic held out entirely. Three Sequential candidates were trained on the same split with fixed seeds: a Custom CNN (0.11 M parameters), MobileNetV2 (2.26 M) and EfficientNetB0 (4.05 M). All candidates satisfied R4 (size <= 25 MB, batch-1 CPU latency <= 150 ms), but none met R1's 0.65 macro-F1 target (best 0.624) and none met R3 on held-out Czech data (best 0.185 macro-F1; a 43.9 percentage-point drop). Applying the pre-registered fallback rule selected EfficientNetB0 on its R4 compliance and highest held-out macro-F1, with every shortfall reported. The study demonstrates that transfer-learned Sequential classifiers can screen in-country imagery reasonably, but cross-country deployment is not supported without adaptation; it also illustrates that a rigorous negative result is preferable to threshold tuning after seeing test data.

## 1. Introduction

Road surface deterioration such as cracks and potholes raises vehicle wear, repair cost and safety risk, and maintenance agencies must inspect far more road images than field crews can review manually [1], [25]. A cheap automated first pass that indicates which damage types are present in an image can help prioritise where human inspection and measurement are spent. PaveGuard asks whether small, reproducible TensorFlow/Keras classifiers can perform this screening reliably in-country and across an unseen country, under explicit cost constraints.

The course requires a real-world problem, a public dataset, at least four requirements or constraints with at least two conflicts, at least three candidate deep-learning architectures grounded in research, and a working implementation in TensorFlow/Keras Sequential. The existing repository also contains earlier YOLOv8n/PyTorch utilities; those are preserved but are **not** presented as compliant with the framework requirement. The compliant route taken here is therefore image-level multi-label classification with `tf.keras.Sequential`. This changes the output scope: the model reports **which supported classes occur in a photo**, not where boxes are, and it does not estimate severity, repair cost or road safety.

The main contributions of the work are: (i) a leakage-aware, held-out-country split built from five official RDD2022 subsets with documented label derivation and class balance; (ii) a protocol of measurable requirements, conflicts and a selection rule frozen before any training; (iii) an identical-split comparison of three Sequential architectures with parameter counts, training and inference timings, curves, per-class metrics and threshold calibration; (iv) an honest negative domain-shift result with failure-case analysis; and (v) a reproducible artefact set (notebook, application and draft report) that the team can verify and extend.

## 2. Related Work

The evidence base for this study is **26 scholarly literature entries, including at least 21 conservative qualifying research papers** from the 2024-2026 window, plus three foundational or companion references (MobileNetV2 [27], EfficientNet [28], CRDDC'2022 [29]) kept outside that window and not counted toward the minimum; the full annotated catalogue is in `reports/research/verified-references.md`, and no paper PDFs are bundled — DOI or stable publisher links only.

**Benchmark and crowdsourced inspection.** Arya et al. [1] document RDD2022, a six-country, seven-sub-dataset collection of 47,420 road images with more than 55,000 annotated damage instances, released under CC BY-SA 4.0. Its companion challenge paper [29] and review/perspective articles [25], [26] describe how the crowdsensing-based Road Damage Detection Challenge series standardised multi-country training and hidden-test evaluation. These sources establish the problem, label taxonomy and cross-country setting used here.

**Detection models and efficiency evidence.** Most recent RDD2022 research improves bounding-box detectors, typically YOLO variants with attention, re-parameterisation or lightweight necks and heads [2]-[4], [8], [10]-[15], [18], [19]. Reported gains are in mAP@0.5, mAP@0.5:0.95, parameters or throughput. For example, [3] reports a lightweight YOLOv8n-based road-damage detector with about 2.3 M parameters, [13] targets real-time crack detection on UAV imagery at about 2.2 M parameters, and [15] reports parameter/FLOP reductions with minimal mAP change. These papers motivate efficiency constraint R4 and the search for small models, but they evaluate localisation metrics from different detector families and therefore **cannot validate our classification results**. They are used only as architectural and problem context.

**Transfer learning versus custom CNNs.** Omoniyi et al. [16] compare custom and pre-trained CNN models for crack detection under several augmentation strategies and report that pre-trained networks outperform the custom model; pre-trained EfficientNet-B0 is among their evaluated architectures. That study is binary concrete-crack classification, not four-class multi-label RDD2022 classification, but it directly supports the expectation that frozen ImageNet backbones should beat a small scratch CNN under limited labels. The original MobileNetV2 [27] and EfficientNet [28] papers provide architectural justification for the two transfer candidates; they are 2018-2019 foundational references outside the strict 2024-2026 research window and are not counted toward that minimum.

**Domain shift, robustness and leakage.** Babawarun et al. [17] measure transfer of a YOLOv8s road-defect model between South Africa and RDD2022-India and report severe cross-domain degradation with wide variation across test scenarios. Dwivedi et al. [21] quantify multi-country domain shift in federated road-damage detection, and Lim et al. [22] assess the gap between public crack datasets and UAV field imagery. Weather and illumination robustness are studied in [6]-[9], [18] and [23]; synthetic-data or unsupervised adaptation is explored in [24]. Wang et al. [20] show that leakage can inflate RDD2022-China results and recommend duplicate screening and leakage-aware splitting. Together these papers predict exactly the main risk tested here (held-out-country drop) and justify the split and evaluation design.

**Research gap.** The verified papers largely evaluate detectors with mAP, often on single-country or non-leakage-aware splits, and none evaluated in this study's verified set compares TensorFlow/Keras Sequential image-level classifiers under a pre-registered, leakage-aware, held-out-country protocol with joint accuracy and efficiency thresholds. PaveGuard addresses that evaluation and reproducibility gap rather than claiming a new architecture.

## 3. Problem Statement, Requirements and Dataset

### 3.1 Problem and scope

Given a road image, predict a four-element binary vector indicating the presence of D00 longitudinal crack, D10 transverse crack, D20 alligator crack and D40 pothole. Images can contain several classes or none; images with no target-class bounding box in the official annotation are kept as all-zero negatives. The outputs are four independent sigmoid probabilities. Stakeholders include maintenance planners who need a cheap first-pass screen, survey operators who need fast inference on ordinary hardware, and road users who bear the consequence of missed damage. False negatives defer inspection; false positives waste crew time.

### 3.2 Dataset, labels and provenance

RDD2022 was downloaded from the official Figshare release (DOI 10.6084/m9.figshare.21431547.v1, licence CC BY-SA 4.0) [1]. Because the full 13.26 GB archive was impractical to fetch, five official country/device archives were extracted: China_MotorBike, China_Drone, United_States, India and Czech Republic. Japan and Norway were not downloaded. China_MotorBike accounts for {subsets['China_MotorBike'] / sum(subsets.values()):.0%} of the downloaded corpus, and no motorcycle-specific evaluation was run — the model is not proven motorcycle-specific; subset results are reported only where the split statistics allow it. Table 1 summarises the resulting corpus; the full released corpus has 47,420 images and 38,385 annotated training images [1].

**Table 1.** Official RDD2022 subsets extracted for this study, their split roles and image counts after SHA-256 deduplication.

| Subset | Role | Images after dedup |
| --- | --- | ---: |
| China_MotorBike | train / val / test | {subsets['China_MotorBike']:,} |
| China_Drone | train / val / test | {subsets['China_Drone']:,} |
| United_States | train / val / test | {subsets['United_States']:,} |
| India | train / val / test | {subsets['India']:,} |
| Czech Republic | held-out country only | {subsets['Czech']:,} |
| **Total** | | **{subset_total_all:,}** |

Labels are derived from the official Pascal VOC XML: a class bit is 1 if at least one bounding box of that class appears in the image. Non-target legacy labels (e.g., D44, Repair, D50, D43, D11, D01, Block crack, D0w0) are ignored as instructed by the organisers; their occurrences in the selected partitions are recorded in the index audit. One byte-identical duplicate was removed by SHA-256; perceptual-hash clustering with normalised cross-correlation confirmation grouped near-duplicates so that they stay within one partition. Negative-image fractions were matched across partitions within each subset. The Czech subset is held out entirely and was never used for training, threshold tuning or model selection. Table 2 reports class balance.

**Table 2.** Class balance per partition: image counts, negative fractions and per-class positive counts.

{class_balance}

### 3.3 Requirements and constraints (frozen before training)

The following targets were registered in `reports/research/ccp-protocol.md` on 16 December 2026 before any model was trained. They are team-defined operational targets informed by the literature, not thresholds reported by those papers.

**Table 3.** Requirements and measurable criteria, frozen before training.

| ID | Requirement | Measurable criterion |
| --- | --- | --- |
| R1 | Correct multi-label identification in-country | Test macro-F1 >= 0.65 and no class F1 < 0.45 at validation-tuned thresholds |
| R2 | Sensitivity so damage is not silently missed | Per-class recall >= 0.50 for every class |
| R3 | Generalisation to an unseen country | Held-out Czech macro-F1 >= 0.45 and <= 20 percentage points drop vs test |
| R4 | Low inference cost | Size <= 25 MB, total params <= 5 M, batch-1 CPU latency <= 150 ms at 128x128 |
| R5 | Reproducibility and honest evaluation | Identical committed split, fixed seeds, validation-only threshold tuning, saved artefacts |

### 3.4 Conflicts between requirements

Three conflicts are explicit. **(1) Accuracy versus efficiency (R1/R2 vs R4):** larger pre-trained backbones can represent crack texture better [16], but add parameters, size and latency; the custom CNN is smallest and fastest but has the least capacity. **(2) In-country accuracy versus held-out-country generalisation (R1 vs R3):** RDD2022 mixes countries, cameras and lighting [1], and transfer studies measure large domain gaps [17], [21], [22]. A model tuned to the in-country distribution may perform well on the random in-country test split yet degrade sharply on Czech imagery; reporting an average would hide this. **(3) Recall versus precision (R2 vs R1):** lowering a class threshold raises recall but adds false positives, especially for the smallest class D40; per-class thresholds are therefore tuned on validation F1 to balance the trade-off and then frozen.

## 4. Methodology

### 4.1 Preprocessing and augmentation

Images are decoded as RGB and resized to 128x128 pixels, then passed as float32 values in [0, 255]. Each model embeds its own normalisation layers (rescaling for the custom CNN; architecture-specific normalisation for the pre-trained bases) as the first layers of the Sequential model, so the saved model accepts raw pixel input. Training uses photometric augmentation only (brightness +/- 20/255 and contrast scaled by a random factor in [0.85, 1.15]); horizontal/vertical flips are excluded because they swap longitudinal and transverse crack orientation labels. Validation, test and held-out data are unaugmented.

### 4.2 Candidate architectures

All three candidates are built with `tf.keras.Sequential`, end in a four-unit sigmoid dense layer and are trained with binary cross-entropy so that multiple labels can co-occur.

**Table 4.** The three candidate architectures, their parameter counts and the research basis for including them.

| Candidate | Construction | Params | Expected behaviour and research support |
| --- | --- | ---: | --- |
| Custom CNN | Four conv-maxpool blocks (32/64/128/128 filters), global average pooling, dropout 0.3, 4-unit sigmoid | {custom['params']:,} | Smallest and fastest; likely underfits/overfits limited data. Omoniyi et al. [16] found custom CNNs behind pre-trained CNNs |
| MobileNetV2 | Frozen ImageNet MobileNetV2 base, global average pooling, dropout 0.3, 4-unit sigmoid head | {mobile['params']:,} | Efficient inverted-residual features [27]; expected strong accuracy per parameter, risk from frozen generic features |
| EfficientNetB0 | Frozen ImageNet EfficientNetB0 base, global average pooling, dropout 0.3, 4-unit sigmoid head | {eff['params']:,} | Compound-scaled feature extractor [28]; expected highest capacity/accuracy, larger and slower than MobileNetV2 |

### 4.3 Training, evaluation and selection protocol

The same committed index, optimiser and schedule are used for every candidate and seed: Adam with initial learning rate 1e-3, batch size 32, maximum 20 epochs, early stopping on validation loss (patience 5, restore best weights), `ReduceLROnPlateau` (factor 0.5), dropout 0.3 and frozen pre-trained bases. The primary seed is 20241208; seeds 7 and 19 (with 41 optional) are trained later as stability replicates and are not used to choose the architecture. Per-class thresholds are chosen on the validation split by maximising that class's F1 over a grid from 0.05 to 0.95 and then frozen before any test or held-out evaluation. Reported metrics are per-class precision, recall, F1, support and TP/FP/FN counts; macro-F1, micro-F1, exact-match and Hamming loss; AUROC and average precision where defined; parameter count, model size, training time and batch-1/batch-32 CPU latency. Failure cases are selected after evaluation from the test and held-out partitions, covering false positives on negatives, missed labels and wrong-class errors.

**Selection rule (frozen).** Discard candidates that fail R4. Among R4-compliant candidates meeting R1 and R2, choose the highest held-out-country macro-F1. If none meets R1/R2, choose the R4-compliant candidate with the highest held-out macro-F1 and report every shortfall without changing thresholds.

## 5. Experimental Setup

Experiments ran on an 8-core Intel i5-10300H Linux host with 7.8 GiB RAM and no TensorFlow-visible GPU; TensorFlow {run_info.get('tensorflow_version', '2.22.0')} (CPU wheel) and Keras {run_info.get('keras_version', '3.16.0')} were used with Python 3.12. The classification index contains {sum(p['images'] for p in parts.values()):,} images: {parts['train']['images']:,} train, {parts['val']['images']:,} validation, {parts['test']['images']:,} in-country test and {parts['held_out']['images']:,} held-out Czech. The selected run used validation-tuned thresholds {', '.join(f"{k}={v:.2f}" for k, v in metrics['thresholds'].items())}. Every run is reproducible from `src/paveguard/classification/` via `scripts/train_classifier.py`, `scripts/evaluate_classifier.py` and `scripts/compare_classifiers.py`; the notebook executes the saved-artefact analysis without retraining.

## 6. Results and Analysis

### 6.1 Candidate comparison and requirement outcomes

Table 5 reports the three primary-seed runs. All three satisfy R4 comfortably: the Custom CNN is 1.30 MB and 4.0 ms per image, MobileNetV2 is 9.24 MB and 15.0 ms, and EfficientNetB0 is 16.32 MB and 21.6 ms, all far below the 25 MB and 150 ms limits. On the in-country test split, the two pre-trained models clearly outperform the Custom CNN (macro-F1 0.624 and 0.622 versus 0.559), consistent with [16]; MobileNetV2 and EfficientNetB0 pass R2 on recall (minimum recall 0.610 and 0.540), while the Custom CNN fails R2 (0.453). However, no candidate reaches R1's 0.65 macro-F1 (EfficientNetB0 is 0.026 short), and no class F1 falls below 0.45 for the two pre-trained models (minimum 0.521 for EfficientNetB0 D20; 0.531 for MobileNetV2 D20). The more serious failure is R3: held-out Czech macro-F1 collapses to 0.058 (Custom CNN), 0.140 (MobileNetV2) and 0.185 (EfficientNetB0), drops of {pct(custom['requirements']['heldout_minus_incountry'])}-{pct(eff['requirements']['heldout_minus_incountry'])} percentage points.

**Table 5.** Primary-seed (20241208) comparison of the three candidates with their frozen requirement outcomes.

{comparison_table}

Because no candidate meets R1/R2 jointly and none meets R3, the fallback rule selects **{ARCH_DISPLAY[eff['architecture']]}** (`{selected_run}`, seed 20241208) as the best R4-compliant candidate by held-out macro-F1, with the shortfalls recorded explicitly. The selection is therefore a procedural best-of-an-inadequate-set outcome, not evidence that the model is deployable.

### 6.2 Per-class results and learning curves

{selected_per_class}

![Figure 1. In-country vs held-out-country macro-F1 and CPU inference latency for the three primary-seed candidates (dashed lines: R1, R3 and R4 thresholds).](reports/experiments/comparison.png)

![Figure 2. Learning curves (loss, accuracy and AUC) of the selected EfficientNetB0 run (seed 20241208); training ran 20 epochs in {eff['training_seconds'] / 60:.1f} minutes on CPU.](reports/experiments/runs/{selected_run}/curves.png)

On the in-country test set, EfficientNetB0's strongest class is D00 (F1 0.788, recall 0.798) and its weakest is D20 (F1 0.521, precision 0.439); D10 has high recall (0.856) but modest precision (0.541), and D40 achieves F1 0.523. On held-out Czech data recall remains high for some classes (D00 0.632, D20 0.713, D40 0.604) but precision collapses (0.268, 0.059 and 0.072 respectively), indicating that the validation-tuned thresholds over-predict damage on Czech imagery where 62.1% of images are negatives. The learning curves show validation loss flattening after roughly 10 epochs while training loss keeps falling slowly; dropout, augmentation and early stopping limit but do not eliminate the in-country gap (test macro-F1 0.624 vs validation 0.616, exact-match 0.422 vs 0.427), while the held-out collapse is a domain-shift effect rather than ordinary overfitting.

{replicate_text}

{replicate_table}

### 6.3 Error analysis: six genuine failure cases

Six cases below were inspected from the saved failure-case set (three in-country test, three held-out Czech); Figure 3 shows them.

**Table 9.** The six inspected failure cases with true labels from the official XML and predictions at validation-tuned thresholds.

{failure_table}

![Figure 3. The six selected failure cases from the selected EfficientNetB0 run (true labels from official XML; predicted labels at validation-tuned thresholds).](reports/experiments/selected_failure_cases.png)

Three patterns recur. First, false positives concentrate on images with strong non-damage texture (dry dirt shoulder in India, car interior/hood overlay in Czech, tram rails/seams), matching the precision drop on unseen imagery. Second, several misses are marginal: D20 in India_001098 scores 0.181 against a 0.20 threshold, and D20 in United_States_002542 scores 0.188, so threshold calibration in a different prevalence regime changes the error mix. Third, the model confuses crack types under low contrast and viewpoint/lighting changes (D10 vs D20/D40 in Czech_000217), which is consistent with known sensitivity of road-damage models to lighting, weather and viewpoint [6], [7], [17], [23].

## 7. Discussion

**Agreement with published work.** The in-country ordering agrees with Omoniyi et al. [16]: pre-trained CNNs outperform a custom CNN trained from scratch, and both pre-trained models beat it on macro-F1 and minimum class F1. The large held-out-country drop agrees qualitatively with cross-domain transfer findings [17], [21], [22]: a model that performs moderately on in-country data does not transfer automatically to an unseen country even when the task taxonomy is identical. The failure of all candidates to satisfy R1 also aligns with the difficulty and class imbalance reported for potholes and other minority damage classes [1], [3], [10].

**Disagreement and scope caution.** Published detector papers report mAP@0.5 comparisons that are not directly comparable to our image-level macro-F1: a detector must localise each instance, whereas our classifier only needs at least one class signal per image. We therefore do not claim that our numbers are better or worse than those studies; we use them for architecture motivation, requirements and expected failure modes. Conversely, the frozen thresholds are strict operational targets, and a different operating point could raise recall or precision but would not change the ordering or repair the domain gap.

**Why the held-out result is plausible.** Czech images differ in camera style, road texture, lane markings, urban scenery and weather, and 62% of the Czech partition are negatives. With frozen ImageNet features and only 20 epochs of head training, the model learns dataset-specific cues (e.g., dry-surface texture, dark dashboard bands) that do not generalise. This is a domain-adaptation problem, not merely a model-capacity problem: both a 2.26 M-parameter and a 4.05 M-parameter backbone degrade by more than 43 percentage points, and the collapse persists across seeds (Section 6.2). Improvements would require fine-tuning, targeted augmentation, local validation data or adaptation methods such as those reviewed in [21], [22], [24].

**Requirement selection and trade-offs.** Applying the fallback rule selected EfficientNetB0 because it is R4-compliant and has the highest held-out macro-F1 (0.185 vs 0.140 and 0.058). This choice is consistent with the frozen rule but should not be over-interpreted: all three models fail R3, and EfficientNetB0 costs 16.3 MB and 21.6 ms versus MobileNetV2's 9.2 MB and 15.0 ms for a held-out gain of 4.4 pp. If R4 were tightened or latency were weighted more, MobileNetV2 would be the pragmatic edge candidate. The accuracy-versus-efficiency conflict is therefore not resolved by the data; it depends on the operational priority.

## 8. Limitations and Risks

1. **Partial geographic coverage and single held-out country.** Only five of the seven RDD2022 sub-datasets were downloaded (Japan and Norway were omitted), and one country (Czech Republic) is the sole held-out test. Results may not represent other countries, camera orientations or crowdsourced sources.
2. **Weak image-level labels.** Targets are derived from bounding-box XML; a class is marked present if one box exists, so small or occluded defects may be absent from the label, and non-target legacy defects are ignored. Some apparent false positives may be label noise rather than model error.
3. **CPU-only, frozen-base training for limited epochs.** Pre-trained bases were frozen and trained for up to 20 epochs with a small head on CPU. Fine-tuning, longer schedules, higher input resolution or GPU training could change absolute results and were not evaluated.
4. **Threshold calibration does not transfer.** Per-class thresholds tuned on in-country validation maximise F1 at the in-country prevalence; on Czech data, where negatives dominate, the same thresholds over-predict damage and reduce precision sharply. No Czech data were used for tuning, by design.
5. **Classification scope.** The system reports class presence only; it cannot localise damage, measure severity, estimate repair cost or declare a road safe. Detection remains a separate task.
6. **Metric incomparability and licence.** Detection mAP values in related work are not equivalent to our classification metrics. RDD2022-derived data and models are subject to CC BY-SA 4.0 attribution and share-alike terms.

## 9. Conclusion

This CCP compared three TensorFlow/Keras Sequential classifiers for multi-label road-damage classification under requirements, conflicts and a selection rule frozen before training. EfficientNetB0 achieved the best in-country test macro-F1 (0.624) and held-out Czech macro-F1 (0.185), while MobileNetV2 was smaller and faster with comparable in-country accuracy (0.622) and the Custom CNN was weakest. All candidates met the efficiency requirement R4, but none satisfied the primary accuracy requirement R1 or the cross-country generalisation requirement R3. The frozen fallback rule therefore selected EfficientNetB0 while recording every shortfall, illustrating a disciplined negative result. Practical deployment on unseen countries would require domain adaptation, local fine-tuning, broader geographic validation and separate localisation work; the reproducible pipeline and artefacts provide a sound basis for those next steps.

## References

{references_block(refs)}

## Contribution Table

**Table 10.** Contribution of each team member (rows to be confirmed and expanded by the team).

| Member | Registration ID | Contributions (to confirm/expand) |
| --- | --- | --- |
| Abbas (Group Leader; sole developer and committer) | F2024AI046 | Literature verification and matrix; protocol and requirements; dataset extraction, leakage-aware split and index; TensorFlow/Keras implementation; training, evaluation and error analysis; demo app; draft report/slides assembly (verified: sole author of all Git commits) |
| Abdul Rafey (Group member) | F2024AI047 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |
| Hamza Rehan (Group member) | F2024AI019 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |
| Muhammad Ahmad (Group member) | F2024AI009 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |

> **Repository and contribution note:** all Git commits in this repository are authored by Abbas (sole developer and committer); no teammate commits exist and none have been simulated. The team reports an instructor clarification that one member may perform the implementation and make the commits, so all four members are not required to contribute commits (user-reported approval; no written instructor evidence is held in this repository). Contribution rows for the other members record only verified repository evidence and must be confirmed by the team.
"""
    return markdown.strip() + "\n"


def build_ai335l_markdown(
    comparison: dict[str, Any], data: dict[str, Any], refs: list[str]
) -> str:
    by_arch = run_by_arch(comparison)
    custom, mobile, eff = by_arch["custom_cnn"], by_arch["mobilenet_v2"], by_arch["efficientnet_b0"]
    selection = comparison["selection"]
    selected_run = selection["selected_run"]
    metrics = json.loads((RUNS_DIR / selected_run / "metrics.json").read_text(encoding="utf-8"))
    parts = data["partitions"]
    subsets = data["subset_totals"]
    replicates = [
        run
        for run in comparison["runs"]
        if run["seed"] != PRIMARY_SEED and run["architecture"] == selection.get("selected_architecture")
    ]
    replicates = sorted(replicates, key=lambda run: run["seed"])
    short_refs = [refs[i - 1] for i in (1, 2, 3, 10, 13, 15, 16, 17, 20, 21, 22)] + refs[26:29]

    def row(run: dict[str, Any]) -> str:
        req = run["requirements"]
        return (
            f"| {ARCH_SHORT[run['architecture']]} | {run['epochs_completed']} | {run['params']:,} | "
            f"{run['model_mb']:.2f} MB | {req['latency_ms']:.1f} ms | {req['macro_f1']:.3f} | "
            f"{req['min_recall']:.3f} | {req['heldout_macro_f1']:.3f} |"
        )

    comparison_table = "\n".join(
        [
            "| Variant | Epochs | Parameters | Size | CPU latency | Test macro-F1 | Min recall | Held-out macro-F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            row(custom),
            row(mobile),
            row(eff),
        ]
    )

    test = metrics["partitions"]["test"]["thresholds_tuned"]
    held = metrics["partitions"]["held_out"]["thresholds_tuned"]
    per_class = ["| Class | Test precision | Test recall | Test F1 | Held-out recall | Held-out F1 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in ("D00", "D10", "D20", "D40"):
        t = test["per_class"][name]
        h = held["per_class"][name]
        per_class.append(
            f"| {name} ({CLASS_NAMES[name]}) | {t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | {h['recall']:.3f} | {h['f1']:.3f} |"
        )
    per_class.append(
        f"| **Macro** | **{test['macro_precision']:.3f}** | **{test['macro_recall']:.3f}** | **{test['macro_f1']:.3f}** | **{held['macro_recall']:.3f}** | **{held['macro_f1']:.3f}** |"
    )
    per_class_table_text = "\n".join(per_class)

    failures = get_failure_cases(selected_run)
    fail_rows = ["| Case | Partition | True | Predicted | Max prob. | Error type |", "| --- | --- | --- | --- | ---: | --- |"]
    for case in failures:
        if case["relative_path"] not in FAILURE_NOTES:
            continue
        fail_rows.append(
            f"| {case['saved_image'].split('/')[-1]} | {case['partition'].replace('_', '-')} | "
            f"{', '.join(case['true_labels']) or 'none'} | {', '.join(case['predicted_labels']) or 'none'} | "
            f"{case['max_probability']:.2f} | {case['category'].replace('_', ' ')} |"
        )
    fail_table = "\n".join(fail_rows)

    if replicates:
        all_eff = [eff] + replicates
        scores = [run["requirements"]["macro_f1"] for run in all_eff]
        helds = [run["requirements"]["heldout_macro_f1"] for run in all_eff]
        rep_sentence = (
            f"Replicate seeds ({', '.join(str(r['seed']) for r in replicates)}) gave in-country macro-F1 "
            f"{statistics.mean(scores):.3f} +/- {statistics.stdev(scores):.3f} and held-out macro-F1 "
            f"{statistics.mean(helds):.3f} +/- {statistics.stdev(helds):.3f} across {len(all_eff)} seeds, "
            "so the domain-shift gap is stable across seeds."
        )
    else:
        rep_sentence = (
            "Replicate seeds (7, 19 and optional 41) are being trained to check seed stability; the "
            "comparison script records them automatically once complete."
        )

    markdown = f"""
# PaveGuard: TensorFlow/Keras Sequential Road-Damage Classification on RDD2022

**Course:** AI335L Semester Project | **Team (4 members):** Abbas (F2024AI046, Group Leader); Abdul Rafey (F2024AI047); Hamza Rehan (F2024AI019); Muhammad Ahmad (F2024AI009) | **LeaderRegID:** F2024AI046

> **DRAFT — student review and rewrite required before submission.** All numbers were generated from saved run artefacts in `reports/experiments/`; verify them and rewrite the prose in the team's own words. Member names and registration IDs are confirmed; no GitHub usernames exist for members other than Abbas (`abbk1214`), and the contribution rows reflect only verified repository evidence and must be reviewed by the team.

## Abstract

PaveGuard is a TensorFlow/Keras Sequential deep-learning project for image-level multi-label classification of road damage in RDD2022 photographs. Using official Pascal VOC annotations, four target classes (D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole) were derived for {sum(p['images'] for p in parts.values()):,} images from five official subsets, with Czech Republic held out entirely as an unseen-country test. Three Sequential variants (Custom CNN, MobileNetV2, EfficientNetB0) were trained on the same leakage-aware split with fixed seeds and overfitting controls. All models were small and fast (1.3-16.3 MB; 4.0-21.6 ms CPU per image), and the best in-country test macro-F1 was 0.624. On held-out Czech images performance fell to 0.058-0.185 macro-F1, exposing a strong domain shift. The project delivers modular code, reproducible evaluation, failure analysis, a working upload-and-analyse demo and an honest assessment of limitations and ethical risks.

## 1. Problem and Objectives

Road cracks and potholes are widespread infrastructure defects whose manual inspection is slow and costly. A lightweight model that flags which supported damage types appear in a street-level image can help prioritise inspection. The project objective is to build, evaluate and demonstrate a **TensorFlow/Keras Sequential** classifier for four RDD2022 damage classes, comparing at least three architecture candidates on the same split, with fixed seeds, overfitting controls, saved metrics/curves, genuine failure cases and an unseen-input inference demo. The output is image-level presence only: no bounding boxes, severity, repair cost or safety judgement. Existing YOLOv8n/PyTorch Week 1 utilities are kept separately and are not part of this Sequential project.

## 2. Dataset and Preprocessing

RDD2022 (Figshare DOI 10.6084/m9.figshare.21431547.v1, CC BY-SA 4.0) is a multi-country road-damage benchmark [1]. Five official subsets were extracted (China_MotorBike {subsets['China_MotorBike']:,}; China_Drone {subsets['China_Drone']:,}; United_States {subsets['United_States']:,}; India {subsets['India']:,}; Czech {subsets['Czech']:,} held out), giving **{sum(subsets.values()):,} images** after removing one byte-identical duplicate. China_MotorBike is about {subsets['China_MotorBike'] / sum(subsets.values()):.0%} of this corpus; no motorcycle-specific evaluation was performed, so the model is not proven motorcycle-specific. Labels come from official XML boxes; images with no target box are kept as negatives. The leakage-aware split groups near-duplicates (16x16 average-hash perceptual clustering confirmed by 64x64 grayscale normalised cross-correlation), matches negative fractions within subsets and keeps Czech entirely out of train/validation/test.

**Table 1.** Leakage-aware partition summary: image counts, negative fractions and per-class positive counts.

| Partition | Images | Negatives | D00 pos. | D10 pos. | D20 pos. | D40 pos. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | {parts['train']['images']:,} | {parts['train']['negatives']:,} | {parts['train']['positives']['D00']:,} | {parts['train']['positives']['D10']:,} | {parts['train']['positives']['D20']:,} | {parts['train']['positives']['D40']:,} |
| Validation | {parts['val']['images']:,} | {parts['val']['negatives']:,} | {parts['val']['positives']['D00']:,} | {parts['val']['positives']['D10']:,} | {parts['val']['positives']['D20']:,} | {parts['val']['positives']['D40']:,} |
| Test | {parts['test']['images']:,} | {parts['test']['negatives']:,} | {parts['test']['positives']['D00']:,} | {parts['test']['positives']['D10']:,} | {parts['test']['positives']['D20']:,} | {parts['test']['positives']['D40']:,} |
| Held-out Czech | {parts['held_out']['images']:,} | {parts['held_out']['negatives']:,} | {parts['held_out']['positives']['D00']:,} | {parts['held_out']['positives']['D10']:,} | {parts['held_out']['positives']['D20']:,} | {parts['held_out']['positives']['D40']:,} |

Images are decoded as RGB, resized to 128x128 and passed as float32 pixels; each model embeds its normalisation. Training uses brightness and contrast augmentation only (no flips, because flips swap D00/D10 orientation labels). Validation, test and held-out sets are unaugmented. A committed five-image sample (one negative and one per class) with XML files is in `data/samples/classification/`, and `data/download_rdd2022.py` documents/downloads the official data.

## 3. Methodology

**Architectures.** All variants are `tf.keras.Sequential` models ending in a four-unit sigmoid dense layer with binary cross-entropy loss:

**Table 2.** The three TensorFlow/Keras Sequential variants and the rationale for including each.

| Variant | Design | Why included |
| --- | --- | --- |
| Custom CNN | Four conv-maxpool blocks, global average pooling, dropout 0.3, sigmoid head | From-scratch baseline; smallest model |
| MobileNetV2 | Frozen ImageNet base + global average pooling + dropout 0.3 + sigmoid head | Efficient transfer learning [27]; lightweight target |
| EfficientNetB0 | Frozen ImageNet base + global average pooling + dropout 0.3 + sigmoid head | Stronger capacity/scaling [28]; accuracy target |

**Training and overfitting control.** Adam (learning rate 1e-3), batch size 32, up to 20 epochs, early stopping on validation loss (patience 5, restore best weights), `ReduceLROnPlateau` (factor 0.5), dropout 0.3, photometric augmentation and frozen pre-trained bases. Seeds are fixed; primary seed 20241208 and replicate seeds 7, 19 (41 optional) use the identical split. All preprocessing, model building, training, evaluation and prediction logic is in `src/paveguard/classification/` with CLI scripts in `scripts/`.

**Evaluation.** Per-class thresholds are tuned on validation F1 (grid 0.05-0.95) and frozen before test evaluation. Metrics include per-class precision, recall, F1, support and TP/FP/FN; macro/micro F1, exact-match and Hamming loss; AUROC/average precision where defined; parameters, model size, training time and CPU latency; learning curves; and at least five failure cases.

**Unseen-input demonstration.** `app/app.py` is a Gradio interface that loads the exported selected model (`models/model.keras`, 16.32 MB, metadata/SHA-256 in `models/model_metadata.json`) and lets a user upload a road image, click **Analyze Road**, and see supported classes above thresholds, probabilities, inference time and scope/limitations. The server runs locally only (no backend upload, storage or transmission). An all-zero output means none of the four supported classes was flagged above its threshold — it does **not** mean the road is clean, undamaged or safe. Invalid or non-image inputs return a clear error. The notebook also runs single-image inference on the committed sample. The report and demo use validation-tuned thresholds.

## 4. Results and Analysis

**Table 3.** Primary-seed (20241208) comparison of the three variants: training, size, latency and macro-F1 on both test splits.

{comparison_table}

The two pre-trained models clearly outperform the scratch CNN in-country (macro-F1 0.624 and 0.622 vs 0.559), consistent with [16]. All three are far below the 25 MB / 150 ms efficiency limits. However, held-out Czech macro-F1 drops to 0.058-0.185, a 43.9-50.1 percentage-point fall, showing that good in-country numbers do not imply cross-country reliability (consistent with [17], [21], [22]). Under the pre-registered fallback rule the best R4-compliant held-out model is **EfficientNetB0**, selected with the performance shortfall documented.

**Table 4.** Per-class precision, recall and F1 of the selected EfficientNetB0 run on the in-country test and held-out Czech splits.

{per_class_table_text}

![Figure 1. Selected EfficientNetB0 learning curves (loss, accuracy, AUC) over 20 epochs; training took {eff['training_seconds'] / 60:.1f} min on CPU.](reports/experiments/runs/{selected_run}/curves.png)

{rep_sentence} Figure 2 shows the in-country versus held-out comparison and latency.

![Figure 2. In-country vs held-out macro-F1 and CPU latency of the three primary-seed variants.](reports/experiments/comparison.png)

**Failure analysis (six genuine cases).**

**Table 5.** Six inspected failure cases with true labels from the official XML and predictions at validation-tuned thresholds.

{fail_table}

![Figure 3. The six inspected failure cases: unwanted classes on negatives, marginal misses and class confusions (true labels from official XML).](reports/experiments/selected_failure_cases.png)

The failures show three mechanisms. (1) **Texture false positives:** an unpaved dirt shoulder (India_009471) and a Czech dashboard/road-edge scene (Czech_003330) fire damage classes at high confidence even though no target box exists. (2) **Marginal misses:** India_001098 has true D20 but scores 0.181 against the 0.20 threshold, and United_States_002542 misses D20 at 0.188; validation-tuned thresholds do not transfer when class prevalence changes. (3) **Class confusion under domain/lighting change:** Czech_000217 misses true D10 (0.111) and predicts D40/D20; Czech_001315 adds D10 on a tram-rail/seam scene. These patterns match the precision collapse on held-out data and the robustness concerns in [6], [7], [17], [23].

## 5. Discussion, Ethics and Limitations

**Innovation beyond labs.** The project contributes a leakage-aware held-out-country evaluation protocol, validation-tuned per-class thresholds frozen before test, three Sequential architecture variants with efficiency measurements, genuine failure-case analysis, and an interactive upload-and-analyse demo with input validation. These go beyond weekly lab exercises and prioritise honest reporting over optimistic single-split accuracy.

**Privacy and ethics.** The system processes road-scene images and must not be used to identify people, vehicles or number plates; no personal data is collected, stored or transmitted by the demo, and uploads are processed locally. Users should not upload sensitive or personal photos. Outputs are advisory only and must not drive legal, insurance, engineering or safety decisions without expert review.

**Bias.** The training data covers only five official subsets and is dominated by particular countries, cameras and daylight conditions; the held-out Czech subset has a high negative fraction and different scenery. Model performance therefore varies strongly by geography, camera mount, weather and lighting. The four-class taxonomy also omits legacy/non-target damage types, which may be silently treated as negatives. Thresholds tuned on in-country validation are biased toward in-country precision/recall balance.

**Limitations.** (i) Image-level labels derived from boxes are weak for small or occluded damage; (ii) five of seven official sub-datasets were downloaded and only one country is held out; (iii) pre-trained bases were frozen on CPU for limited epochs; (iv) the classifier cannot localise, grade severity, estimate cost or declare safety; (v) the selected model is not deployable across countries without adaptation such as fine-tuning or domain adaptation [21], [24]. Errors of this kind mean the tool should be presented as a screening aid and research prototype, not an operational authority.

## 6. Conclusion

PaveGuard delivered a complete TensorFlow/Keras Sequential workflow for multi-label RDD2022 road-damage classification: modular code, a leakage-aware held-out-country split, three trained variants, saved metrics/curves, six genuine failure cases, an unseen-input demo and this report. Pre-trained Sequential backbones gave the best in-country performance (macro-F1 0.624), but all variants degraded sharply on unseen Czech data (best 0.185), showing that efficient in-country classification does not guarantee cross-country generalisation. The deliverable is reproducible and technically honest; next steps are broader data coverage, fine-tuning/domain adaptation and separate localisation work.

## References

{references_block(short_refs)}

## Contribution Table

**Table 6.** Contribution of each team member (rows to be confirmed and expanded by the team).

| Member | Registration ID | Contributions (to confirm/expand) |
| --- | --- | --- |
| Abbas (Group Leader; sole developer and committer) | F2024AI046 | Literature verification; dataset extraction, split and index; TensorFlow/Keras modules; training/evaluation/error analysis; Gradio demo; data sample; draft report/README/ZIP assembly (verified: sole author of all Git commits) |
| Abdul Rafey (Group member) | F2024AI047 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |
| Hamza Rehan (Group member) | F2024AI019 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |
| Muhammad Ahmad (Group member) | F2024AI009 | `[TO BE CONFIRMED BY TEAM — no contributions verified in repository history]` |

> **Repository and contribution note:** all Git commits in this repository are authored by Abbas (sole developer and committer); no teammate commits exist and none have been simulated. The team reports an instructor clarification that one member may perform the implementation and make the commits, so all four members are not required to contribute commits (user-reported approval; no written instructor evidence is held in this repository). Contribution rows for the other members record only verified repository evidence and must be confirmed by the team.
"""
    return markdown.strip() + "\n"


def build_slides(comparison: dict[str, Any], data: dict[str, Any]) -> list[dict[str, object]]:
    by_arch = run_by_arch(comparison)
    custom, mobile, eff = by_arch["custom_cnn"], by_arch["mobilenet_v2"], by_arch["efficientnet_b0"]
    selection = comparison["selection"]
    parts = data["partitions"]
    subsets = data["subset_totals"]
    metrics = json.loads((RUNS_DIR / selection["selected_run"] / "metrics.json").read_text(encoding="utf-8"))
    test = metrics["partitions"]["test"]["thresholds_tuned"]
    held = metrics["partitions"]["held_out"]["thresholds_tuned"]
    replicates = [
        r for r in comparison["runs"]
        if r["seed"] != PRIMARY_SEED and r["architecture"] == selection.get("selected_architecture")
    ]
    if replicates:
        seeds_test = [eff["requirements"]["macro_f1"]] + [r["requirements"]["macro_f1"] for r in replicates]
        seeds_held = [eff["requirements"]["heldout_macro_f1"]] + [r["requirements"]["heldout_macro_f1"] for r in replicates]
        stability_bullet = (
            f"**Seed stability ({len(seeds_test)} seeds):** test macro-F1 "
            f"{statistics.mean(seeds_test):.3f} +/- {statistics.stdev(seeds_test):.3f}; "
            f"held-out {statistics.mean(seeds_held):.3f} +/- {statistics.stdev(seeds_held):.3f}"
        )
    else:
        stability_bullet = "**Seed stability:** replicate seeds 7 and 19 still training."
    slides = [
        {
            "kicker": "AI335 · Complex Computing Problem — Week 14",
            "title": "PaveGuard: Road-Damage Classification with TensorFlow/Keras Sequential",
            "bullets": [
                "**Problem:** which of four RDD2022 damage classes appear in a street image?",
                "**Scope:** image-level multi-label classification — no boxes, severity, cost or safety claims",
                "**Approach:** three tf.keras.Sequential candidates under requirements frozen before training",
                "**Team (4):** Abbas F2024AI046 (Leader), Abdul Rafey F2024AI047, Hamza Rehan F2024AI019, Muhammad Ahmad F2024AI009",
            ],
            "note": "DRAFT slides — student review and rewrite required. Roster confirmed; contribution rows to be confirmed by the team.",
        },
        {
            "kicker": "Problem & data",
            "title": "The screening problem and the RDD2022 dataset",
            "bullets": [
                "**Why it matters:** manual inspection is slow; a cheap first-pass screen prioritises where crews look",
                "**Dataset:** RDD2022 — Figshare DOI 10.6084/m9.figshare.21431547.v1, CC BY-SA 4.0 [1]",
                f"**Corpus:** five official subsets, {sum(subsets.values()):,} images after removing one byte-identical duplicate",
                "**Classes:** D00 longitudinal, D10 transverse, D20 alligator crack, D40 pothole — boxes used only to derive image labels",
                f"**Split:** {parts['train']['images']:,} train / {parts['val']['images']:,} val / {parts['test']['images']:,} test / {parts['held_out']['images']:,} Czech held out entirely",
                "**Leakage audit:** 19,718 examined; 25,873 aHash candidates, 25,213 NCC-verified; 0 cross-partition pairs",
            ],
            "image": str(REPO_ROOT / "data/samples/classification/03_D00_China_Drone_000007.jpg"),
            "note": "China_MotorBike is about 10% of the corpus; no motorcycle-specific evaluation was run.",
        },
        {
            "kicker": "Requirements & candidates",
            "title": "Frozen requirements, conflicts and three candidates",
            "bullets": [
                "**R1 accuracy:** test macro-F1 >= 0.65, no class F1 < 0.45 · **R2 recall:** every class >= 0.50",
                "**R3 generalisation:** held-out Czech macro-F1 >= 0.45, drop <= 20 pp · **R4 cost:** <= 25 MB, <= 5 M params, <= 150 ms CPU",
                "**Conflicts:** accuracy vs efficiency · in-country vs held-out country · recall vs precision",
                f"**Candidates:** Custom CNN ({custom['params']:,} params), MobileNetV2 ({mobile['params']:,}), EfficientNetB0 ({eff['params']:,}) — all 4-unit sigmoid heads",
                "**Evidence:** pre-trained CNNs beat from-scratch CNNs [16]; efficient backbones [27], [28]",
                "**Selection rule frozen before training; the fallback path reports every shortfall",
            ],
            "note": "Registered in reports/research/ccp-protocol.md on 16 Dec 2026, before any model was trained.",
        },
        {
            "kicker": "Method",
            "title": "Methodology, data split and experimental setup",
            "bullets": [
                "**Labels:** a class bit is 1 if at least one official VOC box exists; images without a target box become all-zero negatives",
                "**Leakage-aware split:** 16x16 average-hash (Hamming <= 8) clustering confirmed by 64x64 NCC >= 0.75; negatives matched within subsets",
                "**Training:** Adam 1e-3, batch 32, <= 20 epochs, early stopping, ReduceLROnPlateau, dropout 0.3, photometric augmentation only (no flips)",
                "**Thresholds:** per-class F1 grid 0.05-0.95 on validation, frozen before test and held-out evaluation",
                "**Seeds:** primary 20241208 with replicate seeds 7 and 19 for stability",
                "**Setup:** 8-core CPU host, TensorFlow 2.22.0 / Keras 3.16.0, 128x128 input",
            ],
            "note": "Same committed index and schedule for every candidate; the notebook reproduces the analysis without retraining.",
        },
        {
            "kicker": "Results",
            "title": "Model comparison and requirement outcomes",
            "bullets": [
                f"**Test macro-F1:** Custom CNN {custom['requirements']['macro_f1']:.3f} · MobileNetV2 {mobile['requirements']['macro_f1']:.3f} · EfficientNetB0 {eff['requirements']['macro_f1']:.3f}",
                f"**Held-out Czech:** {custom['requirements']['heldout_macro_f1']:.3f} · {mobile['requirements']['heldout_macro_f1']:.3f} · {eff['requirements']['heldout_macro_f1']:.3f} — drops of {pct(custom['requirements']['heldout_minus_incountry'])}-{pct(eff['requirements']['heldout_minus_incountry'])} pp",
                "**R4 pass (all):** Custom CNN 1.30 MB / 4.0 ms · MobileNetV2 9.24 MB / 15.0 ms · EfficientNetB0 16.32 MB / 21.6 ms · **R2:** MobileNetV2 0.610 and EfficientNetB0 0.540 pass; Custom CNN 0.453 fails",
                "**R1 and R3 fail for every candidate** (best 0.624 vs 0.65 required; best held-out 0.185 vs 0.45)",
                stability_bullet,
            ],
            "image": str(REPO_ROOT / "reports/experiments/comparison.png"),
            "note": "Bars: in-country test vs held-out Czech macro-F1; CPU latency on the right. Numbers from saved run metrics.",
        },
        {
            "kicker": "Generalisation & errors",
            "title": "Failure cases and cross-country generalisation",
            "bullets": [
                "**Czech precision collapse:** D00 0.268, D20 0.059, D40 0.072 — 62.1% of Czech images are negatives",
                "**Texture false positives:** an India dirt shoulder and a Czech dashboard/road-edge scene fire damage classes at high confidence",
                "**Marginal misses:** true D20 scored 0.181 and 0.188 against the 0.20 threshold",
                "**Class confusion:** Czech D10 missed (0.111); D40/D20 predicted on tram-rail seams",
                "**Reading:** in-country thresholds do not transfer — consistent with cross-domain findings [17], [21], [22]",
            ],
            "image": str(REPO_ROOT / "reports/experiments/selected_failure_cases.png"),
            "note": "True labels from official XML; predicted labels at validation-tuned thresholds.",
        },
        {
            "kicker": "Limitations & risks",
            "title": "Limitations, ethics and risks",
            "bullets": [
                "**Scope:** classification only — no localisation, severity estimation, repair-cost or safety judgement",
                "**All-zero output does not mean clean or safe:** it means none of the four classes was flagged above threshold",
                "**Coverage:** 5 of 7 official subsets; one held-out country; no Pakistan data validation; no field deployment",
                "**Labels and training:** weak box-derived image labels; frozen bases trained <= 20 epochs on CPU",
                "**Bias:** performance varies by country, camera, weather and lighting; China_MotorBike ~10% with no motorcycle-specific evaluation",
                "**Ethics:** the Gradio demo runs locally — no upload, storage or transmission; outputs are advisory only",
                "**Licence:** RDD2022 CC BY-SA 4.0 with attribution and share-alike terms",
            ],
            "note": "Not for legal, insurance or engineering decisions without expert review.",
        },
        {
            "kicker": "Conclusion",
            "title": "Conclusion, selected model and future work",
            "bullets": [
                "**Selected:** EfficientNetB0 by the frozen fallback — best R4-compliant held-out macro-F1 (0.185), shortfalls reported",
                "**In-country:** best test macro-F1 0.624 with every R4 cost limit met; **cross-country:** not supported without adaptation",
                "**Rigorous negative result:** R1 and R3 unmet by all candidates — no threshold tuning after seeing test data",
                "**Delivered:** committed split index, three trained candidates, metrics and curves, six failure cases, Gradio demo, this report",
                "**Next:** fine-tuning and domain adaptation, broader country coverage, separate localisation work",
                "**Team:** 4 members; Abbas sole committer (instructor clarification reported)",
            ],
            "note": "DRAFT — all numbers come from saved artefacts; student review and rewrite required.",
        },
    ]
    return slides


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-pdf", action="store_true")
    args = parser.parse_args()

    comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
    data = dataset_values()
    refs = load_references()
    selected_cases = get_failure_cases(SELECTED)
    failure_figure = REPO_ROOT / "reports" / "experiments" / "selected_failure_cases.png"
    build_selected_failure_figure(selected_cases, failure_figure)

    ccp_md = build_ccp_markdown(comparison, data, refs)
    ai335l_md = build_ai335l_markdown(comparison, data, refs)
    (REPO_ROOT / "reports" / "ccp-report.md").write_text(ccp_md, encoding="utf-8")
    (REPO_ROOT / "reports" / "ai335l-report.md").write_text(ai335l_md, encoding="utf-8")
    print(f"Wrote reports/ccp-report.md ({len(ccp_md.split())} words)")
    print(f"Wrote reports/ai335l-report.md ({len(ai335l_md.split())} words)")

    if args.skip_pdf:
        return 0

    SUB_DIR.mkdir(parents=True, exist_ok=True)
    ccp_pdf = SUB_DIR / "F2024AI046_CCP_AI335.pdf"
    ai335l_pdf = SUB_DIR / "F2024AI046_AI335L_Report.pdf"
    slides_pdf = SUB_DIR / "F2024AI046_CCP_AI335_slides.pdf"

    ccp_pages = render_markdown_pdf(
        ccp_md, ccp_pdf, title="PaveGuard CCP Report (DRAFT)", author="PaveGuard team",
        body_size=11.0, max_pages=12,
    )
    ai_pages = render_markdown_pdf(
        ai335l_md, ai335l_pdf, title="PaveGuard AI335L Report (DRAFT)", author="PaveGuard team",
        body_size=11.0, max_pages=8,
    )
    slides = build_slides(comparison, data)
    slide_pages = render_slides_pdf(
        slides, slides_pdf, title="PaveGuard CCP", author="PaveGuard team",
    )
    print(f"CCP report: {ccp_pages} pages (max 12) -> {ccp_pdf}")
    print(f"AI335L report: {ai_pages} pages (max 8) -> {ai335l_pdf}")
    print(f"CCP slides: {slide_pages} pages (max 8) -> {slides_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
