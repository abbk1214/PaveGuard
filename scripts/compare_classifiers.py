"""Compare trained PaveGuard classification runs against the frozen protocol.

Reads every ``reports/experiments/runs/<run>/`` directory that has both
``run.json`` and ``metrics.json``, evaluates the pre-registered R1-R4
thresholds from ``reports/research/ccp-protocol.md`` and applies the frozen
selection rule.

Outputs
-------
* ``reports/experiments/comparison.json`` — machine-readable results.
* ``reports/experiments/comparison.md`` — tables for the report.
* ``reports/experiments/comparison.png`` — accuracy vs cost chart.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "reports" / "experiments" / "runs"
OUT_DIR = REPO_ROOT / "reports" / "experiments"

# Frozen in reports/research/ccp-protocol.md (16 Dec 2026, before training).
THRESHOLDS = {
    "R1_macro_f1": 0.65,
    "R1_min_class_f1": 0.45,
    "R2_min_recall": 0.50,
    "R3_heldout_macro_f1": 0.45,
    "R3_max_drop": 0.20,
    "R4_model_mb": 25.0,
    "R4_latency_ms": 150.0,
    "R4_params": 5_000_000,
}
CLASSES = ("D00", "D10", "D20", "D40")
PRIMARY_SEED = 20241208


def evaluate_requirements(run: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    test = metrics["partitions"]["test"]["thresholds_tuned"]
    held = metrics["partitions"]["held_out"]["thresholds_tuned"]
    macro_f1 = float(test["macro_f1"])
    min_class_f1 = min(float(test["per_class"][name]["f1"]) for name in CLASSES)
    min_recall = min(float(test["per_class"][name]["recall"]) for name in CLASSES)
    held_macro = float(held["macro_f1"])
    drop = macro_f1 - held_macro
    latency = float(run["inference_latency"]["batch_1"]["ms_per_image"])
    model_mb = float(run["model_size_mb"])
    params = int(run["parameters"]["total_parameters"])

    checks = {
        "R1_macro_f1": macro_f1 >= THRESHOLDS["R1_macro_f1"],
        "R1_min_class_f1": min_class_f1 >= THRESHOLDS["R1_min_class_f1"],
        "R2_min_recall": min_recall >= THRESHOLDS["R2_min_recall"],
        "R3_heldout_macro_f1": held_macro >= THRESHOLDS["R3_heldout_macro_f1"],
        "R3_max_drop": drop <= THRESHOLDS["R3_max_drop"],
        "R4_model_mb": model_mb <= THRESHOLDS["R4_model_mb"],
        "R4_latency_ms": latency <= THRESHOLDS["R4_latency_ms"],
        "R4_params": params <= THRESHOLDS["R4_params"],
    }
    return {
        "macro_f1": macro_f1,
        "min_class_f1": min_class_f1,
        "min_recall": min_recall,
        "heldout_macro_f1": held_macro,
        "heldout_minus_incountry": drop,
        "latency_ms": latency,
        "model_mb": model_mb,
        "params": params,
        "checks": checks,
        "passed_R1_R2": checks["R1_macro_f1"]
        and checks["R1_min_class_f1"]
        and checks["R2_min_recall"],
        "passed_R3": checks["R3_heldout_macro_f1"] and checks["R3_max_drop"],
        "passed_R4": checks["R4_model_mb"] and checks["R4_latency_ms"] and checks["R4_params"],
    }


def select(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the frozen selection rule on the primary-seed candidate runs.

    Replicate seeds are reported separately for stability and must not change
    the architecture choice made from the pre-registered primary seed.
    """
    runs = [run for run in runs if run["seed"] == PRIMARY_SEED] or runs
    eligible = [run for run in runs if run["requirements"]["passed_R4"]]
    if not eligible:
        return {
            "selected_run": None,
            "reason": "No candidate met R4 (model size, latency and parameters).",
            "rule": "R4 hard feasibility filter; otherwise highest held-out macro-F1 meeting R1/R2.",
        }
    accurate = [run for run in eligible if run["requirements"]["passed_R1_R2"]]
    pool = accurate if accurate else eligible
    winner = max(pool, key=lambda run: (run["requirements"]["heldout_macro_f1"], run["requirements"]["macro_f1"]))
    return {
        "selected_run": winner["name"],
        "selected_architecture": winner["architecture"],
        "selected_seed": winner["seed"],
        "rule": (
            "R4-compliant candidate with highest held-out-country macro-F1 among "
            "those meeting R1/R2; if none meets R1/R2, best R4-compliant "
            "held-out macro-F1 with shortfalls reported."
        ),
        "fallback_used": not bool(accurate),
        "candidates_meeting_R1_R2": [run["name"] for run in accurate],
    }


def load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for run_dir in sorted(runs_dir.iterdir()) if runs_dir.is_dir() else []:
        run_file = run_dir / "run.json"
        metrics_file = run_dir / "metrics.json"
        if not (run_file.is_file() and metrics_file.is_file()):
            continue
        run = json.loads(run_file.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        # Prefer metrics recorded in evaluate_run; keep run metadata too.
        entry = {
            "name": run_dir.name,
            "architecture": run["config"]["architecture"],
            "seed": int(run["config"]["seed"]),
            "epochs_completed": int(run.get("epochs_completed", 0)),
            "training_seconds": float(run.get("training_seconds", 0.0)),
            "model_mb": float(run["model_size_mb"]),
            "params": int(run["parameters"]["total_parameters"]),
            "trainable_params": int(run["parameters"]["trainable_parameters"]),
            "model_path": str(Path("reports") / "experiments" / "runs" / run_dir.name / "model.keras"),
            "thresholds": metrics.get("thresholds", {}),
            "requirements": evaluate_requirements(run, metrics),
            "metrics": metrics,
        }
        runs.append(entry)
    return runs


def write_markdown(runs: list[dict[str, Any]], selection: dict[str, Any], path: Path) -> None:
    lines = [
        "# PaveGuard classification — candidate comparison",
        "",
        "Thresholds frozen in `reports/research/ccp-protocol.md` (16 Dec 2026, before training).",
        "",
        "| Run | Arch | Seed | Epochs | Train min | In-country macro-F1 | In-country min class F1 | Min recall | Held-out macro-F1 | Drop (pp) | Latency ms | Model MB | Params |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in sorted(runs, key=lambda item: (item["architecture"], item["seed"])):
        req = run["requirements"]
        lines.append(
            f"| {run['name']} | {run['architecture']} | {run['seed']} | "
            f"{run['epochs_completed']} | {run['training_seconds'] / 60:.1f} | "
            f"{req['macro_f1']:.3f} | {req['min_class_f1']:.3f} | "
            f"{req['min_recall']:.3f} | {req['heldout_macro_f1']:.3f} | "
            f"{100 * req['heldout_minus_incountry']:.1f} | "
            f"{req['latency_ms']:.1f} | {req['model_mb']:.2f} | {req['params']:,} |"
        )
    lines += ["", "## Requirement checks", ""]
    lines.append("| Run | R1 macro-F1 ≥0.65 | R1 min class F1 ≥0.45 | R2 recall ≥0.50 | R3 held-out ≥0.45 | R3 drop ≤20 pp | R4 size ≤25 MB | R4 latency ≤150 ms | R4 params ≤5M |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for run in sorted(runs, key=lambda item: (item["architecture"], item["seed"])):
        c = run["requirements"]["checks"]
        mark = lambda key: "PASS" if c[key] else "FAIL"
        lines.append(
            f"| {run['name']} | {mark('R1_macro_f1')} | {mark('R1_min_class_f1')} | "
            f"{mark('R2_min_recall')} | {mark('R3_heldout_macro_f1')} | "
            f"{mark('R3_max_drop')} | {mark('R4_model_mb')} | "
            f"{mark('R4_latency_ms')} | {mark('R4_params')} |"
        )
    lines += [
        "",
        f"**Selection rule:** {selection['rule']}",
        f"**Selected run:** `{selection['selected_run']}`"
        + (f" ({selection.get('selected_architecture')}, seed {selection.get('selected_seed')})" if selection.get("selected_architecture") else ""),
        "**Selection applies to the pre-registered primary seed "
        f"{PRIMARY_SEED}**; additional seeds are stability replicates and do "
        "not change the architecture choice.",
        f"**Fallback used:** {selection.get('fallback_used')}",
        "",
    ]
    replicate_runs = [run for run in runs if run["seed"] != PRIMARY_SEED]
    if replicate_runs:
        lines += [
            "## Replicate-seed stability (selected architecture)",
            "",
            "| Architecture | Seed | Epochs | Train min | In-country macro-F1 | Held-out macro-F1 | Latency ms | Model MB |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        selected_arch = selection.get("selected_architecture")
        for run in sorted(
            [run for run in runs if run["architecture"] == selected_arch],
            key=lambda item: item["seed"],
        ):
            req = run["requirements"]
            lines.append(
                f"| {run['architecture']} | {run['seed']} | {run['epochs_completed']} | "
                f"{run['training_seconds'] / 60:.1f} | {req['macro_f1']:.3f} | "
                f"{req['heldout_macro_f1']:.3f} | {req['latency_ms']:.1f} | "
                f"{req['model_mb']:.2f} |"
            )
        rows = [run for run in runs if run["architecture"] == selected_arch]
        if len(rows) > 1:
            import statistics

            values = [run["requirements"] for run in rows]
            lines.append("")
            lines.append(
                "Across seeds for "
                f"`{selected_arch}` (n={len(rows)}): in-country macro-F1 "
                f"mean {statistics.mean(v['macro_f1'] for v in values):.3f} "
                f"(sd {statistics.stdev(v['macro_f1'] for v in values) if len(values) > 1 else 0:.3f}); "
                f"held-out macro-F1 mean {statistics.mean(v['heldout_macro_f1'] for v in values):.3f} "
                f"(sd {statistics.stdev(v['heldout_macro_f1'] for v in values) if len(values) > 1 else 0:.3f})."
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_comparison(runs: list[dict[str, Any]], path: Path) -> None:
    if not runs:
        return
    # Primary-seed runs only, or all if no seed filtering is useful.
    primary = [run for run in runs if run["seed"] == 20241208] or runs
    labels = [f"{run['architecture']}\n(seed {run['seed']})" for run in primary]
    in_country = [run["requirements"]["macro_f1"] for run in primary]
    held_out = [run["requirements"]["heldout_macro_f1"] for run in primary]
    positions = range(len(primary))
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    width = 0.36
    axes[0].bar([p - width / 2 for p in positions], in_country, width, label="in-country test")
    axes[0].bar([p + width / 2 for p in positions], held_out, width, label="held-out Czech")
    axes[0].set_xticks(list(positions), labels, fontsize=8)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_title("Multi-label accuracy vs unseen country")
    axes[0].axhline(THRESHOLDS["R1_macro_f1"], color="black", linestyle="--", linewidth=0.8, label="R1 0.65")
    axes[0].axhline(THRESHOLDS["R3_heldout_macro_f1"], color="gray", linestyle=":", linewidth=0.8, label="R3 0.45")
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="y", alpha=0.3)

    latency = [run["requirements"]["latency_ms"] for run in primary]
    axes[1].bar([p - width / 2 for p in positions], latency, width, label="batch-1 latency")
    axes[1].axhline(THRESHOLDS["R4_latency_ms"], color="black", linestyle="--", linewidth=0.8)
    axes[1].set_xticks(list(positions), labels, fontsize=8)
    axes[1].set_ylabel("ms per image")
    axes[1].set_title("CPU inference latency (128×128)")
    axes[1].grid(axis="y", alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    runs = load_runs(args.runs_dir)
    if not runs:
        print(f"No run directories with run.json + metrics.json in {args.runs_dir}")
        return 1
    selection = select([run for run in runs if run["seed"] == PRIMARY_SEED] or runs)
    payload = {
        "thresholds": THRESHOLDS,
        "primary_seed": PRIMARY_SEED,
        "runs": runs,
        "selection": selection,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(runs, selection, args.out_dir / "comparison.md")
    plot_comparison(runs, args.out_dir / "comparison.png")
    print(f"Wrote {args.out_dir / 'comparison.md'} ({len(runs)} runs)")
    print(json.dumps(selection, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
