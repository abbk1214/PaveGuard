"""Create and refresh the small committed RDD2022 sample.

The full RDD2022 release is not committed (see ``data/README.md``). This
script copies a deterministic, small set of annotated training images and
their Pascal VOC XML labels from the extracted corpus into
``data/samples/classification/`` for quick inspection and smoke tests.

Run after building the classification index::

    python scripts/make_data_sample.py

The sample is redistributed under the dataset's CC BY-SA 4.0 licence with
attribution; see ``data/samples/classification/README.md``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.labels import (  # noqa: E402
    CLASS_NAMES,
    TARGET_CLASSES,
    image_to_annotation,
    load_index,
)

DEFAULT_INDEX = REPO_ROOT / "reports" / "experiments" / "classification-index.json"
DEFAULT_OUT = REPO_ROOT / "data" / "samples" / "classification"


def choose_samples(partitions: dict) -> list[dict]:
    """Pick one example per target class plus one negative, deterministically."""
    selected: list[dict] = []
    seen_labels: set[tuple[str, ...]] = set()
    rows = list(partitions.get("train", [])) + list(partitions.get("test", [])) + list(
        partitions.get("val", [])
    )
    # Always include one all-zero (negative) road image when available.
    for row in rows:
        if not row.get("labels"):
            selected.append({**row, "sample_group": "negative"})
            seen_labels.add(("NEGATIVE",))
            break
    # Prefer clean single-class examples first, then fall back to multi-label
    # examples for any class that lacks a single-class representative.
    for row in rows:
        labels = row.get("labels", [])
        if len(labels) == 1 and (labels[0],) not in seen_labels:
            selected.append({**row, "sample_group": labels[0]})
            seen_labels.add((labels[0],))
    for row in rows:
        labels = row.get("labels", [])
        if len(labels) > 1:
            missing = [name for name in labels if (name,) not in seen_labels]
            if missing:
                selected.append({**row, "sample_group": missing[0]})
                seen_labels.add((missing[0],))
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data" / "raw" / "RDD2022")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not args.index.is_file():
        print(f"Index not found: {args.index}", file=sys.stderr)
        return 1
    payload = load_index(args.index)
    selected = choose_samples(payload)
    if len(selected) < 5:
        print(
            f"ERROR: only {len(selected)} sample(s) found; need at least one per "
            "class plus a negative. Check the index.",
            file=sys.stderr,
        )
        return 1

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    entries = []
    for index, row in enumerate(selected, 1):
        relative = Path(row["relative_path"])
        source_image = args.root / relative
        source_xml = image_to_annotation(args.root, row["relative_path"])
        if not source_image.is_file() or not source_xml.is_file():
            print(f"Missing source file for {relative}", file=sys.stderr)
            return 1
        group = row["sample_group"]
        stem = f"{index:02d}_{group}_{relative.stem}"
        dest_image = args.out / f"{stem}.jpg"
        dest_xml = args.out / f"{stem}.xml"
        shutil.copy2(source_image, dest_image)
        shutil.copy2(source_xml, dest_xml)
        entries.append(
            {
                "file": dest_image.name,
                "annotation": dest_xml.name,
                "original_relative_path": row["relative_path"],
                "subset": row.get("subset"),
                "labels": row.get("labels", []),
                "label_names": [CLASS_NAMES.get(name, "") for name in row.get("labels", [])],
                "target": [int(v) for v in row.get("target", [])],
            }
        )

    manifest = {
        "dataset": "RDD2022",
        "source": "https://doi.org/10.6084/m9.figshare.21431547.v1",
        "citation": (
            "D. Arya et al., RDD2022: A multi-national image dataset for "
            "automatic road damage detection, Geoscience Data Journal, 2024."
        ),
        "licence": "CC BY-SA 4.0",
        "note": (
            "Small illustrative sample redistributed under CC BY-SA 4.0; "
            "full corpus is not committed. See data/README.md."
        ),
        "samples": entries,
    }
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    readme = [
        "# RDD2022 classification sample",
        "",
        "Small deterministic sample copied from the official RDD2022 training data",
        "for quick inspection and smoke tests. **Not for training evaluation.**",
        "",
        "| File | Subset | Labels | Names |",
        "| --- | --- | --- | --- |",
    ]
    for entry in entries:
        readme.append(
            f"| `{entry['file']}` | {entry['subset']} | "
            f"{', '.join(entry['labels']) or 'none (negative)'} | "
            f"{', '.join(entry['label_names']) or 'negative road image'} |"
        )
    readme += [
        "",
        "**Source:** RDD2022 Figshare release, DOI `10.6084/m9.figshare.21431547.v1`.",
        "**Licence:** CC BY-SA 4.0 (images and annotations).",
        "These files remain under CC BY-SA 4.0; attribution to the RDD2022 authors is required.",
        "The full corpus is not included; obtain it with `data/download_rdd2022.py`",
        "or the per-country range helper `scripts/fetch_rdd2022_country.py`.",
        "",
    ]
    (args.out / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"Wrote {len(entries)} samples to {args.out}")
    for entry in entries:
        print(f"  {entry['file']}: {entry['labels'] or ['NEGATIVE']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
