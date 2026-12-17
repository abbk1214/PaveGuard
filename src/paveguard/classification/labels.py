"""Image-level multi-label target construction from RDD2022 VOC XML.

The classification task is derived directly from the official annotations:

* target classes = the four RDD2022 challenge classes ``D00``, ``D10``,
  ``D20`` and ``D40`` (longitudinal crack, transverse crack, alligator crack,
  pothole);
* a photo's target is a 4-bit vector, with bit ``k = 1`` iff at least one box
  of that class is present in its VOC XML;
* boxes with legacy / out-of-taxonomy labels (``D44``, ``D50``, ``D43``,
  ``D01``, ``D11``, ``Repair``, ``Block crack``, ``D0w0``) are ignored, as
  instructed by the dataset organisers.

No image is dropped merely for having no target box: an image with zero target
boxes is a valid all-zero (negative) multi-label example.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

TARGET_CLASSES: tuple[str, ...] = ("D00", "D10", "D20", "D40")
CLASS_NAMES: dict[str, str] = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
}
PARTITIONS: tuple[str, ...] = ("train", "val", "test", "held_out")


def parse_xml_labels(xml_path: Path) -> tuple[list[str], list[str]]:
    """Return ``(target_labels, legacy_labels)`` for one VOC XML file.

    Parameters
    ----------
    xml_path:
        Official RDD2022 Pascal VOC annotation file.

    Returns
    -------
    tuple
        ``target_labels`` is the sorted unique list of target classes present;
        ``legacy_labels`` is the list of non-target label strings (with
        duplicates) for auditing purposes.
    """
    root = ET.parse(xml_path).getroot()
    targets: set[str] = set()
    legacy: list[str] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name in TARGET_CLASSES:
            targets.add(name)
        else:
            legacy.append(name)
    return sorted(targets), legacy


def labels_to_vector(labels: Sequence[str]) -> list[int]:
    """Convert class labels to a 4-bit binary target in ``TARGET_CLASSES`` order."""
    label_set = set(labels)
    return [1 if name in label_set else 0 for name in TARGET_CLASSES]


def image_to_annotation(root: Path, relative_image: str) -> Path:
    """Map ``<Subset>/<split>/images/<stem>.jpg`` to its VOC XML path."""
    rel = Path(relative_image)
    parts = rel.parts
    if "images" not in parts:
        raise ValueError(f"Unexpected RDD2022 image path: {relative_image}")
    index = parts.index("images")
    xml_parts = list(parts[:index]) + ["annotations", "xmls"]
    xml_rel = Path(*xml_parts) / (rel.stem + ".xml")
    return root / xml_rel


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load the committed split manifest JSON."""
    return json.loads(Path(manifest_path).read_text(encoding="utf-8"))


def build_split_records(
    dataset_root: Path,
    manifest_path: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Resolve every manifest entry to an image path, XML path and label vector.

    Raises
    ------
    FileNotFoundError
        If any manifest image or annotation is missing from the extracted
        dataset — the pipeline must not silently drop examples because that
        would change the evaluation set.
    """
    dataset_root = Path(dataset_root).resolve()
    manifest = load_manifest(manifest_path)
    records: dict[str, list[dict[str, Any]]] = {}

    for partition in PARTITIONS:
        partition_records: list[dict[str, Any]] = []
        for relative in manifest.get(partition, []):
            image_path = dataset_root / relative
            xml_path = image_to_annotation(dataset_root, relative)
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing image from manifest: {image_path}")
            if not xml_path.is_file():
                raise FileNotFoundError(f"Missing annotation from manifest: {xml_path}")
            labels, legacy = parse_xml_labels(xml_path)
            subset = relative.split("/", 1)[0]
            partition_records.append(
                {
                    "relative_path": relative,
                    "image_path": str(image_path),
                    "xml_path": str(xml_path),
                    "subset": subset,
                    "labels": labels,
                    "target": labels_to_vector(labels),
                    "legacy_labels": legacy,
                }
            )
        records[partition] = partition_records
    return records


def _partition_audit(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute class-presence counts, negatives and multi-label counts."""
    positives = Counter()
    negatives = 0
    label_cardinality = Counter()
    per_subset: dict[str, Counter] = {}
    for record in records:
        labels = record["labels"]
        positives.update(labels)
        label_cardinality[len(labels)] += 1
        if not labels:
            negatives += 1
        bucket = per_subset.setdefault(
            record["subset"],
            Counter(
                {
                    "images": 0,
                    "negatives": 0,
                    **{f"pos_{name}": 0 for name in TARGET_CLASSES},
                }
            ),
        )
        bucket["images"] += 1
        if not labels:
            bucket["negatives"] += 1
        for name in labels:
            bucket[f"pos_{name}"] += 1

    total = len(records)
    return {
        "images": total,
        "negatives": negatives,
        "negative_fraction": round(negatives / total, 4) if total else 0.0,
        "positives": {name: int(positives.get(name, 0)) for name in TARGET_CLASSES},
        "positive_fraction": {
            name: round(positives.get(name, 0) / total, 4) if total else 0.0
            for name in TARGET_CLASSES
        },
        "label_cardinality": {
            str(k): int(count) for k, count in sorted(label_cardinality.items())
        },
        "per_subset": {key: dict(value) for key, value in sorted(per_subset.items())},
    }


def audit_records(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Audit label balance and annotation coverage for all partitions."""
    legacy = Counter()
    for partition in PARTITIONS:
        for record in records.get(partition, []):
            legacy.update(record["legacy_labels"])

    audit = {
        "target_classes": list(TARGET_CLASSES),
        "partitions": {
            partition: _partition_audit(records.get(partition, []))
            for partition in PARTITIONS
        },
        "legacy_boxes_in_selected_partitions": dict(sorted(legacy.items())),
        "total_images": sum(len(records.get(p, [])) for p in PARTITIONS),
    }
    return audit


def write_index(
    records: dict[str, list[dict[str, Any]]],
    audit: dict[str, Any],
    output_path: Path,
) -> Path:
    """Write the label index and audit to one committed JSON file."""
    payload = {
        "target_classes": list(TARGET_CLASSES),
        "class_names": CLASS_NAMES,
        "audit": audit,
        "partitions": {
            partition: [
                {
                    "relative_path": record["relative_path"],
                    "subset": record["subset"],
                    "labels": record["labels"],
                    "target": record["target"],
                }
                for record in records.get(partition, [])
            ]
            for partition in PARTITIONS
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def load_index(index_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Rebuild manifest-style records from a saved label index.

    Paths are resolved relative to ``dataset_root`` passed by the caller via
    :func:`records_from_index`.
    """
    payload = json.loads(Path(index_path).read_text(encoding="utf-8"))
    return payload["partitions"]


def records_from_index(
    index_path: Path,
    dataset_root: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Load the committed index (fast; no XML parsing) and resolve paths."""
    dataset_root = Path(dataset_root).resolve()
    raw = load_index(index_path)
    result: dict[str, list[dict[str, Any]]] = {}
    for partition in PARTITIONS:
        rows = []
        for row in raw.get(partition, []):
            image_path = dataset_root / row["relative_path"]
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing image from index: {image_path}")
            rows.append(
                {
                    **row,
                    "image_path": str(image_path),
                    "target": [int(v) for v in row["target"]],
                }
            )
        result[partition] = rows
    return result
