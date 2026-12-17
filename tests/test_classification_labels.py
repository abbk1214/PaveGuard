"""Tests for the TensorFlow/Keras classification data-label utilities."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.labels import (  # noqa: E402
    TARGET_CLASSES,
    audit_records,
    build_split_records,
    image_to_annotation,
    labels_to_vector,
    parse_xml_labels,
)


def _write_xml(path: Path, labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    objects = "".join(
        f"<object><name>{label}</name><bndbox><xmin>1</xmin><ymin>1</ymin>"
        "<xmax>8</xmax><ymax>8</ymax></bndbox></object>"
        for label in labels
    )
    path.write_text(
        f"<annotation><filename>{path.stem}.jpg</filename>{objects}</annotation>",
        encoding="utf-8",
    )


def test_parse_xml_keeps_only_target_classes_and_preserves_multi_label(
    tmp_path: Path,
) -> None:
    xml_path = tmp_path / "x.xml"
    _write_xml(xml_path, ["D00", "D44", "D40", "D00"])
    targets, legacy = parse_xml_labels(xml_path)
    assert targets == ["D00", "D40"]
    assert legacy == ["D44"]
    assert labels_to_vector(targets) == [1, 0, 0, 1]


def test_negative_image_has_all_zero_vector() -> None:
    assert labels_to_vector([]) == [0, 0, 0, 0]
    assert TARGET_CLASSES == ("D00", "D10", "D20", "D40")


def test_image_to_annotation_maps_images_folder_to_voc_xmls() -> None:
    root = Path("/data/RDD2022")
    xml = image_to_annotation(
        root, "Japan/train/images/Japan_000001.jpg"
    )
    assert xml == Path("/data/RDD2022/Japan/train/annotations/xmls/Japan_000001.xml")


def test_image_to_annotation_rejects_unexpected_path() -> None:
    with pytest.raises(ValueError):
        image_to_annotation(Path("/data"), "Japan/Japan_000001.jpg")


def test_build_split_records_and_audit(tmp_path: Path) -> None:
    dataset = tmp_path / "RDD2022"
    for subset, stem, labels in (
        ("China_Drone", "a", ["D00", "D10"]),
        ("China_Drone", "b", []),
        ("United_States", "c", ["D40"]),
    ):
        image = dataset / subset / "train" / "images" / f"{stem}.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"fake-jpg")
        _write_xml(
            dataset / subset / "train" / "annotations" / "xmls" / f"{stem}.xml",
            labels,
        )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "train": [
                    "China_Drone/train/images/a.jpg",
                    "China_Drone/train/images/b.jpg",
                ],
                "val": ["United_States/train/images/c.jpg"],
                "test": ["United_States/train/images/c.jpg"],
                "held_out": ["United_States/train/images/c.jpg"],
            }
        ),
        encoding="utf-8",
    )

    records = build_split_records(dataset, manifest)
    assert len(records["train"]) == 2
    assert records["train"][0]["target"] == [1, 1, 0, 0]
    assert records["train"][1]["target"] == [0, 0, 0, 0]

    audit = audit_records(records)
    assert audit["partitions"]["train"]["images"] == 2
    assert audit["partitions"]["train"]["negatives"] == 1
    assert audit["partitions"]["train"]["positives"]["D00"] == 1
    assert audit["partitions"]["train"]["positives"]["D40"] == 0


def test_missing_annotation_raises_loudly(tmp_path: Path) -> None:
    dataset = tmp_path / "RDD2022"
    image = dataset / "China_Drone" / "train" / "images" / "a.jpg"
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"fake")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "train": ["China_Drone/train/images/a.jpg"],
                "val": [],
                "test": [],
                "held_out": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        build_split_records(dataset, manifest)
