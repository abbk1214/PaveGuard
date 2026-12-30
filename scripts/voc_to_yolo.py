"""Convert RDD2022 VOC XML annotations to YOLO detection format.

Uses the **committed, leakage-audited split manifest** (the same
train/val/test/held-out partitions as the classifier) so detector and
classifier are evaluated on identical image sets and no near-duplicate
leaks across partitions.

* Only the four supported challenge classes are converted:
  ``D00`` (index 0), ``D10`` (1), ``D20`` (2), ``D40`` (3).
  Legacy/out-of-taxonomy boxes (``D44``, ``Repair``, ``D01`` …) are
  ignored, matching the classifier's label policy.
* Images with no target box get an **empty label file** (YOLO
  background image) — never dropped, so class balance matches the
  classifier's partitions.
* Images are hard-linked when possible (same filesystem) and copied
  otherwise, so the raw dataset stays untouched.

Output layout::

    data/yolo/
      data.yaml
      <partition>/images/*.jpg
      <partition>/labels/*.txt

Usage
-----
    python scripts/voc_to_yolo.py \
        --root data/raw/RDD2022 \
        --manifest reports/research/split-manifest.json \
        --out data/yolo
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.labels import TARGET_CLASSES, image_to_annotation  # noqa: E402

CLASS_INDEX = {name: index for index, name in enumerate(TARGET_CLASSES)}


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os_link = getattr(__import__("os"), "link")
        os_link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _yolo_lines(xml_path: Path, width: int, height: int) -> list[str]:
    """YOLO lines (class cx cy w h, normalised) for target-class boxes."""
    lines: list[str] = []
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return lines
    for obj in root.iter("object"):
        name_el = obj.find("name")
        if name_el is None or (name_el.text or "").strip() not in CLASS_INDEX:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        try:
            xmin = float(box.findtext("xmin", "nan"))
            ymin = float(box.findtext("ymin", "nan"))
            xmax = float(box.findtext("xmax", "nan"))
            ymax = float(box.findtext("ymax", "nan"))
        except ValueError:
            continue
        if not all(map(lambda v: v == v, (xmin, ymin, xmax, ymax))):  # NaN check
            continue
        # Clamp to the image, then normalise.
        xmin, xmax = max(0.0, xmin), min(float(width), xmax)
        ymin, ymax = max(0.0, ymin), min(float(height), ymax)
        if xmax <= xmin or ymax <= ymin:
            continue
        cx = (xmin + xmax) / 2.0 / width
        cy = (ymin + ymax) / 2.0 / height
        w = (xmax - xmin) / width
        h = (ymax - ymin) / height
        index = CLASS_INDEX[(name_el.text or "").strip()]
        lines.append(
            f"{index} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        )
    return lines


def _image_size(image_path: Path) -> tuple[int, int]:
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {image_path}")
    height, width = image.shape[:2]
    return width, height


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    partitions = [
        p for p in ("train", "val", "test", "held_out") if manifest.get(p)
    ]
    args.out.mkdir(parents=True, exist_ok=True)

    stats: dict[str, dict] = {}
    class_boxes = {name: 0 for name in TARGET_CLASSES}
    empty_labels = 0

    for partition in partitions:
        images_out = args.out / partition / "images"
        labels_out = args.out / partition / "labels"
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)
        count = 0
        for relative in manifest[partition]:
            source = args.root / relative
            if not source.is_file():
                raise FileNotFoundError(f"Manifest image missing: {source}")
            destination = images_out / source.name
            _link_or_copy(source, destination)

            xml_path = image_to_annotation(args.root, relative)
            if not xml_path.is_file():
                raise FileNotFoundError(f"Annotation missing: {xml_path}")
            width, height = _image_size(source)
            lines = _yolo_lines(xml_path, width, height)
            for line in lines:
                class_boxes[TARGET_CLASSES[int(line.split()[0])]] += 1
            if not lines:
                empty_labels += 1
            (labels_out / f"{source.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
            count += 1
        stats[partition] = count
        print(f"{partition}: {count} images -> {images_out}")

    data_yaml = args.out / "data.yaml"
    # ``path:``/``train:``/``val:``/``test:`` are resolved by ultralytics
    # against ``path:``. ``held_out`` is NOT in ultralytics' path-joining
    # list (only train/val/test/minival are), so it must be written as an
    # absolute path or it resolves against the current working directory
    # and evaluation fails with "images not found".
    held_out_abs = (args.out / "held_out" / "images").resolve()
    data_yaml.write_text(
        "path: {path}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "held_out: {held_out}\n"
        "names:\n".format(path=args.out.resolve(), held_out=held_out_abs)
        + "".join(
            f"  {index}: {name}\n" for index, name in enumerate(TARGET_CLASSES)
        ),
        encoding="utf-8",
    )
    summary = {
        "partitions": stats,
        "boxes_per_class": class_boxes,
        "images_without_target_boxes": empty_labels,
        "data_yaml": str(data_yaml),
        "class_order": list(TARGET_CLASSES),
    }
    (args.out / "conversion-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Boxes per class:", class_boxes)
    print("Images with no target box (YOLO background):", empty_labels)
    print(f"Wrote {data_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
