"""Parse the official RDD2022 release file list into per-country/per-split counts.

Source: Figshare record 10.6084/m9.figshare.21431547.v1
        file `File_List_CRDDC_RDD2022.txt` (id 38030826).

The file is a Windows `dir /s` listing. We parse the tree paths to count, per
country and per split, how many images and how many XML annotations are
present. Nothing is downloaded from the 13 GB archive to do this.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

TREE_LINE = re.compile(r"^[|+\\ ]*[+\\]---(?P<name>.+)$")
FILE_LINE = re.compile(r"^[|+\\ ]*\|?\s+(?P<name>[\w\-. ]+\.(?:jpg|jpeg|png|xml))$", re.IGNORECASE)


def parse(path: Path) -> tuple[Counter, Counter, list[tuple[str, str]]]:
    """Return (image_counts, annotation_counts, sample_paths).

    Counts are keyed ``"<country>/<split>/<kind>"`` where kind is
    ``"images"`` or ``"xmls"``.
    """
    images: Counter = Counter()
    annotations: Counter = Counter()
    samples: list[tuple[str, str]] = []

    country: str | None = None
    split: str | None = None
    kind: str | None = None

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue

        tree = TREE_LINE.match(line)
        if tree:
            name = tree.group("name").strip()
            if name.lower() in {"images", "xmls", "annotations"}:
                kind = "xmls" if name.lower() in {"xmls", "annotations"} else "images"
                continue
            if name.lower() in {"train", "test"}:
                split = name.lower()
                kind = None
                continue
            country = name
            split = None
            kind = None
            continue

        file_match = FILE_LINE.match(line)
        if file_match and country and split:
            filename = file_match.group("name").strip()
            lower = filename.lower()
            if lower.endswith(".xml"):
                annotations[f"{country}/{split}/xmls"] += 1
                if len(samples) < 40:
                    samples.append((f"{country}/{split}/xmls", filename))
            else:
                images[f"{country}/{split}/images"] += 1
                if len(samples) < 40:
                    samples.append((f"{country}/{split}/images", filename))

    return images, annotations, samples


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: parse_rdd2022_filelist.py <File_List_CRDDC_RDD2022.txt>", file=sys.stderr)
        return 1
    path = Path(sys.argv[1])
    images, annotations, samples = parse(path)

    countries = sorted({key.split("/")[0] for key in images} | {key.split("/")[0] for key in annotations})

    print("| Country | Split | Images | XML annotations |")
    print("| --- | --- | ---: | ---: |")
    total_images = 0
    total_annotations = 0
    for country in countries:
        for split in ("train", "test"):
            img = images.get(f"{country}/{split}/images", 0)
            ann = annotations.get(f"{country}/{split}/xmls", 0)
            if img or ann:
                print(f"| {country} | {split} | {img} | {ann} |")
                total_images += img
                total_annotations += ann
    print(f"| **TOTAL** | | **{total_images}** | **{total_annotations}** |")

    print()
    print("Per-country totals:")
    per_country_images: dict[str, int] = defaultdict(int)
    per_country_annotations: dict[str, int] = defaultdict(int)
    for key, value in images.items():
        per_country_images[key.split("/")[0]] += value
    for key, value in annotations.items():
        per_country_annotations[key.split("/")[0]] += value
    for country in countries:
        print(
            f"  {country}: images={per_country_images.get(country, 0)} "
            f"xmls={per_country_annotations.get(country, 0)}"
        )

    print()
    print("First sample paths:")
    for folder, filename in samples[:15]:
        print(f"  {folder}/{filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
