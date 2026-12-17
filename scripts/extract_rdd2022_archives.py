"""Extract the training portions of downloaded RDD2022 country ZIPs.

Only ``<Subset>/train/images`` and ``<Subset>/train/annotations/xmls`` are
extracted, because the official test images have no public annotations and
are not used for supervised evaluation. Official test metadata is not needed.

Usage::

    python scripts/extract_rdd2022_archives.py \
        --archives data/raw/archives --root data/raw/RDD2022
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()

    archives = sorted(args.archives.glob("*.zip"))
    if not archives:
        print(f"No archives found in {args.archives}")
        return 1
    args.root.mkdir(parents=True, exist_ok=True)
    for archive_path in archives:
        try:
            archive = zipfile.ZipFile(archive_path)
        except zipfile.BadZipFile:
            print(f"{archive_path.name}: incomplete/unreadable ZIP — skipped")
            continue
        with archive:
            extracted = 0
            try:
                for member in archive.namelist():
                    if member.endswith("/"):
                        continue
                    parts = Path(member).parts
                    if len(parts) < 4 or parts[1] != "train":
                        continue
                    if parts[2] not in {"images", "annotations"}:
                        continue
                    target = args.root / member
                    if target.exists() and target.stat().st_size == archive.getinfo(member).file_size:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as source, target.open("wb") as destination:
                        while True:
                            chunk = source.read(1 << 20)
                            if not chunk:
                                break
                            destination.write(chunk)
                    extracted += 1
            except zipfile.BadZipFile:
                print(f"{archive_path.name}: incomplete/corrupt ZIP while extracting — skipped after {extracted} new files")
                continue
            print(f"{archive_path.name}: extracted {extracted} new train files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
