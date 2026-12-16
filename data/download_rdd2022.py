"""Download helper for the official RDD2022 release.

The dataset is **not** committed to this repository. This script obtains it
from the official Figshare release and verifies that the extracted directory
layout matches what :mod:`paveguard.dataset_audit` expects.

Official source
---------------
* Record:  https://doi.org/10.6084/m9.figshare.21431547.v1
* Archive:  https://ndownloader.figshare.com/files/38030910
             (13,264,172,619 bytes, ``application/zip``)
* Licence:  CC BY-SA 4.0 (images and annotations)

The release is **free and ungated** — no registration and no payment. (The
"registration / IEEE DataPort subscription" route sometimes quoted for
road-damage datasets applies to **RDD2019**, not to RDD2022.)

Usage
-----
::

    # Show what will be downloaded and where
    python data/download_rdd2022.py --info

    # Download the 13.26 GB archive into data/raw/
    python data/download_rdd2022.py --download --out data/raw

    # Extract it AND the seven nested per-country ZIPs it contains
    python data/download_rdd2022.py --extract --out data/raw

    # Verify an already-extracted tree
    python data/download_rdd2022.py --verify --root data/raw/RDD2022
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

FIGSHARE_RECORD_URL = "https://doi.org/10.6084/m9.figshare.21431547.v1"
ARCHIVE_URL = "https://ndownloader.figshare.com/files/38030910"
ARCHIVE_NAME = "RDD2022.zip"
ARCHIVE_BYTES = 13_264_172_619
LICENSE = "CC BY-SA 4.0"

#: The seven sub-datasets in the official release.
EXPECTED_SUBSETS = (
    "China_Drone",
    "China_MotorBike",
    "Czech",
    "India",
    "Japan",
    "Norway",
    "United_States",
)

#: Official train/test image counts, verified against the release file list.
EXPECTED_COUNTS = {
    "China_Drone": (2401, 0),
    "China_MotorBike": (1977, 500),
    "Czech": (2829, 709),
    "India": (7706, 1959),
    "Japan": (10506, 2627),
    "Norway": (8161, 2040),
    "United_States": (4805, 1200),
}

CHUNK = 1 << 20


def remote_size(url: str = ARCHIVE_URL) -> int | None:
    """Return the archive size in bytes, or ``None`` if it cannot be read."""
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            length = response.headers.get("Content-Length")
            return int(length) if length else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def print_info() -> None:
    """Print the official access details and the expected layout."""
    print("PaveGuard — RDD2022 official release")
    print(f"  Record : {FIGSHARE_RECORD_URL}")
    print(f"  Archive: {ARCHIVE_URL}")
    print(f"  Size   : {ARCHIVE_BYTES:,} bytes (~13.3 GB)")
    print(f"  Licence: {LICENSE}")
    print()
    print("Expected sub-dataset image counts (train / test):")
    for subset in EXPECTED_SUBSETS:
        train, test = EXPECTED_COUNTS[subset]
        print(f"  {subset:<18} {train:>6} / {test:>5}")
    print(f"  {'TOTAL':<18} {38385:>6} / {9035:>5}  (47,420 images)")
    print()
    print("Annotations are Pascal VOC XML (not COCO). The official test")
    print("annotations were never released, so PaveGuard uses a")
    print("leakage-aware re-split of the released train images.")
    print()
    print("NOTE: the release archive contains seven nested per-country ZIPs.")
    print("Both levels must be unpacked — use --extract, which does both.")


def download(out_dir: Path) -> Path:
    """Download the release archive into ``out_dir`` and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / ARCHIVE_NAME

    if target.exists() and target.stat().st_size == ARCHIVE_BYTES:
        print(f"Archive already present and complete: {target}")
        return target

    print(f"Downloading {ARCHIVE_BYTES:,} bytes to {target} ...")
    print("This will take a while and needs ~13 GB of free disk space.")
    request = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "paveguard/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=CHUNK)
        handle.flush()

    size = target.stat().st_size
    if size != ARCHIVE_BYTES:
        raise RuntimeError(
            f"Downloaded {size:,} bytes but expected {ARCHIVE_BYTES:,}. "
            "Re-run the command to resume from scratch."
        )
    print(f"Downloaded {target} ({size:,} bytes)")
    return target


def extract(archive: Path, out_dir: Path) -> Path:
    """Extract the release archive **and** its seven nested per-country ZIPs.

    The official release is a single 13.26 GB ZIP whose outer archive holds
    seven nested per-country ZIPs. Unzipping only the outer archive leaves no
    images or annotations visible, so both levels are unpacked here.

    The outer archive is ZIP64 (> 4 GB) and so is ``RDD2022/Norway.zip``
    (10.61 GB); Python's :mod:`zipfile` handles both.
    """
    import zipfile

    target = out_dir / "RDD2022"
    target.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {archive} -> {target} ...")
    with zipfile.ZipFile(archive) as outer:
        outer.extractall(target)

    nested = sorted(target.rglob("*.zip"))
    if not nested:
        print("No nested archives found — the outer archive may already be flat.")
        return target

    print(f"Extracting {len(nested)} nested per-country archive(s) ...")
    for inner_path in nested:
        inner_target = inner_path.parent
        with zipfile.ZipFile(inner_path) as inner:
            inner.extractall(inner_target)
        print(f"  {inner_path.name} -> {inner_target}")

    return target


def verify(root: Path) -> int:
    """Check that an extracted tree has the expected layout and counts."""
    if not root.exists():
        print(f"Dataset root not found: {root}", file=sys.stderr)
        return 1

    print(f"Verifying {root}")

    # The nested per-country ZIPs are the most common extraction mistake.
    leftover = sorted(root.glob("*.zip"))
    if leftover:
        print(f"  ! {len(leftover)} nested archive(s) still present: "
              f"{', '.join(path.name for path in leftover)}")
        print("    These must be unpacked too — each holds a sub-dataset's")
        print("    images/ and annotations/. See data/README.md §2.")
        return 1

    problems = 0
    total_images = 0
    total_xmls = 0

    for subset in EXPECTED_SUBSETS:
        subset_dir = root / subset
        if not subset_dir.is_dir():
            print(f"  MISSING sub-dataset: {subset}")
            problems += 1
            continue

        images = sum(1 for _ in (subset_dir / "train" / "images").glob("*.jpg"))
        test_dir = subset_dir / "test" / "images"
        test_images = sum(1 for _ in test_dir.glob("*.jpg")) if test_dir.is_dir() else 0
        xmls = sum(1 for _ in (subset_dir / "train" / "annotations" / "xmls").glob("*.xml"))

        expected_train, expected_test = EXPECTED_COUNTS[subset]
        status = "ok"
        if images != expected_train or test_images != expected_test:
            status = f"MISMATCH (expected {expected_train}/{expected_test})"
            problems += 1
        if xmls != images:
            status += f" — {images - xmls} train images without an XML"
            problems += 1

        total_images += images + test_images
        total_xmls += xmls
        print(f"  {subset:<18} train {images:>6}  test {test_images:>5}  xml {xmls:>6}  {status}")

    print(f"  {'TOTAL':<18} images {total_images:>6}  xml {total_xmls:>6}")
    if total_images != 47420:
        print(f"  MISMATCH: expected 47,420 images, found {total_images}")
        problems += 1

    if problems:
        print(f"\n{problems} problem(s) found.")
        return 1

    print("\nLayout matches the official release.")
    print("Next: python scripts/audit_dataset.py --root <this path> --hash-images")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--info", action="store_true", help="Print access details and exit.")
    parser.add_argument("--download", action="store_true", help="Download the release archive.")
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract the archive and its seven nested per-country ZIPs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "raw",
        help="Directory for the downloaded archive (default: data/raw).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify an extracted RDD2022 tree.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent / "raw" / "RDD2022",
        help="Extracted dataset root (default: data/raw/RDD2022).",
    )
    args = parser.parse_args()

    if args.info or not (args.download or args.verify):
        print_info()
        size = remote_size()
        if size:
            print(f"\nServer reports archive size: {size:,} bytes")
        if not (args.download or args.verify):
            print("\nUse --download to fetch the archive or --verify to check an extracted tree.")
        return 0

    if args.download:
        archive = download(args.out)
    else:
        archive = args.out / ARCHIVE_NAME

    if args.extract:
        if not archive.exists():
            print(f"Archive not found: {archive}", file=sys.stderr)
            return 1
        extract(archive, args.out)

    if args.verify:
        return verify(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
