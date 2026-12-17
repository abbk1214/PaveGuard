"""Download one nested RDD2022 country archive by HTTP range requests.

The official Figshare release is a single 13.3 GB ZIP containing seven *stored*
nested ZIPs (one per country). Because each nested archive is stored, any one
country's archive can be fetched byte-for-byte without downloading the other
countries. This script resolves the nested member's payload offset from its
local header and streams it to disk with a resumable range loop.

Usage
-----
    python scripts/fetch_rdd2022_country.py --country Czech \
        --out data/raw/archives/Czech.zip
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from fetch_rdd2022_samples import FIGURE_DOWNLOAD_URL, RemoteZip  # noqa: E402

CHUNK = 8 * 1024 * 1024


def remote_member_info(url: str, country: str) -> tuple[int, int, int]:
    """Return ``(payload_start, payload_size, expected_uncompressed)``."""
    remote = RemoteZip(url)
    name = f"RDD2022/{country}.zip"
    if name not in remote.entries:
        raise SystemExit(
            f"Unknown country {country!r}. Available: "
            f"{sorted(n for n in remote.entries)}"
        )
    entry = remote.entries[name]
    if entry.compress_type != 0:
        raise SystemExit(
            f"{name} is compressed (type {entry.compress_type}); only stored "
            "nested archives can be fetched without the whole outer archive."
        )
    # Read the local file header to find name/extra lengths.
    header_req = Request(url, headers={"Range": f"bytes={entry.header_offset}-{entry.header_offset + 29}"})
    with urlopen(header_req, timeout=60) as response:
        header = response.read()
    if header[:4] != b"PK\x03\x04":
        raise SystemExit("Unexpected local file header signature")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    payload_start = entry.header_offset + 30 + name_len + extra_len
    return payload_start, entry.compress_size, entry.file_size


def download_range(url: str, path: Path, start: int, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.stat().st_size if path.exists() else 0
    if existing > size:
        raise SystemExit(f"{path} is larger ({existing}) than expected ({size})")
    if existing == size:
        print(f"Already complete: {path} ({size / 1e6:.1f} MB)")
        return
    if existing:
        print(f"Resuming {path.name} at {existing / 1e6:.1f} MB of {size / 1e6:.1f} MB")
    t0 = time.time()
    written = existing
    with path.open("ab") as handle:
        while written < size:
            end = min(written + CHUNK, size) - 1
            req = Request(
                url,
                headers={"Range": f"bytes={start + written}-{start + end}"},
            )
            with urlopen(req, timeout=180) as response:
                status = getattr(response, "status", response.getcode())
                if status != 206:
                    raise SystemExit(f"Server returned HTTP {status}, expected 206")
                data = response.read()
            expected = end - written + 1
            if len(data) != expected:
                raise SystemExit(
                    f"Short read: got {len(data)} bytes, expected {expected}"
                )
            handle.write(data)
            written += len(data)
            elapsed = time.time() - t0
            rate = (written - existing) / 1e6 / max(elapsed, 1e-9)
            print(
                f"  {written / 1e6:7.1f} / {size / 1e6:.1f} MB "
                f"({100 * written / size:5.1f}%) {rate:.2f} MB/s",
                flush=True,
            )


def verify(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if not names:
            raise SystemExit(f"{path} is empty")
        sample = names[:1]
        for name in sample:
            if name.endswith("/"):
                continue
            archive.read(name)
        print(
            f"Verified {path.name}: {len(names)} members, "
            f"{path.stat().st_size / 1e6:.1f} MB"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--country", required=True, help="e.g. Czech, United_States")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--url", default=FIGURE_DOWNLOAD_URL)
    args = parser.parse_args()

    start, size, expected = remote_member_info(args.url, args.country)
    print(
        f"{args.country}: offset {start}, {size / 1e6:.1f} MB "
        f"(uncompressed {expected / 1e6:.1f} MB)",
        flush=True,
    )
    download_range(args.url, args.out, start, size)
    verify(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
