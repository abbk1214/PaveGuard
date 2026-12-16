"""Fetch selected files from the official RDD2022 release without downloading 13 GB.

The official release is a single 13.26 GB ZIP hosted on Figshare
(``10.6084/m9.figshare.21431547.v1``). The server supports HTTP range
requests, so the ZIP central directory can be read from the end of the file
and individual members can then be fetched by byte range.

Archive layout (verified 2026-12-09)
------------------------------------
The outer archive holds **seven nested per-country ZIPs**, not the loose
image files::

    RDD2022/China_Drone.zip
    RDD2022/China_MotorBike.zip
    RDD2022/Czech.zip
    RDD2022/India.zip
    RDD2022/Japan.zip
    RDD2022/Norway.zip
    RDD2022/United_States.zip

Each inner ZIP holds ``<subset>/<split>/images/*.jpg`` and
``<subset>/<split>/annotations/xmls/*.xml``. The inner entries are **stored**
(uncompressed) and contiguous, so one range request per inner archive is
enough to fetch a whole block of members.

The outer archive is > 4 GB, so its End Of Central Directory record is a
ZIP64 record; the classic record stores ``0xFFFFFFFF`` placeholders and the
real offsets live in the ZIP64 structures. Both are handled below.

This tool is used in Week 1 to (a) verify the released directory layout and
(b) open representative samples and their XML annotations for inspection.
It is not a substitute for the full download when training.

Usage
-----
    python scripts/fetch_rdd2022_samples.py --out /tmp/rdd_samples --per-country 2
"""

from __future__ import annotations

import argparse
import io
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
from urllib.request import Request, urlopen

FIGURE_DOWNLOAD_URL = "https://ndownloader.figshare.com/files/38030910"
CHUNK = 1 << 20

#: Signature of a byte-range reader: ``fetch(start, end)`` returns those bytes.
Fetch = Callable[[int, int], bytes]

#: The seven per-country archives inside the release, in release order.
SUBSET_ARCHIVES: tuple[str, ...] = (
    "China_Drone",
    "China_MotorBike",
    "Czech",
    "India",
    "Japan",
    "Norway",
    "United_States",
)


@dataclass(frozen=True)
class RemoteEntry:
    """One member of the remote ZIP archive."""

    name: str
    #: Offset of the member's **local file header** inside the archive.
    header_offset: int
    #: Size of the member's compressed payload.
    compress_size: int
    #: Compression method (0 = stored, 8 = deflate).
    compress_type: int
    #: Size of the member after decompression.
    file_size: int


class RemoteZip:
    """Minimal random-access reader for a remote ZIP over HTTP range requests."""

    def __init__(self, url: str = FIGURE_DOWNLOAD_URL) -> None:
        self.url = url
        self.size = self._content_length()
        self.entries: dict[str, RemoteEntry] = {}
        self._read_central_directory()

    def _request(self, start: int, end: int) -> bytes:
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=180) as response:
            status = getattr(response, "status", response.getcode())
            if status != 206:
                raise RuntimeError(
                    f"Server ignored the Range request (HTTP {status}); refusing to "
                    "buffer the full archive in memory."
                )
            body = response.read()
        expected = end - start + 1
        if len(body) != expected:
            raise RuntimeError(
                f"Range request returned {len(body)} bytes, expected {expected}."
            )
        return body

    def _content_length(self) -> int:
        request = Request(self.url, method="HEAD")
        with urlopen(request, timeout=60) as response:
            return int(response.headers["Content-Length"])

    # -- central directory -------------------------------------------------

    def _read_central_directory(self) -> None:
        """Read the central directory, following the ZIP64 records if needed."""
        tail = self._request(max(0, self.size - 65536), self.size - 1)
        eocd_offset = tail.rfind(b"PK\x05\x06")
        if eocd_offset < 0:
            raise RuntimeError("Could not locate the ZIP end-of-central-directory record")

        entries_total, cd_size, cd_offset = _read_eocd(tail, eocd_offset, self._request, 0)
        central = self._request(cd_offset, cd_offset + cd_size - 1)
        self.entries = _parse_central_directory(central, entries_total)

    # -- member access -----------------------------------------------------

    def read(self, name: str) -> bytes:
        """Return the decompressed content of one archive member."""
        entry = self.entries[name]
        header = self._request(entry.header_offset, entry.header_offset + 29)
        (
            _sig,
            _version,
            _flags,
            _method,
            _mod_time,
            _mod_date,
            _crc,
            _compress_size,
            _file_size,
            name_len,
            extra_len,
        ) = struct.unpack("<IHHHHHIIIHH", header)
        data_start = entry.header_offset + 30 + name_len + extra_len
        raw = self._request(data_start, data_start + entry.compress_size - 1)
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            import zlib

            return zlib.decompress(raw, -zlib.MAX_WBITS)
        return raw

    def names(self) -> Iterable[str]:
        return self.entries.keys()


def _apply_zip64_extra(
    extra: bytes,
    compress_size: int,
    file_size: int,
    header_offset: int,
) -> tuple[int, int, int]:
    """Apply the ZIP64 extended-information extra field where present."""
    position = 0
    while position + 4 <= len(extra):
        field_id, field_size = struct.unpack("<HH", extra[position : position + 4])
        payload = extra[position + 4 : position + 4 + field_size]
        if field_id == 0x0001:
            cursor = 0
            if file_size == 0xFFFFFFFF and cursor + 8 <= len(payload):
                (file_size,) = struct.unpack("<Q", payload[cursor : cursor + 8])
                cursor += 8
            if compress_size == 0xFFFFFFFF and cursor + 8 <= len(payload):
                (compress_size,) = struct.unpack("<Q", payload[cursor : cursor + 8])
                cursor += 8
            if header_offset == 0xFFFFFFFF and cursor + 8 <= len(payload):
                (header_offset,) = struct.unpack("<Q", payload[cursor : cursor + 8])
                cursor += 8
            break
        position += 4 + field_size
    return compress_size, file_size, header_offset


def _read_eocd(
    tail: bytes,
    eocd_offset: int,
    fetch: Fetch,
    base: int,
) -> tuple[int, int, int]:
    """Return ``(entries_total, cd_size, cd_offset)`` from an end-of-central-directory.

    ``fetch(start, end)`` must read absolute byte ranges and ``base`` must be
    the offset of the archive start inside that coordinate system. Archives
    larger than 4 GB store ``0xFFFFFFFF`` placeholders in the classic record;
    the real values then live in the ZIP64 structures, which are resolved here.
    """
    (
        _disk,
        _cd_disk,
        _entries_disk,
        entries_total,
        cd_size,
        cd_offset,
        _comment_len,
    ) = struct.unpack("<HHHHIIH", tail[eocd_offset + 4 : eocd_offset + 22])

    if cd_offset == 0xFFFFFFFF or entries_total == 0xFFFF or cd_size == 0xFFFFFFFF:
        locator_offset = eocd_offset - 20
        if locator_offset < 0 or tail[locator_offset : locator_offset + 4] != b"PK\x06\x07":
            raise RuntimeError("ZIP64 end-of-central-directory locator not found")
        (_disk, zip64_eocd_offset, _disks) = struct.unpack(
            "<IQI", tail[locator_offset + 4 : locator_offset + 20]
        )
        record = fetch(base + zip64_eocd_offset, base + zip64_eocd_offset + 55)
        if record[:4] != b"PK\x06\x06":
            raise RuntimeError("ZIP64 end-of-central-directory record not found")
        (
            _size,
            _version_made,
            _version_needed,
            _disk,
            _cd_disk,
            _entries_disk,
            entries_total,
            cd_size,
            cd_offset,
        ) = struct.unpack("<QHHIIQQQQ", record[4:56])
    return entries_total, cd_size, cd_offset


def _parse_central_directory(central: bytes, entries_total: int) -> dict[str, RemoteEntry]:
    """Parse a ZIP central directory into ``RemoteEntry`` records."""
    entries: dict[str, RemoteEntry] = {}
    position = 0
    for _ in range(entries_total):
        if central[position : position + 4] != b"PK\x01\x02":
            break
        (
            _version_made,
            _version_needed,
            _flags,
            compress_type,
            _mod_time,
            _mod_date,
            _crc,
            compress_size,
            file_size,
            name_len,
            extra_len,
            comment_len,
            _disk_start,
            _internal_attr,
            _external_attr,
            header_offset,
        ) = struct.unpack("<HHHHHHIIIHHHHHII", central[position + 4 : position + 46])
        name = central[position + 46 : position + 46 + name_len].decode("utf-8", "replace")
        extra = central[position + 46 + name_len : position + 46 + name_len + extra_len]

        compress_size, file_size, header_offset = _apply_zip64_extra(
            extra, compress_size, file_size, header_offset
        )
        entries[name] = RemoteEntry(
            name=name,
            header_offset=header_offset,
            compress_size=compress_size,
            compress_type=compress_type,
            file_size=file_size,
        )
        position += 46 + name_len + extra_len + comment_len
    return entries


class NestedArchive:
    """One per-country ZIP inside the outer release archive."""

    def __init__(self, outer: RemoteZip, member_name: str) -> None:
        self.outer = outer
        self.member_name = member_name
        entry = outer.entries[member_name]
        self.size = entry.file_size
        self.data_start = self._data_start(entry)
        self.entries: dict[str, RemoteEntry] = {}
        self._read_central_directory()

    def _data_start(self, entry: RemoteEntry) -> int:
        header = self.outer._request(entry.header_offset, entry.header_offset + 29)
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        return entry.header_offset + 30 + name_len + extra_len

    def _read_central_directory(self) -> None:
        """Read the inner central directory with a single range request."""
        tail = self.outer._request(
            self.data_start + self.size - 65536, self.data_start + self.size - 1
        )
        eocd_offset = tail.rfind(b"PK\x05\x06")
        if eocd_offset < 0:
            raise RuntimeError(f"No end-of-central-directory record in {self.member_name}")

        entries_total, cd_size, cd_offset = _read_eocd(
            tail, eocd_offset, self.outer._request, self.data_start
        )
        central = self.outer._request(
            self.data_start + cd_offset, self.data_start + cd_offset + cd_size - 1
        )
        self.entries = _parse_central_directory(central, entries_total)

    def read(self, name: str) -> bytes:
        """Return the decompressed content of one inner member."""
        entry = self.entries[name]
        base = self.data_start + entry.header_offset
        header = self.outer._request(base, base + 29)
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        data_start = base + 30 + name_len + extra_len
        raw = self.outer._request(data_start, data_start + entry.compress_size - 1)
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            import zlib

            return zlib.decompress(raw, -zlib.MAX_WBITS)
        return raw

    def names(self) -> Iterable[str]:
        return self.entries.keys()


#: Image file extensions present in the release.
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def classify_member(name: str) -> tuple[str, str] | None:
    """Return ``(split, kind)`` for a member of a per-country archive.

    The released layout uses two different depths::

        <Subset>/<split>/images/<name>.jpg
        <Subset>/<split>/annotations/xmls/<name>.xml

    so the split segment sits at a different index for each kind. Directory
    entries (trailing ``/``) and unexpected files return ``None``.
    """
    if name.endswith("/"):
        return None
    parts = name.strip("/").split("/")
    if len(parts) < 4:
        return None
    if parts[-2] == "images" and parts[-1].lower().endswith(IMAGE_SUFFIXES):
        return parts[-3], "images"
    if parts[-2] == "xmls" and parts[-1].endswith(".xml"):
        if len(parts) >= 5 and parts[-3] == "annotations":
            return parts[-4], "xmls"
        return None
    return None


def image_name_for_annotation(xml_name: str) -> str:
    """Map ``.../<split>/annotations/xmls/<id>.xml`` to ``.../<split>/images/<id>.jpg``."""
    if not xml_name.endswith(".xml"):
        raise ValueError(f"Not an annotation path: {xml_name}")
    stem = xml_name[: -len(".xml")]
    if "/annotations/xmls/" not in stem:
        raise ValueError(f"Unexpected annotation layout: {xml_name}")
    return stem.replace("/annotations/xmls/", "/images/") + ".jpg"


def summarise(outer: RemoteZip) -> None:
    """Print the released directory structure as a per-country summary."""
    from collections import Counter

    images: Counter = Counter()
    annotations: Counter = Counter()
    for member_name in outer.names():
        if not member_name.endswith(".zip"):
            continue
        subset = member_name.rsplit("/", 1)[-1].removesuffix(".zip")
        try:
            inner = NestedArchive(outer, member_name)
        except Exception as error:  # pragma: no cover - network/format guard
            print(f"  ! could not open {member_name}: {error}")
            continue
        for name in inner.names():
            classified = classify_member(name)
            if classified is None:
                continue
            split, kind = classified
            if kind == "images":
                images[f"{subset}/{split}"] += 1
            else:
                annotations[f"{subset}/{split}"] += 1

    print(f"Outer archive members: {len(outer.entries)}  size: {outer.size / 1e9:.2f} GB")
    print("| Country / split | Images | XML annotations |")
    print("| --- | ---: | ---: |")
    total_images = total_annotations = 0
    for key in sorted(set(images) | set(annotations)):
        img = images.get(key, 0)
        ann = annotations.get(key, 0)
        print(f"| {key.replace('/', ' / ')} | {img} | {ann} |")
        total_images += img
        total_annotations += ann
    print(f"| **TOTAL** | **{total_images}** | **{total_annotations}** |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/opencode/rdd_samples"))
    parser.add_argument(
        "--per-country",
        type=int,
        default=2,
        help="How many image+annotation pairs to extract per country (default 2).",
    )
    parser.add_argument("--list-only", action="store_true", help="Only print the structure summary.")
    parser.add_argument("--max-list", type=int, default=40, help="How many member names to print.")
    parser.add_argument(
        "--subset",
        action="append",
        default=None,
        help="Limit extraction to one sub-dataset (repeatable).",
    )
    args = parser.parse_args()

    outer = RemoteZip()
    if args.list_only:
        print("Outer members:")
        for index, name in enumerate(sorted(outer.names())):
            if index >= args.max_list:
                print("  ...")
                break
            print(f"  {name}")
        return 0

    summarise(outer)

    wanted = tuple(args.subset) if args.subset else SUBSET_ARCHIVES
    args.out.mkdir(parents=True, exist_ok=True)

    extracted = 0
    for subset in wanted:
        member_name = f"RDD2022/{subset}.zip"
        if member_name not in outer.entries:
            print(f"  ! {member_name} is not in the release")
            continue
        inner = NestedArchive(outer, member_name)

        xml_names = sorted(
            name
            for name in inner.names()
            if (classified := classify_member(name)) is not None and classified[1] == "xmls"
        )
        for xml_name in xml_names[: args.per_country]:
            try:
                image_name = image_name_for_annotation(xml_name)
            except ValueError as error:
                print(f"  ! {error}")
                continue
            if image_name not in inner.entries:
                print(f"  ! no image for {xml_name}")
                continue
            for member in (xml_name, image_name):
                target = args.out / subset / member.strip("/").split("/", 1)[1]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(inner.read(member))
                print(f"  wrote {target} ({target.stat().st_size} bytes)")
            extracted += 1
    print(f"Extracted {extracted} image/annotation pairs to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
