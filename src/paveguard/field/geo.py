"""GPS, timestamp and source handling for PaveGuard field observations.

Hard rules (see ``reports/product-mvp/known-limitations.md``):

* A position is only ever taken from an explicit input — this module
  never fabricates, guesses or interpolates coordinates.
* Latitude and longitude must be supplied together or not at all.
* Ranges are validated (latitude −90..90, longitude −180..180).
* The GPS source is recorded as ``manual`` (typed by the operator) or
  ``device`` (browser geolocation); it is never inferred.
* Observed timestamps are validated and normalised to a sortable
  ``YYYY-MM-DDTHH:MM:SS`` string; implausible values are rejected with
  a clear message rather than silently corrected.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

GPS_SOURCE_MANUAL = "manual"
GPS_SOURCE_DEVICE = "device"
GPS_SOURCES = (GPS_SOURCE_MANUAL, GPS_SOURCE_DEVICE)

#: Earliest plausible observation date (RDD2022-era field photography).
_MIN_DATE = datetime(2000, 1, 1)
#: Tolerance for clock skew / time-zone confusion when validating "now".
_MAX_FUTURE = timedelta(hours=24)

_ACCEPTED_INPUT_FORMATS = (
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
)


class GeoError(ValueError):
    """Raised for invalid, partial or implausible geolocation input."""


@dataclass(frozen=True)
class Location:
    """A validated observation position and how it was obtained."""

    latitude: float
    longitude: float
    source: str  # GPS_SOURCE_MANUAL | GPS_SOURCE_DEVICE


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _to_float(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise GeoError(f"{label} must be a number, not a boolean.")
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        raise GeoError(
            f"{label} must be a number (received {value!r})."
        ) from None
    if number != number or number in (float("inf"), float("-inf")):
        raise GeoError(f"{label} must be a finite number.")
    return number


def validate_location(
    latitude: Any,
    longitude: Any,
    source: Any = GPS_SOURCE_MANUAL,
) -> Location | None:
    """Validate an operator-supplied or device-supplied position.

    Returns ``None`` when *both* fields are blank (missing GPS is a
    legitimate state — the observation is simply saved without a
    position). Raises :class:`GeoError` for partial or out-of-range
    input. Never invents a value.
    """
    lat_blank, lon_blank = _is_blank(latitude), _is_blank(longitude)
    if lat_blank and lon_blank:
        return None
    if lat_blank or lon_blank:
        raise GeoError(
            "Latitude and longitude must be entered together "
            "(both fields are required for a location)."
        )

    lat = _to_float(latitude, "Latitude")
    lon = _to_float(longitude, "Longitude")
    if not -90.0 <= lat <= 90.0:
        raise GeoError(
            f"Latitude must be between -90 and 90 (received {lat:g})."
        )
    if not -180.0 <= lon <= 180.0:
        raise GeoError(
            f"Longitude must be between -180 and 180 (received {lon:g})."
        )

    if not isinstance(source, str) or source.strip().lower() not in GPS_SOURCES:
        raise GeoError(
            f"GPS source must be one of {', '.join(GPS_SOURCES)} "
            f"(received {source!r})."
        )
    return Location(latitude=lat, longitude=lon, source=source.strip().lower())


def parse_observed_at(raw: Any, now: datetime | None = None) -> str:
    """Parse and validate the observation timestamp.

    Accepts ISO-like strings (``YYYY-MM-DD[ T]HH:MM[:SS]``) or a bare
    date. Returns a normalised, lexicographically sortable
    ``YYYY-MM-DDTHH:MM:SS`` string. Raises :class:`GeoError` for
    unparseable or implausible (pre-2000, >24 h future) values.
    """
    if now is None:
        now = datetime.now()
    if _is_blank(raw):
        raise GeoError(
            "Observation timestamp is required "
            "(use the date and time the image was captured)."
        )
    text = str(raw).strip()
    # Tolerate a trailing "Z" (UTC marker) from browser/JS timestamps.
    if text.endswith("Z"):
        text = text[:-1]
    parsed: datetime | None = None
    for fmt in _ACCEPTED_INPUT_FORMATS:
        try:
            parsed = datetime.strptime(text, fmt)
            break
        except ValueError:
            continue
    if parsed is None:
        raise GeoError(
            "Timestamp must look like 2026-12-28 14:30 "
            f"(received {text!r})."
        )
    if parsed < _MIN_DATE:
        raise GeoError(
            f"Timestamp {parsed:%Y-%m-%d} is before 2000 — "
            "check the date."
        )
    if parsed > now + _MAX_FUTURE:
        raise GeoError(
            "Timestamp is more than 24 hours in the future — "
            "check the date and time."
        )
    return parsed.strftime("%Y-%m-%dT%H:%M:%S")
