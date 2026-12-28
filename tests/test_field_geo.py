"""Tests for `paveguard.field.geo` — GPS validation, sources, timestamps."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.field.geo import (  # noqa: E402
    GPS_SOURCE_DEVICE,
    GPS_SOURCE_MANUAL,
    GeoError,
    parse_observed_at,
    validate_location,
)


# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------


def test_valid_manual_location() -> None:
    loc = validate_location("38.2494", "-122.0100", GPS_SOURCE_MANUAL)
    assert loc is not None
    assert loc.latitude == pytest.approx(38.2494)
    assert loc.longitude == pytest.approx(-122.0100)
    assert loc.source == "manual"


def test_valid_device_location_accepts_floats() -> None:
    loc = validate_location(38.2, -122.0, "DEVICE")
    assert loc is not None and loc.source == "device"


def test_blank_location_returns_none_not_a_value() -> None:
    """Missing GPS must stay missing — never a default position."""
    assert validate_location("", "", GPS_SOURCE_MANUAL) is None
    assert validate_location(None, None, GPS_SOURCE_MANUAL) is None
    assert validate_location("   ", None) is None


def test_partial_location_is_rejected() -> None:
    with pytest.raises(GeoError, match="together"):
        validate_location("38.2", "", GPS_SOURCE_MANUAL)
    with pytest.raises(GeoError, match="together"):
        validate_location(None, "-122.0", GPS_SOURCE_MANUAL)


@pytest.mark.parametrize(
    ("lat", "lon", "match"),
    [
        ("91", "0", "Latitude"),
        ("-90.5", "0", "Latitude"),
        ("0", "181", "Longitude"),
        ("0", "-180.5", "Longitude"),
    ],
)
def test_out_of_range_is_rejected(lat: str, lon: str, match: str) -> None:
    with pytest.raises(GeoError, match=match):
        validate_location(lat, lon, GPS_SOURCE_MANUAL)


@pytest.mark.parametrize("bad", ["north", "38,2", "1e400", "NaN", "inf", True])
def test_non_numeric_input_is_rejected(bad: object) -> None:
    with pytest.raises(GeoError):
        validate_location(bad, "0", GPS_SOURCE_MANUAL)


def test_boundary_coordinates_are_accepted() -> None:
    loc = validate_location(90, -180)
    assert loc is not None and (loc.latitude, loc.longitude) == (90.0, -180.0)


def test_unknown_gps_source_is_rejected() -> None:
    with pytest.raises(GeoError, match="source"):
        validate_location(1, 2, "satellite")


def test_no_invention_property() -> None:
    """The API exposes no path that returns coordinates without input."""
    assert validate_location(None, None) is None


# ---------------------------------------------------------------------------
# Timestamps
# ---------------------------------------------------------------------------


def test_timestamp_iso_with_seconds() -> None:
    assert parse_observed_at("2026-12-28T09:15:00") == "2026-12-28T09:15:00"


def test_timestamp_space_separator_and_date_only() -> None:
    assert parse_observed_at("2026-12-28 09:15") == "2026-12-28T09:15:00"
    assert parse_observed_at("2026-12-28") == "2026-12-28T00:00:00"


def test_timestamp_z_suffix_tolerated() -> None:
    assert parse_observed_at("2026-12-28T09:15:00Z") == "2026-12-28T09:15:00"


def test_blank_timestamp_rejected() -> None:
    with pytest.raises(GeoError, match="required"):
        parse_observed_at("")


def test_garbage_timestamp_rejected() -> None:
    with pytest.raises(GeoError, match="Timestamp"):
        parse_observed_at("yesterday afternoon")


def test_pre_2000_timestamp_rejected() -> None:
    with pytest.raises(GeoError, match="2000"):
        parse_observed_at("1999-05-01")


def test_far_future_timestamp_rejected() -> None:
    now = datetime(2026, 12, 28, 12, 0, 0)
    with pytest.raises(GeoError, match="future"):
        parse_observed_at("2027-06-01T10:00:00", now=now)


def test_slight_future_within_tolerance_accepted() -> None:
    now = datetime(2026, 12, 28, 12, 0, 0)
    soon = (now + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S")
    assert parse_observed_at(soon, now=now) == soon
