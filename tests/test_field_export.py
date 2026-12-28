"""Tests for `paveguard.field.export` — CSV and GeoJSON output."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.field.export import (  # noqa: E402
    CSV_COLUMNS,
    geojson_stats,
    rows_to_csv,
    rows_to_geojson,
)

LOCATED = {
    "id": 1,
    "observed_at": "2026-12-28T09:00:00",
    "created_at": "2026-12-28T09:01:00",
    "latitude": 38.2494,
    "longitude": -122.01,
    "gps_source": "manual",
    "gps_accuracy_m": None,
    "predicted_classes": ["D00", "D20"],
    "probabilities": {"D00": 0.91, "D10": 0.12, "D20": 0.44, "D40": 0.05},
    "thresholds": {"D00": 0.5, "D10": 0.3, "D20": 0.2, "D40": 0.25},
    "model_version": "baseline-v1",
    "inference_ms": 42.5,
    "verification_status": "unverified",
    "notes": "Main St, comma, inside note",
    "image_ref": "data/paveguard/images/x.jpg",
    "image_sha256": "a" * 64,
}

UNLOCATED = dict(LOCATED, id=2, latitude=None, longitude=None,
                 gps_source=None, predicted_classes=[],
                 notes="", observed_at="2026-12-27T08:00:00")


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def test_csv_header_is_stable() -> None:
    text = rows_to_csv([])
    assert text.strip().split(",") == list(CSV_COLUMNS)


def test_csv_rows_contain_real_values_and_quoting() -> None:
    text = rows_to_csv([LOCATED, UNLOCATED])
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 2
    first = rows[0]
    assert first["id"] == "1"
    assert first["latitude"] == "38.2494"
    assert first["longitude"] == "-122.01"
    assert first["predicted_classes"] == "D00 D20"
    assert "D00=0.9100" in first["class_probabilities"]
    assert "Main St, comma, inside note" == first["notes"]
    assert rows[1]["latitude"] == "", "missing GPS stays empty, not 0"


def test_csv_no_location_row_is_honest() -> None:
    rows = list(csv.DictReader(io.StringIO(rows_to_csv([UNLOCATED]))))
    assert rows[0]["latitude"] == "" and rows[0]["longitude"] == ""
    assert rows[0]["gps_source"] == ""


# ---------------------------------------------------------------------------
# GeoJSON
# ---------------------------------------------------------------------------


def test_geojson_feature_collection_structure() -> None:
    data = json.loads(rows_to_geojson([LOCATED, UNLOCATED]))
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) == 2


def test_geojson_coordinates_are_lon_lat_order() -> None:
    data = json.loads(rows_to_geojson([LOCATED]))
    feature = data["features"][0]
    assert feature["geometry"]["type"] == "Point"
    lon, lat = feature["geometry"]["coordinates"]
    assert lon == -122.01 and lat == 38.2494, "GeoJSON requires [lon, lat]"


def test_geojson_unlocated_feature_has_null_geometry() -> None:
    data = json.loads(rows_to_geojson([UNLOCATED]))
    feature = data["features"][0]
    assert feature["geometry"] is None
    assert feature["properties"]["has_location"] is False
    assert feature["properties"]["predicted_classes"] == []


def test_geojson_properties_carry_evidence() -> None:
    props = json.loads(rows_to_geojson([LOCATED]))["features"][0]["properties"]
    assert props["id"] == 1
    assert props["observed_at"] == "2026-12-28T09:00:00"
    assert props["probabilities"]["D00"] == 0.91
    assert props["thresholds"]["D20"] == 0.2
    assert props["model_version"] == "baseline-v1"
    assert props["gps_source"] == "manual"
    assert props["image_ref"] == "data/paveguard/images/x.jpg"
    assert props["primary_class"] == "D00"
    assert props["marker_color"].startswith("#")


def test_geojson_stats_counts_located_vs_not() -> None:
    stats = geojson_stats(rows_to_geojson([LOCATED, UNLOCATED]))
    assert stats == {"total": 2, "located": 1, "unlocated": 1}


def test_empty_export_is_valid() -> None:
    assert json.loads(rows_to_geojson([]))["features"] == []
    assert rows_to_csv([]).startswith("id,observed_at")
