"""CSV and GeoJSON export for saved PaveGuard observations.

Both builders operate only on rows that came from the store — nothing
is synthesised. Observations without coordinates are exported to CSV
normally and appear in GeoJSON with ``geometry: null`` plus
``"has_location": false`` so downstream tooling can filter honestly
rather than receiving a fabricated point.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Iterable, Sequence

CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "observed_at",
    "created_at",
    "latitude",
    "longitude",
    "gps_source",
    "gps_accuracy_m",
    "predicted_classes",
    "class_probabilities",
    "thresholds",
    "model_version",
    "inference_ms",
    "verification_status",
    "notes",
    "image_ref",
    "image_sha256",
)

GEOJSON_CLASS_COLORS: dict[str, str] = {
    "D00": "#a88965",
    "D10": "#253c35",
    "D20": "#8c5a2f",
    "D40": "#7a2e2e",
}


def _cell(row: dict[str, Any], key: str) -> Any:
    value = row.get(key)
    if value is None:
        return ""
    if key in ("predicted_classes",):
        return " ".join(value) if isinstance(value, list) else str(value)
    if key in ("probabilities", "thresholds"):
        if isinstance(value, dict):
            return " ".join(f"{k}={value[k]:.4f}" for k in sorted(value))
        return str(value)
    return value


def rows_to_csv(rows: Iterable[dict[str, Any]]) -> str:
    """Render observations as CSV text (RFC-4180 via csv module)."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        writer.writerow(
            [
                _cell(row, "probabilities") if col == "class_probabilities"
                else _cell(row, col)
                for col in CSV_COLUMNS
            ]
        )
    return buffer.getvalue()


def _feature(row: dict[str, Any]) -> dict[str, Any]:
    latitude = row.get("latitude")
    longitude = row.get("longitude")
    has_location = latitude is not None and longitude is not None
    predicted = row.get("predicted_classes") or []
    primary = predicted[0] if predicted else "none"
    properties: dict[str, Any] = {
        "id": row.get("id"),
        "observed_at": row.get("observed_at"),
        "created_at": row.get("created_at"),
        "predicted_classes": list(predicted),
        "probabilities": row.get("probabilities"),
        "thresholds": row.get("thresholds"),
        "model_version": row.get("model_version"),
        "gps_source": row.get("gps_source"),
        "gps_accuracy_m": row.get("gps_accuracy_m"),
        "verification_status": row.get("verification_status"),
        "notes": row.get("notes"),
        "image_ref": row.get("image_ref"),
        "has_location": has_location,
        "primary_class": primary,
        "marker_color": GEOJSON_CLASS_COLORS.get(primary, "#565f5a"),
    }
    geometry = (
        {
            "type": "Point",
            "coordinates": [float(longitude), float(latitude)],  # lon, lat
        }
        if has_location
        else None
    )
    return {"type": "Feature", "geometry": geometry, "properties": properties}


def rows_to_geojson(rows: Iterable[dict[str, Any]]) -> str:
    """Render observations as a GeoJSON FeatureCollection string."""
    features = [_feature(row) for row in rows]
    collection = {
        "type": "FeatureCollection",
        "features": features,
    }
    return json.dumps(collection, ensure_ascii=False, indent=2)


def geojson_stats(payload: str) -> dict[str, int]:
    """Small helper for tests/UI: count located vs unlocated features."""
    data = json.loads(payload)
    features: Sequence[dict[str, Any]] = data.get("features", [])
    located = sum(1 for f in features if f.get("geometry") is not None)
    return {
        "total": len(features),
        "located": located,
        "unlocated": len(features) - located,
    }
