"""PaveGuard field layer: geolocation, persistent observations, export.

This package contains all new MVP functionality that is independent of
the frozen Baseline V1 classifier (``paveguard.classification``):

* ``geo``     — coordinate/timestamp validation and GPS source rules
* ``store``   — local SQLite observation store + safe image storage
* ``export``  — CSV and GeoJSON builders for saved observations

Nothing here modifies the model, thresholds or preprocessing.
"""

from __future__ import annotations

from paveguard.field.export import rows_to_csv, rows_to_geojson
from paveguard.field.geo import (
    GPS_SOURCE_DEVICE,
    GPS_SOURCE_MANUAL,
    GeoError,
    Location,
    parse_observed_at,
    validate_location,
)
from paveguard.field.store import (
    AddResult,
    ObservationStore,
    VerificationStatus,
    default_db_path,
)

__all__ = [
    "AddResult",
    "GeoError",
    "GPS_SOURCE_DEVICE",
    "GPS_SOURCE_MANUAL",
    "Location",
    "ObservationStore",
    "VerificationStatus",
    "default_db_path",
    "parse_observed_at",
    "rows_to_csv",
    "rows_to_geojson",
    "validate_location",
]
