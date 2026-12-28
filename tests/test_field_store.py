"""Tests for `paveguard.field.store` — SQLite persistence and image files."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.field.store import (  # noqa: E402
    DEFAULT_DB_PATH,
    ObservationStore,
    default_db_path,
)

PROBS = {"D00": 0.91, "D10": 0.12, "D20": 0.44, "D40": 0.05}
THRESHOLDS = {"D00": 0.50, "D10": 0.30, "D20": 0.20, "D40": 0.25}


@pytest.fixture()
def store(tmp_path: Path) -> ObservationStore:
    return ObservationStore(db_path=tmp_path / "obs.db")


def _add(store: ObservationStore, **overrides: object) -> int:
    payload: dict[str, object] = dict(
        image_ref="data/paveguard/images/abc.jpg",
        image_sha256="a" * 64,
        predicted_classes=["D00", "D20"],
        probabilities=PROBS,
        thresholds=THRESHOLDS,
        model_version="baseline-v1",
        observed_at="2026-12-28T09:00:00",
        inference_ms=42.5,
    )
    payload.update(overrides)
    result = store.add(**payload)  # type: ignore[arg-type]
    return result.observation_id


# ---------------------------------------------------------------------------
# Insert / read / update
# ---------------------------------------------------------------------------


def test_insert_then_read_roundtrip(store: ObservationStore) -> None:
    obs_id = _add(store, latitude=38.2494, longitude=-122.01,
                  gps_source="manual", notes="Main St pothole")
    row = store.get(obs_id)
    assert row is not None
    assert row["id"] == obs_id
    assert row["predicted_classes"] == ["D00", "D20"]
    assert row["probabilities"]["D00"] == pytest.approx(0.91)
    assert row["thresholds"]["D20"] == pytest.approx(0.20)
    assert row["latitude"] == pytest.approx(38.2494)
    assert row["longitude"] == pytest.approx(-122.01)
    assert row["gps_source"] == "manual"
    assert row["notes"] == "Main St pothole"
    assert row["verification_status"] == "unverified"
    assert row["model_version"] == "baseline-v1"


def test_missing_coordinates_stored_as_null(store: ObservationStore) -> None:
    obs_id = _add(store)
    row = store.get(obs_id)
    assert row is not None
    assert row["latitude"] is None and row["longitude"] is None
    assert row["gps_source"] is None


def test_persistence_across_instances(store: ObservationStore) -> None:
    """Observations survive an application restart (new connection)."""
    obs_id = _add(store, latitude=10.5, longitude=20.5, gps_source="device")
    reopened = ObservationStore(db_path=store.db_path)
    assert reopened.count() == 1
    assert reopened.get(obs_id)["latitude"] == pytest.approx(10.5)


def test_update_verification_status(store: ObservationStore) -> None:
    obs_id = _add(store)
    assert store.set_verification(obs_id, "reviewed") is True
    assert store.get(obs_id)["verification_status"] == "reviewed"
    assert store.set_verification(999_999, "reviewed") is False


def test_invalid_verification_status_rejected(store: ObservationStore) -> None:
    obs_id = _add(store)
    with pytest.raises(ValueError, match="verification_status"):
        store.set_verification(obs_id, "looks fine")


def test_location_without_source_rejected(store: ObservationStore) -> None:
    with pytest.raises(ValueError, match="gps_source"):
        _add(store, latitude=1.0, longitude=2.0)


def test_half_location_rejected_by_store(store: ObservationStore) -> None:
    with pytest.raises(ValueError, match="together"):
        _add(store, latitude=1.0, longitude=None)


def test_missing_required_fields_rejected(store: ObservationStore) -> None:
    with pytest.raises(ValueError, match="image_ref"):
        store.add(
            image_ref="",
            image_sha256="b" * 64,
            predicted_classes=[],
            probabilities=PROBS,
            thresholds=THRESHOLDS,
            model_version="v",
            observed_at="2026-12-28T09:00:00",
        )


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


@pytest.fixture()
def populated(store: ObservationStore) -> ObservationStore:
    _add(store, image_sha256="1" * 64, predicted_classes=["D00"],
         observed_at="2026-12-20T08:00:00",
         latitude=38.2, longitude=-122.0, gps_source="manual")
    _add(store, image_sha256="2" * 64, predicted_classes=["D40"],
         observed_at="2026-12-25T09:30:00",
         latitude=38.3, longitude=-122.1, gps_source="device")
    _add(store, image_sha256="3" * 64, predicted_classes=[],
         observed_at="2026-12-27T10:00:00")  # no flag, no location
    _add(store, image_sha256="4" * 64, predicted_classes=["D00", "D20"],
         observed_at="2026-12-28T11:00:00",
         latitude=-33.9, longitude=151.2, gps_source="manual")
    return store


def test_list_newest_first(populated: ObservationStore) -> None:
    rows = populated.list()
    assert len(rows) == 4
    assert [r["id"] for r in rows] == sorted(
        (r["id"] for r in rows), reverse=True
    )
    assert rows[0]["observed_at"] == "2026-12-28T11:00:00"


def test_filter_by_category(populated: ObservationStore) -> None:
    assert len(populated.list(category="D00")) == 2
    assert len(populated.list(category="D40")) == 1
    assert len(populated.list(category="D10")) == 0
    assert len(populated.list(category="none")) == 1
    # multi-label row appears for each of its classes
    d20 = populated.list(category="D20")
    assert len(d20) == 1 and d20[0]["predicted_classes"] == ["D00", "D20"]


def test_filter_by_date_range(populated: ObservationStore) -> None:
    rows = populated.list(date_from="2026-12-24", date_to="2026-12-27")
    assert [r["observed_at"][:10] for r in rows] == [
        "2026-12-27", "2026-12-25"
    ]
    assert len(populated.list(date_from="2026-12-29")) == 0


def test_filter_by_location_presence(populated: ObservationStore) -> None:
    assert len(populated.list(location="with")) == 3
    assert len(populated.list(location="without")) == 1


def test_combined_filters(populated: ObservationStore) -> None:
    rows = populated.list(category="D00", location="with",
                          date_from="2026-12-21")
    assert len(rows) == 1
    assert rows[0]["observed_at"].startswith("2026-12-28")


def test_unknown_category_filter_raises(populated: ObservationStore) -> None:
    with pytest.raises(ValueError, match="Unknown category"):
        populated.list(category="D99'; DROP TABLE observations;--")


def test_sql_injection_attempt_is_not_executed(store: ObservationStore) -> None:
    _add(store, image_sha256="9" * 64, observed_at="2026-12-28T12:00:00")
    with pytest.raises(ValueError):
        store.list(category="x' OR '1'='1")
    # table still intact
    assert store.count() == 1


# ---------------------------------------------------------------------------
# Duplicate suppression
# ---------------------------------------------------------------------------


def test_exact_duplicate_suppressed_within_window(
    store: ObservationStore,
) -> None:
    first = store.add(
        image_ref="data/paveguard/images/x.jpg",
        image_sha256="c" * 64,
        predicted_classes=["D10"],
        probabilities=PROBS,
        thresholds=THRESHOLDS,
        model_version="baseline-v1",
        observed_at="2026-12-28T09:00:00",
    )
    second = store.add(
        image_ref="data/paveguard/images/x.jpg",
        image_sha256="c" * 64,
        predicted_classes=["D10"],
        probabilities=PROBS,
        thresholds=THRESHOLDS,
        model_version="baseline-v1",
        observed_at="2026-12-28T09:05:00",
    )
    assert second.is_duplicate
    assert second.duplicate_of == first.observation_id
    assert second.observation_id == first.observation_id
    assert store.count() == 1


def test_duplicate_override_creates_new_row(store: ObservationStore) -> None:
    payload = dict(
        image_ref="data/paveguard/images/x.jpg",
        image_sha256="d" * 64,
        predicted_classes=["D10"],
        probabilities=PROBS,
        thresholds=THRESHOLDS,
        model_version="baseline-v1",
        observed_at="2026-12-28T09:00:00",
    )
    first = store.add(**payload)
    second = store.add(**payload, allow_duplicate=True)
    assert not second.is_duplicate
    assert second.observation_id != first.observation_id
    assert store.count() == 2


def test_different_image_same_second_is_not_duplicate(
    store: ObservationStore,
) -> None:
    base = dict(
        predicted_classes=["D10"],
        probabilities=PROBS,
        thresholds=THRESHOLDS,
        model_version="baseline-v1",
        observed_at="2026-12-28T09:00:00",
    )
    a = store.add(image_ref="a.jpg", image_sha256="e" * 64, **base)
    b = store.add(image_ref="b.jpg", image_sha256="f" * 64, **base)
    assert a.observation_id != b.observation_id
    assert store.count() == 2


# ---------------------------------------------------------------------------
# Image file storage
# ---------------------------------------------------------------------------


def test_save_image_is_content_addressed(tmp_path: Path) -> None:
    store = ObservationStore(db_path=tmp_path / "db.sqlite")
    payload = b"\xff\xd8\xff fake-jpeg-bytes"
    ref1, sha1 = store.save_image(payload, "photo.JPG")
    ref2, sha2 = store.save_image(payload, "renamed.png")
    assert sha1 == sha2
    assert ref1 == ref2, "identical bytes must not duplicate files"
    path = ObservationStore.resolve_image_ref(ref1)
    assert path.is_file() and path.read_bytes() == payload
    assert path.suffix == ".jpg"  # extension comes from first safe store


def test_save_image_rejects_empty_and_oversized(tmp_path: Path) -> None:
    store = ObservationStore(db_path=tmp_path / "db.sqlite")
    with pytest.raises(ValueError, match="empty"):
        store.save_image(b"", "x.jpg")
    with pytest.raises(ValueError, match="25 MB"):
        store.save_image(b"x" * (26 * 1024 * 1024), "x.jpg")


def test_save_image_outside_repo_gets_absolute_ref(tmp_path: Path) -> None:
    store = ObservationStore(db_path=tmp_path / "db.sqlite",
                             images_dir=tmp_path / "imgs")
    ref, _ = store.save_image(b"abc123", "a.jpg")
    assert Path(ref).is_absolute()


def test_default_db_path_env_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PAVEGUARD_DB", str(tmp_path / "custom.db"))
    assert default_db_path() == tmp_path / "custom.db"
    monkeypatch.delenv("PAVEGUARD_DB")
    assert default_db_path() == DEFAULT_DB_PATH
    assert os.environ.get("PAVEGUARD_DB") is None
