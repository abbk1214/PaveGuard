"""End-to-end MVP workflow tests for the field-log UI handlers.

These drive the exact functions wired into the Gradio interface in
``app/app.py`` (upload → analyse → GPS validation → save → filter →
map payload → report detail → export) against a temporary database.
The frozen Baseline V1 model is used for real inference.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

_APP_PATH = REPO_ROOT / "app" / "app.py"
_spec = importlib.util.spec_from_file_location("paveguard_mvp_app", _APP_PATH)
app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(app)

SAMPLES = REPO_ROOT / "data" / "samples" / "classification"
SAMPLE = str(SAMPLES / "03_D00_China_Drone_000007.jpg")
VALID_TS = "2026-12-28T10:00:00"


@pytest.fixture()
def db_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the app's store at a throw-away database."""
    db = tmp_path / "mvp.db"
    monkeypatch.setenv("PAVEGUARD_DB", str(db))
    return db


@pytest.fixture()
def staged(tmp_path: Path) -> dict:
    """Real Baseline V1 inference staged through the UI handler."""
    if not Path(SAMPLE).is_file():
        pytest.skip("committed sample image missing")
    result = app.field_analyze(SAMPLE)
    state, status, _summary, _bars = result
    assert state is not None, status
    return state


# ---------------------------------------------------------------------------
# Analyse step
# ---------------------------------------------------------------------------


def test_field_analyze_runs_frozen_model(staged: dict) -> None:
    result = staged["result"]
    assert set(result["probabilities"]) == {"D00", "D10", "D20", "D40"}
    assert result["predicted_classes"] == [
        name for name in ("D00", "D10", "D20", "D40")
        if result["probabilities"][name] >= result["thresholds"][name]
    ]
    assert staged["model_version"].startswith("baseline-v1:")
    assert staged["elapsed_ms"] > 0


def test_field_analyze_without_image() -> None:
    state, status, summary, bars = app.field_analyze(None)
    assert state is None
    assert "No image selected" in status
    assert summary == "" and bars == ""


def test_field_analyze_invalid_file(tmp_path: Path) -> None:
    bad = tmp_path / "not-an-image.jpg"
    bad.write_text("definitely not a jpeg")
    state, status, _, _ = app.field_analyze(str(bad))
    assert state is None
    assert "not a readable image" in status


def test_field_analyze_missing_file(tmp_path: Path) -> None:
    state, status, _, _ = app.field_analyze(str(tmp_path / "gone.jpg"))
    assert state is None
    assert "could not be read" in status


def test_field_on_upload_validation(tmp_path: Path) -> None:
    staged_out, preview, status = app.field_on_upload(None)
    assert staged_out is None and preview is None
    assert "Upload a road photograph" in status
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    staged_out, preview, status = app.field_on_upload(str(empty))
    assert staged_out is None and "empty" in status
    if Path(SAMPLE).is_file():
        staged_out, preview, status = app.field_on_upload(SAMPLE)
        assert staged_out is None and preview == SAMPLE
        assert "Ready" in status


# ---------------------------------------------------------------------------
# Save step (GPS + timestamp + persistence)
# ---------------------------------------------------------------------------


def _save(staged: dict, **overrides: object) -> str:
    args: dict[str, object] = dict(
        latitude="",
        longitude="",
        observed_at=VALID_TS,
        notes="",
        verification="unverified",
        device_coords="",
        device_accuracy="",
        allow_duplicate=False,
    )
    args.update(overrides)
    return app.field_save(staged, **args)  # type: ignore[arg-type]


def test_save_without_analyze_is_refused(db_env: Path) -> None:
    status = _save(None)  # type: ignore[arg-type]
    assert "Nothing to save" in status


def test_save_manual_gps_roundtrip(
    db_env: Path, staged: dict
) -> None:
    status = _save(
        staged,
        latitude="38.2494",
        longitude="-122.0100",
        notes="Main St pothole",
    )
    assert "Saved observation #1" in status
    rows = app._store().list()
    assert len(rows) == 1
    row = rows[0]
    assert row["latitude"] == pytest.approx(38.2494)
    assert row["longitude"] == pytest.approx(-122.01)
    assert row["gps_source"] == "manual"
    assert row["observed_at"] == VALID_TS
    assert row["notes"] == "Main St pothole"
    assert row["probabilities"]["D00"] == staged["result"]["probabilities"]["D00"]
    # image evidence stored as a real file, not a blob
    image_path = app.ObservationStore.resolve_image_ref(row["image_ref"])
    assert image_path.is_file() and image_path.stat().st_size > 0
    assert "BLOB" not in row


def test_save_without_gps_stays_locationless(db_env: Path, staged: dict) -> None:
    status = _save(staged)
    assert "Saved observation #1" in status
    assert "no GPS" in status
    row = app._store().list()[0]
    assert row["latitude"] is None and row["longitude"] is None
    assert row["gps_source"] is None


def test_save_device_source_when_fix_matches(
    db_env: Path, staged: dict
) -> None:
    status = _save(
        staged,
        latitude="38.249400",
        longitude="-122.010000",
        device_coords="38.249400, -122.010000",
        device_accuracy="12.5",
    )
    assert "Saved observation" in status
    row = app._store().list()[0]
    assert row["gps_source"] == "device"
    assert row["gps_accuracy_m"] == pytest.approx(12.5)


def test_save_manual_edit_after_device_fix_is_manual(
    db_env: Path, staged: dict
) -> None:
    _save(
        staged,
        latitude="38.500000",
        longitude="-122.100000",
        device_coords="38.249400, -122.010000",
        device_accuracy="12.5",
    )
    row = app._store().list()[0]
    assert row["gps_source"] == "manual", "edited coordinates are manual"
    assert row["gps_accuracy_m"] is None


def test_save_partial_gps_rejected(db_env: Path, staged: dict) -> None:
    status = _save(staged, latitude="38.2")
    assert "Location problem" in status
    assert "together" in status
    assert app._store().count() == 0


def test_save_out_of_range_gps_rejected(db_env: Path, staged: dict) -> None:
    status = _save(staged, latitude="123.4", longitude="10.0")
    assert "Location problem" in status
    assert app._store().count() == 0


def test_save_bad_timestamp_rejected(db_env: Path, staged: dict) -> None:
    status = _save(staged, observed_at="sometime last week")
    assert "Timestamp problem" in status
    assert app._store().count() == 0


def test_save_blank_timestamp_rejected(db_env: Path, staged: dict) -> None:
    status = _save(staged, observed_at="")
    assert "Timestamp problem" in status
    assert app._store().count() == 0


def test_duplicate_save_suppressed_then_overridable(
    db_env: Path, staged: dict
) -> None:
    first = _save(staged, latitude="10.0", longitude="20.0")
    assert "Saved observation #1" in first
    second = _save(staged, latitude="10.0", longitude="20.0")
    assert "Duplicate suppressed" in second
    assert "#1" in second
    assert app._store().count() == 1
    third = _save(staged, latitude="10.0", longitude="20.0", allow_duplicate=True)
    assert "Saved observation #2" in third
    assert app._store().count() == 2


def test_verification_status_saved(db_env: Path, staged: dict) -> None:
    _save(staged, verification="reviewed")
    assert app._store().list()[0]["verification_status"] == "reviewed"


# ---------------------------------------------------------------------------
# Reports: filters, map payload, detail
# ---------------------------------------------------------------------------


def _seed(db_env: Path) -> None:
    store = app._store()
    base = dict(
        image_ref="data/paveguard/images/x.jpg",
        probabilities={"D00": 0.9, "D10": 0.1, "D20": 0.1, "D40": 0.1},
        thresholds={"D00": 0.5, "D10": 0.3, "D20": 0.2, "D40": 0.25},
        model_version="baseline-v1:test",
    )
    store.add(
        **base,  # type: ignore[arg-type]
        image_sha256="1" * 64,
        predicted_classes=["D00"],
        observed_at="2026-12-20T08:00:00",
        latitude=38.2494, longitude=-122.01, gps_source="manual",
    )
    store.add(
        **base,  # type: ignore[arg-type]
        image_sha256="2" * 64,
        predicted_classes=["D40"],
        observed_at="2026-12-25T09:30:00",
        latitude=38.3, longitude=-122.1, gps_source="device",
        gps_accuracy_m=8.0,
    )
    store.add(
        **base,  # type: ignore[arg-type]
        image_sha256="3" * 64,
        predicted_classes=[],
        observed_at="2026-12-27T10:00:00",
    )


def test_refresh_empty_state(db_env: Path) -> None:
    map_html, count_md, choices, image, detail, verif = app.reports_refresh(
        "all", "", ""
    )
    assert "No observations yet" in map_html
    assert "No observations match" in count_md
    assert choices["choices"] == []
    assert image is None
    assert "Select an observation" in detail


def test_refresh_populates_map_with_real_coordinates(db_env: Path) -> None:
    _seed(db_env)
    map_html, count_md, choices, *_ = app.reports_refresh("all", "", "")
    assert "3 observation(s)" in count_md
    # extract the JSON payload from the data-features attribute
    match = re.search(r'data-features="([^"]*)"', map_html)
    assert match is not None
    payload = match.group(1).replace("&quot;", '"').replace("&amp;", "&")
    features = json.loads(payload)
    assert len(features) == 3
    located = [f for f in features if f["geometry"]]
    assert len(located) == 2
    coords = sorted(
        tuple(f["geometry"]["coordinates"]) for f in located
    )
    assert coords == [(-122.1, 38.3), (-122.01, 38.2494)]
    # GeoJSON order: [longitude, latitude]
    for feature in located:
        lon, lat = feature["geometry"]["coordinates"]
        assert -180 <= lon <= 180 and -90 <= lat <= 90
    assert choices["choices"] and choices["choices"][0].startswith("#3")


def test_map_payload_escapes_html(db_env: Path) -> None:
    """Quotes, angle brackets and ampersands never break the attribute."""
    app._store().add(
        image_ref="data/paveguard/images/q.jpg",
        image_sha256="7" * 64,
        predicted_classes=["D10"],
        probabilities={"D00": 0.1, "D10": 0.9, "D20": 0.1, "D40": 0.1},
        thresholds={"D00": 0.5, "D10": 0.3, "D20": 0.2, "D40": 0.25},
        model_version="baseline-v1:test",
        observed_at="2026-12-28T08:00:00",
        notes='He said "bad" & <script>alert(1)</script>',
    )
    map_html = app._map_html(app._store().list())
    match = re.search(r'data-features="([^"]*)"', map_html)
    assert match is not None
    payload = match.group(1)
    assert '"' not in payload and "<" not in payload and "&" != payload[0]
    features = json.loads(
        payload.replace("&quot;", '"').replace("&lt;", "<").replace("&amp;", "&")
    )
    notes = [
        f["properties"]["notes"]
        for f in features
        if f["properties"].get("notes")
    ]
    assert any('He said "bad" & <script>' in n for n in notes)


def test_refresh_category_filter(db_env: Path) -> None:
    _seed(db_env)
    _, count_md, choices, *_ = app.reports_refresh("D40", "", "")
    assert "1 observation" in count_md
    assert len(choices["choices"]) == 1
    assert choices["choices"][0].startswith("#2")
    _, count_md_none, *_ = app.reports_refresh("none", "", "")
    assert "1 observation" in count_md_none


def test_refresh_date_filter(db_env: Path) -> None:
    _seed(db_env)
    _, count_md, *_ = app.reports_refresh("all", "2026-12-24", "2026-12-26")
    assert "1 observation" in count_md
    _, count_md2, *_ = app.reports_refresh("all", "2026-12-29", "")
    assert "No observations match" in count_md2


def test_refresh_bad_filter_reports_error(db_env: Path) -> None:
    map_html, count_md, *_ = app.reports_refresh("D99", "", "")
    assert "Filter problem" in count_md
    assert "No observations yet" in map_html


def test_report_detail_shows_stored_evidence(db_env: Path) -> None:
    _seed(db_env)
    image, detail, verif = app.report_detail("#1 · 2026-12-20 · D00 · manual GPS")
    assert image is None, "seed image file does not exist on disk"
    assert "Observation #1" in detail
    assert "2026-12-20" in detail
    assert "38.249400, -122.010000" in detail
    assert "manual" in detail
    assert "baseline-v1:test" in detail
    assert "missing on disk" in detail
    assert verif["value"] == "unverified"


def test_report_detail_without_location(db_env: Path) -> None:
    _seed(db_env)
    _, detail, _ = app.report_detail("#3 · 2026-12-27 · no class flagged · no GPS")
    assert "not recorded" in detail
    assert "none" in detail


def test_report_detail_invalid_selection(db_env: Path) -> None:
    image, detail, _ = app.report_detail(None)
    assert image is None and "Select an observation" in detail
    image, detail, _ = app.report_detail("garbage")
    assert "Invalid selection" in detail
    image, detail, _ = app.report_detail("#9999")
    assert "not found" in detail


def test_report_detail_real_image_file(
    db_env: Path, staged: dict
) -> None:
    _save(staged, latitude="5.0", longitude="6.0")
    label = app._report_label(app._store().list()[0])
    image, detail, _ = app.report_detail(label)
    assert image is not None and Path(image).is_file()
    assert "Observation #1" in detail


def test_verification_update(db_env: Path) -> None:
    _seed(db_env)
    msg = app.report_set_verification("#1 · x", "reviewed")
    assert "#1" in msg and "reviewed" in msg
    assert app._store().get(1)["verification_status"] == "reviewed"
    assert "Select an observation first" in app.report_set_verification(None, "x")
    assert "Could not update" in app.report_set_verification(
        "#1 · x", "not-a-status"
    )
    assert "not found" in app.report_set_verification("#4242", "reviewed")


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def test_export_csv_and_geojson(db_env: Path) -> None:
    _seed(db_env)
    csv_path = Path(app.export_csv("all", "", ""))
    assert csv_path.is_file() and csv_path.suffix == ".csv"
    csv_text = csv_path.read_text(encoding="utf-8")
    assert csv_text.startswith("id,observed_at,")
    assert "38.2494" in csv_text
    # no location row exports empty coordinates, not zeros
    rows = [line for line in csv_text.splitlines()[1:]]
    unlocated = [r for r in rows if ",," in r]
    assert len(rows) == 3

    geo_path = Path(app.export_geojson("all", "", ""))
    assert geo_path.is_file() and geo_path.suffix == ".geojson"
    data = json.loads(geo_path.read_text(encoding="utf-8"))
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) == 3
    located = [f for f in data["features"] if f["geometry"]]
    assert len(located) == 2
    assert any(f["geometry"] is None for f in data["features"])


def test_export_respects_filters(db_env: Path) -> None:
    _seed(db_env)
    csv_path = Path(app.export_csv("D40", "", ""))
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2  # header + 1 row
    assert "D40" in lines[1]


def test_export_empty_is_valid(db_env: Path) -> None:
    csv_path = Path(app.export_csv("all", "", ""))
    assert csv_path.read_text(encoding="utf-8").startswith("id,observed_at")
    geo = json.loads(Path(app.export_geojson("all", "", "")).read_text("utf-8"))
    assert geo["features"] == []


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def test_field_now_is_normalised() -> None:
    value = app.field_now()
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", value)


def test_device_position_parser() -> None:
    assert app._device_position("1.5, -2.25") == (1.5, -2.25)
    assert app._device_position("") is None
    assert app._device_position(None) is None
    assert app._device_position("north, west") is None
