"""Workflow tests for the P4 video handlers wired into `app/app.py`.

Drives `video_on_upload` → `video_analyze` (generator with real
progress yields) → `video_save` against a temporary database, using
real Baseline V1 inference on sampled frames.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

_APP_PATH = REPO_ROOT / "app" / "app.py"
_spec = importlib.util.spec_from_file_location("paveguard_video_app", _APP_PATH)
app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(app)

VALID_TS = "2026-12-28T10:00:00"


def _write_video(
    path: Path,
    frame_count: int = 48,
    fps: float = 24.0,
    moving: bool = True,
) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 64)
    )
    assert writer.isOpened()
    for i in range(frame_count):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        if moving:
            x = (i * 3) % 56
            frame[:, x : x + 8] = 255
        else:
            frame[:, :] = 40
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture()
def db_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db = tmp_path / "video_mvp.db"
    monkeypatch.setenv("PAVEGUARD_DB", str(db))
    return db


@pytest.fixture()
def clip(tmp_path: Path) -> Path:
    return _write_video(tmp_path / "clip.avi")


@pytest.fixture()
def video_staged(clip: Path) -> dict:
    """Run the real generator to completion and return the staged state."""
    yields = list(app.video_analyze(str(clip), 0.5, 12))
    status, rows, staged = yields[-1]
    assert staged is not None, status
    assert "Video analysis complete" in status
    assert len(rows) == len(staged["frames"]) == 4  # 2.0 s @ 0.5 s interval
    return staged


def _save(staged: dict | None, **overrides: object) -> str:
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
    return app.video_save(staged, **args)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# video_on_upload
# ---------------------------------------------------------------------------


def test_upload_none_prompts() -> None:
    status, rows, staged = app.video_on_upload(None)
    assert "Upload a video" in status
    assert rows == [] and staged is None


def test_upload_valid_video_reports_metadata(clip: Path) -> None:
    status, rows, staged = app.video_on_upload(str(clip))
    assert "Ready:" in status and "2.0 s" in status and "24.0 fps" in status
    assert rows == [] and staged is None


def test_upload_non_video_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "fake.mp4"
    bad.write_bytes(b"not video")
    status, rows, staged = app.video_on_upload(str(bad))
    assert "Invalid video" in status
    assert rows == [] and staged is None


def test_upload_clears_stale_analysis(clip: Path) -> None:
    # Selecting a new video resets rows/staged even after an analysis.
    _status, rows, staged = app.video_on_upload(str(clip))
    assert rows == [] and staged is None


# ---------------------------------------------------------------------------
# video_analyze (generator + frozen inference)
# ---------------------------------------------------------------------------


def test_analyze_without_video() -> None:
    yields = list(app.video_analyze(None, 1.0, 12))
    assert len(yields) == 1
    status, rows, staged = yields[0]
    assert "No video selected" in status
    assert rows == [] and staged is None


def test_analyze_invalid_video(tmp_path: Path) -> None:
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"junk")
    yields = list(app.video_analyze(str(bad), 1.0, 12))
    status, rows, staged = yields[-1]
    assert "Invalid video" in status
    assert staged is None


def test_analyze_invalid_interval(clip: Path) -> None:
    yields = list(app.video_analyze(str(clip), 0, 12))
    status, _rows, staged = yields[-1]
    assert "Invalid video" in status and staged is None


def test_analyze_yields_progress_then_completes(video_staged: dict) -> None:
    yields = list(app.video_analyze(video_staged["path"], 0.5, 12))
    statuses = [y[0] for y in yields]
    # One progress yield per frame (twice each: before/after) + final.
    assert any("Analyzing frame 1/4" in s for s in statuses)
    assert any("Analyzing frame 4/4" in s for s in statuses)
    assert "Video analysis complete" in statuses[-1]
    # Progress is monotonic: staged accumulates frames.
    staged_sizes = [len(y[2]["frames"]) if y[2] else 0 for y in yields]
    assert staged_sizes == sorted(staged_sizes)


def test_analyze_frames_carry_frozen_evidence(video_staged: dict) -> None:
    assert video_staged["model_version"].startswith("baseline-v1:")
    assert video_staged["duplicates_skipped"] == 0
    for frame in video_staged["frames"]:
        result = frame["result"]
        assert set(result["probabilities"]) == {"D00", "D10", "D20", "D40"}
        assert result["predicted_classes"] == [
            name
            for name in ("D00", "D10", "D20", "D40")
            if result["probabilities"][name] >= result["thresholds"][name]
        ]
        assert frame["payload"][:2] == b"\xff\xd8"
        assert len(frame["sha256"]) == 64
        assert frame["elapsed_ms"] > 0


def test_analyze_static_video_reports_dedup(tmp_path: Path) -> None:
    static = _write_video(tmp_path / "static.avi", moving=False)
    yields = list(app.video_analyze(str(static), 0.5, 12))
    status, rows, staged = yields[-1]
    assert "1 frame(s) analyzed" in status
    assert "3 identical frame(s) suppressed" in status
    assert len(rows) == 1 and len(staged["frames"]) == 1


# ---------------------------------------------------------------------------
# video_save
# ---------------------------------------------------------------------------


def test_save_without_analysis_is_refused(db_env: Path) -> None:
    assert "Nothing to save" in _save(None)


def test_save_frames_persists_observations(
    db_env: Path, video_staged: dict
) -> None:
    status = _save(
        video_staged,
        latitude="38.2494",
        longitude="-122.0100",
        notes="video QA",
    )
    assert "Saved 4 frame observation(s)" in status
    store = app._store()
    assert store.count() == 4
    rows = store.list()
    for row in rows:
        assert row["latitude"] == pytest.approx(38.2494)
        assert row["longitude"] == pytest.approx(-122.01)
        assert row["gps_source"] == "manual"
        assert row["observed_at"] == VALID_TS
        assert row["notes"].startswith("video QA · video frame t=")
        assert row["model_version"].startswith("baseline-v1:")
        # evidence image stored on disk, not as a blob
        image = app.ObservationStore.resolve_image_ref(row["image_ref"])
        assert image.is_file() and image.stat().st_size > 0


def test_save_frames_without_gps(db_env: Path, video_staged: dict) -> None:
    status = _save(video_staged)
    assert "Saved 4 frame observation(s)" in status
    assert "no GPS" in status
    for row in app._store().list():
        assert row["latitude"] is None and row["gps_source"] is None
        assert "video frame t=" in row["notes"]


def test_resave_same_video_suppresses_duplicates(
    db_env: Path, video_staged: dict
) -> None:
    first = _save(video_staged, latitude="1.0", longitude="2.0")
    assert "Saved 4 frame observation(s)" in first
    second = _save(video_staged, latitude="1.0", longitude="2.0")
    assert "Duplicate suppressed" in second
    assert "4" in second
    assert app._store().count() == 4
    third = _save(video_staged, latitude="1.0", longitude="2.0", allow_duplicate=True)
    assert "Saved 4 frame observation(s)" in third
    assert app._store().count() == 8


def test_save_frames_rejects_bad_timestamp(
    db_env: Path, video_staged: dict
) -> None:
    status = _save(video_staged, observed_at="tonight")
    assert "Timestamp problem" in status
    assert app._store().count() == 0


def test_save_frames_rejects_partial_gps(
    db_env: Path, video_staged: dict
) -> None:
    status = _save(video_staged, latitude="38.2")
    assert "Location problem" in status
    assert app._store().count() == 0


def test_save_frames_device_source_when_fix_matches(
    db_env: Path, video_staged: dict
) -> None:
    status = _save(
        video_staged,
        latitude="38.249400",
        longitude="-122.010000",
        device_coords="38.249400, -122.010000",
        device_accuracy="9.0",
    )
    assert "Saved 4 frame observation(s)" in status
    for row in app._store().list():
        assert row["gps_source"] == "device"
        assert row["gps_accuracy_m"] == pytest.approx(9.0)
