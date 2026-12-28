"""Tests for `paveguard.field.video` — video probing and frame sampling."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.field.video import (  # noqa: E402
    MAX_FRAMES,
    MAX_VIDEO_BYTES,
    VideoError,
    probe_video,
    sample_video,
)


def _write_video(
    path: Path,
    frame_count: int = 48,
    fps: float = 24.0,
    moving: bool = True,
    size: tuple[int, int] = (64, 64),
) -> Path:
    """Write a tiny MJPG AVI (intra-only, deterministic decode)."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size
    )
    assert writer.isOpened(), "cv2.VideoWriter must open for tests to run"
    for i in range(frame_count):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        if moving:
            # A moving bright bar -> every frame has unique bytes.
            x = (i * 3) % (size[0] - 8)
            frame[:, x : x + 8] = 255
        else:
            frame[:, :] = 40  # identical bytes in every frame
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture()
def clip(tmp_path: Path) -> Path:
    return _write_video(tmp_path / "clip.avi")


# ---------------------------------------------------------------------------
# probe_video
# ---------------------------------------------------------------------------


def test_probe_returns_sane_metadata(clip: Path) -> None:
    info = probe_video(clip)
    assert info["fps"] == pytest.approx(24.0, rel=1e-3)
    assert info["frame_count"] == 48
    assert info["duration_s"] == pytest.approx(2.0, rel=1e-3)
    assert info["width"] == 64 and info["height"] == 64


def test_probe_missing_file() -> None:
    with pytest.raises(VideoError, match="does not exist"):
        probe_video("/nonexistent/clip.avi")


def test_probe_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.avi"
    empty.write_bytes(b"")
    with pytest.raises(VideoError, match="empty"):
        probe_video(empty)


def test_probe_non_video_file(tmp_path: Path) -> None:
    text = tmp_path / "notes.avi"
    text.write_text("not a video at all")
    with pytest.raises(VideoError, match="not a readable video"):
        probe_video(text)


def test_probe_oversized_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    big = tmp_path / "big.avi"
    big.write_bytes(b"x" * 1024)
    monkeypatch.setattr("paveguard.field.video.MAX_VIDEO_BYTES", 512)
    with pytest.raises(VideoError, match="larger than"):
        probe_video(big)


# ---------------------------------------------------------------------------
# sample_video
# ---------------------------------------------------------------------------


def test_sampling_respects_interval_and_max_frames(clip: Path) -> None:
    # 2.0 s @ 24 fps, interval 0.5 s -> offsets 0.0, 0.5, 1.0, 1.5
    result = sample_video(clip, interval_s=0.5, max_frames=12)
    offsets = [round(s.offset_s, 3) for s in result.samples]
    assert offsets == [0.0, 0.5, 1.0, 1.5]
    assert result.duplicates_skipped == 0
    assert all(len(s.payload) > 0 and len(s.sha256) == 64 for s in result.samples)
    # Every sampled payload is a real JPEG.
    for sample in result.samples:
        assert sample.payload[:2] == b"\xff\xd8"


def test_max_frames_caps_output(clip: Path) -> None:
    result = sample_video(clip, interval_s=0.1, max_frames=3)
    assert len(result.samples) == 3


def test_interval_longer_than_clip_yields_first_frame(clip: Path) -> None:
    result = sample_video(clip, interval_s=10.0, max_frames=5)
    assert len(result.samples) == 1
    assert result.samples[0].offset_s == 0.0


def test_static_video_deduplicates_frames(tmp_path: Path) -> None:
    static = _write_video(tmp_path / "static.avi", frame_count=48, moving=False)
    result = sample_video(static, interval_s=0.5, max_frames=12)
    # 4 sampled times, but all identical bytes -> 1 kept, 3 suppressed.
    assert len(result.samples) == 1
    assert result.duplicates_skipped == 3


def test_offsets_match_real_presentation_times(clip: Path) -> None:
    result = sample_video(clip, interval_s=1.0, max_frames=10)
    assert [s.offset_s for s in result.samples] == [0.0, 1.0]


def test_invalid_interval_rejected(clip: Path) -> None:
    with pytest.raises(VideoError, match="interval"):
        sample_video(clip, interval_s=0)
    with pytest.raises(VideoError, match="interval"):
        sample_video(clip, interval_s=-5)
    with pytest.raises(VideoError, match="interval"):
        sample_video(clip, interval_s="fast")


def test_invalid_max_frames_rejected(clip: Path) -> None:
    with pytest.raises(VideoError, match="Maximum frames"):
        sample_video(clip, max_frames=0)
    with pytest.raises(VideoError, match="Maximum frames"):
        sample_video(clip, max_frames=MAX_FRAMES + 1)
    with pytest.raises(VideoError, match="whole number"):
        sample_video(clip, max_frames="many")


def test_invalid_quality_rejected(clip: Path) -> None:
    with pytest.raises(VideoError, match="quality"):
        sample_video(clip, jpeg_quality=0)
    with pytest.raises(VideoError, match="quality"):
        sample_video(clip, jpeg_quality=101)


def test_sampling_non_video_raises(tmp_path: Path) -> None:
    text = tmp_path / "fake.mp4"
    text.write_bytes(b"this is definitely not video data")
    with pytest.raises(VideoError):
        sample_video(text)


def test_missing_file_raises() -> None:
    with pytest.raises(VideoError, match="does not exist"):
        sample_video("/tmp/definitely-missing-clip.avi")
