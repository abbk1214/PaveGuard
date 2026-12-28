"""Video frame sampling for the PaveGuard MVP (P4).

Design rules (same honesty guarantees as the rest of the field layer):

* Frames are sampled at a fixed interval and analysed with the **frozen**
  Baseline V1 classifier through the existing public API — this module
  never touches the model or thresholds itself.
* Exact-duplicate frames (identical bytes, e.g. a static shot) are
  suppressed at sampling time; the store's content-hash duplicate
  suppression provides a second layer when frames are saved.
* Nothing is invented: sampled offsets are the real presentation times
  of the decoded frames; invalid input raises :class:`VideoError`
  instead of returning an empty or guessed result.
* ``opencv-python-headless`` is already a pinned project dependency —
  no new packages are introduced.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

#: Hard cap for an uploaded video (bytes).
MAX_VIDEO_BYTES = 200 * 1024 * 1024
#: Sampling bounds — generous for a demo, tight enough to stay interactive.
MIN_INTERVAL_S = 0.1
MAX_INTERVAL_S = 3600.0
MIN_FRAMES = 1
MAX_FRAMES = 200

JPEG_SUFFIX = ".jpg"


class VideoError(ValueError):
    """Raised for missing, unreadable or out-of-range video input."""


@dataclass(frozen=True)
class FrameSample:
    """One decoded video frame, ready for inference and storage."""

    offset_s: float
    payload: bytes
    sha256: str


@dataclass
class SampleResult:
    """Outcome of :func:`sample_video`."""

    samples: list[FrameSample] = field(default_factory=list)
    duplicates_skipped: int = 0
    duration_s: float = 0.0
    fps: float = 0.0
    frame_count: int = 0
    width: int = 0
    height: int = 0


def _check_video_file(path: str | Path) -> Path:
    target = Path(path)
    if not target.is_file():
        raise VideoError("The selected video file does not exist.")
    try:
        size = target.stat().st_size
    except OSError as error:
        raise VideoError(f"The video file could not be read: {error}") from None
    if size <= 0:
        raise VideoError("The selected video file is empty.")
    if size > MAX_VIDEO_BYTES:
        raise VideoError(
            f"The video is larger than {MAX_VIDEO_BYTES // (1024 * 1024)} MB."
        )
    return target


def _check_params(interval_s: Any, max_frames: Any) -> tuple[float, int]:
    try:
        interval = float(interval_s)
    except (TypeError, ValueError):
        raise VideoError(
            f"Sampling interval must be a number (received {interval_s!r})."
        ) from None
    if not MIN_INTERVAL_S <= interval <= MAX_INTERVAL_S:
        raise VideoError(
            f"Sampling interval must be between {MIN_INTERVAL_S:g} and "
            f"{MAX_INTERVAL_S:g} seconds (received {interval:g})."
        )
    try:
        limit = int(max_frames)
    except (TypeError, ValueError):
        raise VideoError(
            f"Maximum frames must be a whole number (received {max_frames!r})."
        ) from None
    if not MIN_FRAMES <= limit <= MAX_FRAMES:
        raise VideoError(
            f"Maximum frames must be between {MIN_FRAMES} and {MAX_FRAMES} "
            f"(received {limit})."
        )
    return interval, limit


def probe_video(path: str | Path) -> dict[str, Any]:
    """Return basic metadata for a readable video (raises :class:`VideoError`)."""
    target = _check_video_file(path)
    capture = cv2.VideoCapture(str(target))
    try:
        if not capture.isOpened():
            raise VideoError(
                "This file is not a readable video "
                "(supported: MP4/AVI/MOV as decoded by OpenCV)."
            )
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
        return {
            "path": str(target),
            "fps": fps,
            "frame_count": frame_count,
            "duration_s": duration,
            "width": width,
            "height": height,
        }
    finally:
        capture.release()


def sample_video(
    path: str | Path,
    interval_s: Any = 1.0,
    max_frames: Any = 24,
    jpeg_quality: Any = 90,
) -> SampleResult:
    """Decode a video and sample one frame every *interval_s* seconds.

    Sequential decoding (no seeking) keeps offsets exact for every
    container. Exact-duplicate frame bytes are suppressed: only the
    first occurrence of identical content is kept, and the skip count
    is reported so the UI can be honest about it.
    """
    target = _check_video_file(path)
    interval, limit = _check_params(interval_s, max_frames)
    try:
        quality = int(jpeg_quality)
    except (TypeError, ValueError):
        raise VideoError("JPEG quality must be a whole number.") from None
    if not 1 <= quality <= 100:
        raise VideoError("JPEG quality must be between 1 and 100.")

    capture = cv2.VideoCapture(str(target))
    if not capture.isOpened():
        raise VideoError("This file is not a readable video.")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            raise VideoError(
                "The video reports no frame rate and cannot be sampled."
            )
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        result = SampleResult(fps=fps, width=width, height=height)
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        seen_hashes: set[str] = set()
        next_target = 0.0
        index = 0
        while len(result.samples) < limit:
            ok, frame = capture.read()
            if not ok:
                break
            offset = index / fps
            index += 1
            if offset + 1e-9 < next_target:
                continue
            ok_enc, buffer = cv2.imencode(JPEG_SUFFIX, frame, encode_params)
            if not ok_enc:
                raise VideoError(
                    "A video frame could not be encoded for analysis."
                )
            payload = buffer.tobytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest in seen_hashes:
                result.duplicates_skipped += 1
            else:
                seen_hashes.add(digest)
                result.samples.append(
                    FrameSample(offset_s=offset, payload=payload, sha256=digest)
                )
            next_target = offset + interval

        result.frame_count = index
        result.duration_s = index / fps
        if not result.samples:
            raise VideoError(
                "No frames could be sampled from this video — it may be "
                "too short for the chosen interval."
            )
        return result
    except VideoError:
        raise
    except Exception as error:  # cv2 can raise cryptic native errors
        raise VideoError(f"Could not read the video: {error}") from None
    finally:
        capture.release()
