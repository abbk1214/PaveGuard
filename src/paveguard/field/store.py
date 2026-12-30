"""Persistent local SQLite store for PaveGuard observations.

Design rules:

* Parameterised SQL only — no string-built queries.
* Images are stored as ordinary files under an images directory and
  referenced by relative path; no blobs in the database.
* File names are content-addressed (SHA-256 prefix) so re-saving the
  same photograph never duplicates storage.
* The database path is overridable via the ``PAVEGUARD_DB`` environment
  variable (used by tests); the default is ``data/paveguard/
  observations.db`` inside the repository.
* Exact-duplicate suppression: saving a photograph whose SHA-256 was
  already recorded within a short window returns the existing
  observation instead of creating a second row (unless explicitly
  overridden).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "paveguard"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "observations.db"

DB_ENV_VAR = "PAVEGUARD_DB"

VERIFICATION_STATUSES = ("unverified", "reviewed", "rejected")
VerificationStatus = str  # one of VERIFICATION_STATUSES

_DUPLICATE_WINDOW = timedelta(minutes=10)

_SAFE_SUFFIX = re.compile(r"\.([A-Za-z0-9]{1,5})$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    image_ref         TEXT    NOT NULL,
    image_sha256      TEXT    NOT NULL,
    predicted_classes TEXT    NOT NULL,
    probabilities     TEXT    NOT NULL,
    thresholds        TEXT    NOT NULL,
    model_version     TEXT    NOT NULL,
    inference_ms      REAL,
    latitude          REAL,
    longitude         REAL,
    gps_source        TEXT,
    gps_accuracy_m    REAL,
    observed_at       TEXT    NOT NULL,
    created_at        TEXT    NOT NULL,
    notes             TEXT,
    verification_status TEXT  NOT NULL DEFAULT 'unverified'
);
CREATE INDEX IF NOT EXISTS idx_observations_observed_at
    ON observations (observed_at);
CREATE INDEX IF NOT EXISTS idx_observations_sha256
    ON observations (image_sha256);
"""

_JSON_LIST_FIELDS = ("predicted_classes",)
_JSON_MAP_FIELDS = ("probabilities", "thresholds")


@dataclass(frozen=True)
class AddResult:
    """Outcome of :meth:`ObservationStore.add`."""

    observation_id: int
    duplicate_of: int | None = None

    @property
    def is_duplicate(self) -> bool:
        return self.duplicate_of is not None


def default_db_path() -> Path:
    """Resolve the database path (``PAVEGUARD_DB`` overrides the default)."""
    override = os.environ.get(DB_ENV_VAR, "").strip()
    return Path(override).expanduser() if override else DEFAULT_DB_PATH


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _normalise_rows(rows: Iterable[sqlite3.Row]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        for field in _JSON_LIST_FIELDS:
            item[field] = json.loads(item[field])
        for field in _JSON_MAP_FIELDS:
            item[field] = json.loads(item[field])
        out.append(item)
    return out


class ObservationStore:
    """SQLite-backed observation store with safe image storage."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        images_dir: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path else default_db_path()
        if images_dir is not None:
            self.images_dir = Path(images_dir)
        else:
            # Images live beside the database, so tests (PAVEGUARD_DB)
            # and custom deployments never write into the repo tree.
            self.images_dir = self.db_path.parent / "images"

    # -- connection / schema -------------------------------------------------

    def connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(_SCHEMA)
        return conn

    # -- image storage -------------------------------------------------------

    @staticmethod
    def sha256_of(payload: bytes) -> str:
        return hashlib.sha256(payload).hexdigest()

    def save_image(self, payload: bytes, original_name: str) -> tuple[str, str]:
        """Store image bytes under a content-addressed file name.

        Returns ``(image_ref, sha256)`` where ``image_ref`` is the path
        relative to the repository root (or absolute if outside it).
        Re-storing identical bytes returns the existing file — no
        duplicate copies.
        """
        if not payload:
            raise ValueError("Cannot store an empty image.")
        if len(payload) > 25 * 1024 * 1024:
            raise ValueError("Image exceeds the 25 MB storage limit.")

        digest = self.sha256_of(payload)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        # Reuse any existing file with this content hash, regardless of
        # the extension it was stored under first.
        existing = sorted(self.images_dir.glob(f"{digest[:16]}.*"))
        existing = [p for p in existing if not p.name.endswith(".part")]
        if existing:
            target = existing[0]
        else:
            match = _SAFE_SUFFIX.search(original_name or "")
            suffix = f".{match.group(1).lower()}" if match else ".jpg"
            target = self.images_dir / f"{digest[:16]}{suffix}"
        if not target.exists():
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(payload)
            tmp.replace(target)  # atomic: never a half-written image
        try:
            ref = str(target.resolve().relative_to(REPO_ROOT))
        except ValueError:
            ref = str(target.resolve())
        return ref, digest

    @staticmethod
    def resolve_image_ref(ref: str) -> Path:
        """Resolve a stored image reference to an absolute path."""
        path = Path(ref)
        return path if path.is_absolute() else REPO_ROOT / path

    # -- writes --------------------------------------------------------------

    def add(
        self,
        *,
        image_ref: str,
        image_sha256: str,
        predicted_classes: Sequence[str],
        probabilities: dict[str, float],
        thresholds: dict[str, float],
        model_version: str,
        observed_at: str,
        inference_ms: float | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        gps_source: str | None = None,
        gps_accuracy_m: float | None = None,
        notes: str | None = None,
        verification_status: str = "unverified",
        allow_duplicate: bool = False,
        created_at: str | None = None,
    ) -> AddResult:
        """Insert one observation with parameterised SQL.

        Raises :class:`ValueError` for missing required fields, a
        location without a source, or an unknown verification status.
        Returns an :class:`AddResult` whose ``duplicate_of`` points at
        an existing row when the same image hash was saved within the
        duplicate window and ``allow_duplicate`` is false.
        """
        if not image_ref or not str(image_ref).strip():
            raise ValueError("image_ref is required.")
        if not image_sha256 or len(str(image_sha256)) < 32:
            raise ValueError("image_sha256 (SHA-256 hex) is required.")
        if not observed_at:
            raise ValueError("observed_at is required.")
        if verification_status not in VERIFICATION_STATUSES:
            raise ValueError(
                f"verification_status must be one of "
                f"{', '.join(VERIFICATION_STATUSES)}."
            )
        if (latitude is None) != (longitude is None):
            raise ValueError(
                "latitude and longitude must be provided together."
            )
        if latitude is not None and gps_source not in ("manual", "device"):
            raise ValueError(
                "gps_source ('manual' or 'device') is required when "
                "coordinates are stored."
            )

        created = created_at or _now_iso()
        conn = self.connect()
        try:
            if not allow_duplicate:
                since = (
                    datetime.now() - _DUPLICATE_WINDOW
                ).strftime("%Y-%m-%dT%H:%M:%S")
                existing = conn.execute(
                    "SELECT id FROM observations "
                    "WHERE image_sha256 = ? AND created_at >= ? "
                    "ORDER BY id DESC LIMIT 1",
                    (image_sha256, since),
                ).fetchone()
                if existing is not None:
                    return AddResult(
                        observation_id=int(existing["id"]),
                        duplicate_of=int(existing["id"]),
                    )

            cursor = conn.execute(
                "INSERT INTO observations ("
                " image_ref, image_sha256, predicted_classes, probabilities,"
                " thresholds, model_version, inference_ms,"
                " latitude, longitude, gps_source, gps_accuracy_m,"
                " observed_at, created_at, notes, verification_status"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(image_ref),
                    str(image_sha256),
                    json.dumps(list(predicted_classes)),
                    json.dumps({k: float(v) for k, v in probabilities.items()}),
                    json.dumps({k: float(v) for k, v in thresholds.items()}),
                    str(model_version),
                    None if inference_ms is None else float(inference_ms),
                    None if latitude is None else float(latitude),
                    None if longitude is None else float(longitude),
                    gps_source,
                    None if gps_accuracy_m is None else float(gps_accuracy_m),
                    str(observed_at),
                    created,
                    notes,
                    verification_status,
                ),
            )
            conn.commit()
            return AddResult(observation_id=int(cursor.lastrowid))
        finally:
            conn.close()

    def set_verification(self, observation_id: int, status: str) -> bool:
        """Update the verification status of one observation."""
        if status not in VERIFICATION_STATUSES:
            raise ValueError(
                f"verification_status must be one of "
                f"{', '.join(VERIFICATION_STATUSES)} (received {status!r})."
            )
        conn = self.connect()
        try:
            cursor = conn.execute(
                "UPDATE observations SET verification_status = ? WHERE id = ?",
                (status, int(observation_id)),
            )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    # -- reads ---------------------------------------------------------------

    @staticmethod
    def _where(
        category: str | None,
        date_from: str | None,
        date_to: str | None,
        location: str | None,
        search: str | None = None,
    ) -> tuple[str, list[Any]]:
        """Build a parameterised WHERE clause for list filtering.

        ``category`` matches a predicted class, ``"none"`` for images
        where no class was flagged. ``location`` is ``"with"``
        (coordinates present), ``"without"`` or ``None`` (all).
        ``search`` is a free-text term matched (case-insensitively)
        against the observation id, original filename and the field
        note.
        """
        clauses: list[str] = []
        params: list[Any] = []
        if category:
            if category == "none":
                clauses.append("predicted_classes = '[]'")
            elif category in ("D00", "D10", "D20", "D40"):
                clauses.append(
                    "EXISTS (SELECT 1 FROM json_each("
                    "observations.predicted_classes) WHERE value = ?)"
                )
                params.append(category)
            else:
                raise ValueError(f"Unknown category filter: {category!r}")
        if date_from:
            clauses.append("substr(observed_at, 1, 10) >= ?")
            params.append(str(date_from))
        if date_to:
            clauses.append("substr(observed_at, 1, 10) <= ?")
            params.append(str(date_to))
        if location == "with":
            clauses.append("latitude IS NOT NULL")
        elif location == "without":
            clauses.append("latitude IS NULL")
        elif location is not None:
            raise ValueError(f"Unknown location filter: {location!r}")
        if search and str(search).strip():
            term = f"%{str(search).strip().lower()}%"
            clauses.append(
                "(lower(image_ref) LIKE ? OR lower(COALESCE(notes, '')) "
                "LIKE ? OR CAST(id AS TEXT) = ?)"
            )
            # The id match uses the raw term so "#3" / "3" both work.
            params.extend([term, term, str(search).strip()])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def list(
        self,
        *,
        category: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        location: str | None = None,
        search: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """List observations, newest first, with optional filters."""
        where, params = self._where(
            category, date_from, date_to, location, search
        )
        sql = (
            "SELECT * FROM observations "
            f"{where} ORDER BY observed_at DESC, id DESC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params = [*params, int(limit)]
        conn = self.connect()
        try:
            return _normalise_rows(conn.execute(sql, params).fetchall())
        finally:
            conn.close()

    def get(self, observation_id: int) -> dict[str, Any] | None:
        """Fetch a single observation by id (``None`` if absent)."""
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT * FROM observations WHERE id = ?",
                (int(observation_id),),
            ).fetchone()
        finally:
            conn.close()
        return _normalise_rows([row])[0] if row is not None else None

    def count(self) -> int:
        conn = self.connect()
        try:
            return int(conn.execute("SELECT COUNT(*) AS n FROM observations").fetchone()["n"])
        finally:
            conn.close()

    def categories_present(self) -> list[str]:
        """Distinct flagged classes actually present in the store."""
        conn = self.connect()
        try:
            rows = conn.execute(
                "SELECT DISTINCT value AS cls FROM observations, "
                "json_each(observations.predicted_classes) ORDER BY cls"
            ).fetchall()
        finally:
            conn.close()
        return [str(r["cls"]) for r in rows]

    def stats(self, recent: int = 5) -> dict[str, Any]:
        """Aggregates for the dashboard — one query per section, no drift.

        Returns totals, per-class flag counts, GPS coverage, verification
        counts, the observed-date range and the newest observations.
        Everything is computed from the live store; nothing is estimated.
        """
        conn = self.connect()
        try:
            totals = conn.execute(
                "SELECT COUNT(*) AS n, "
                "MIN(observed_at) AS first_at, MAX(observed_at) AS last_at "
                "FROM observations"
            ).fetchone()
            per_class = conn.execute(
                "SELECT value AS cls, COUNT(*) AS n FROM observations, "
                "json_each(observations.predicted_classes) "
                "GROUP BY value ORDER BY n DESC"
            ).fetchall()
            unflagged = conn.execute(
                "SELECT COUNT(*) AS n FROM observations "
                "WHERE predicted_classes = '[]'"
            ).fetchone()
            gps = conn.execute(
                "SELECT COUNT(*) AS with_gps FROM observations "
                "WHERE latitude IS NOT NULL AND longitude IS NOT NULL"
            ).fetchone()
            verification = conn.execute(
                "SELECT verification_status AS status, COUNT(*) AS n "
                "FROM observations GROUP BY verification_status"
            ).fetchall()
            latest = conn.execute(
                "SELECT * FROM observations "
                "ORDER BY observed_at DESC, id DESC LIMIT ?",
                (max(0, int(recent)),),
            ).fetchall()
        finally:
            conn.close()

        return {
            "total": int(totals["n"]),
            "first_observed_at": totals["first_at"],
            "last_observed_at": totals["last_at"],
            "by_class": {str(r["cls"]): int(r["n"]) for r in per_class},
            "unflagged": int(unflagged["n"]),
            "with_gps": int(gps["with_gps"]),
            "without_gps": int(totals["n"]) - int(gps["with_gps"]),
            "by_verification": {
                str(r["status"]): int(r["n"]) for r in verification
            },
            "recent": _normalise_rows(latest),
        }
