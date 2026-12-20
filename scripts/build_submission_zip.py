"""Build the provisional AI335L submission ZIP from the final local commit.

The ZIP contains:

* ``GIT_LINK.txt`` — proposed repository URL, the local final commit ID and an
  explicit note that the repository has NOT yet been pushed (no remote creation
  or push is authorised yet).
* A full snapshot of the repository at ``HEAD`` produced with ``git archive``
  (committed files only; ignored raw data/checkpoints/ZIP are excluded).
* A top-level copy of the draft AI335L report PDF for convenience.

The output ZIP name uses the provisional leader registration ID. After the
remote is created, pushed and the final commit is fixed, rerun this script so
``GIT_LINK.txt`` reflects the real remote and final commit.
"""

from __future__ import annotations

import argparse
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROPOSED_URL = "https://github.com/abbk1214/paveguard-road-damage-detection.git"
PROVISIONAL_LEADER_ID = "F2024AI046"
REPORT_PDF = REPO_ROOT / "reports" / "submission" / "F2024AI046_AI335L_Report.pdf"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def build(out_path: Path) -> tuple[str, int]:
    commit = git("rev-parse", "HEAD")
    short = commit[:12]
    status = git("status", "--porcelain")
    if status:
        raise SystemExit(
            "Working tree is not clean. Commit all changes before building the "
            "submission ZIP so the snapshot matches the recorded final commit."
        )
    if not REPORT_PDF.exists():
        raise SystemExit(f"Missing report PDF: {REPORT_PDF}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = out_path.with_suffix(".snapshot.tmp.zip")
    try:
        subprocess.run(
            ["git", "archive", "--format=zip", f"--output={tmp_archive}", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
        )
        link_text = (
            "PaveGuard — AI335L submission repository link\n"
            "=============================================\n"
            f"Repository URL (proposed): {PROPOSED_URL}\n"
            f"Final commit ID (local snapshot in this ZIP): {commit}\n"
            f"Commit date: {git('show', '-s', '--format=%cI', 'HEAD')}\n"
            f"ZIP built (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            "STATUS: NOT YET PUSHED — awaiting explicit team/lead authorisation.\n"
            "The repository above has not been created, and this commit exists only in\n"
            "the local Git repository. The snapshot in this ZIP was exported from that\n"
            "local commit with `git archive HEAD`.\n\n"
            "Before portal submission:\n"
            "  1. Create the repository at the URL above (or confirm the real URL).\n"
            "  2. Push this commit (or a later final commit). The team reports the\n"
            "     instructor approved one member making the commits (user-reported;\n"
            "     no written evidence held), so teammate commits are not required.\n"
            "  3. Regenerate this ZIP with `python scripts/build_submission_zip.py` so\n"
            "     this file records the real URL and final pushed commit ID.\n"
        )
        with zipfile.ZipFile(tmp_archive, "r") as src, zipfile.ZipFile(
            out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as dst:
            for item in src.infolist():
                dst.writestr(item, src.read(item.filename))
            dst.writestr("GIT_LINK.txt", link_text)
            dst.write(REPORT_PDF, arcname=REPORT_PDF.name)
        return commit, out_path.stat().st_size
    finally:
        if tmp_archive.exists():
            tmp_archive.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "reports" / "submission"
        / f"AI335L_{PROVISIONAL_LEADER_ID}_Project.zip",
    )
    args = parser.parse_args()
    commit, size = build(args.out)
    print(f"Wrote {args.out} ({size / 1024**2:.2f} MB) at local commit {commit} (not pushed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
