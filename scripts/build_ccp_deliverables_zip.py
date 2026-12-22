"""Build and verify the final CCP deliverables ZIP.

Creates ``deliverables/MANIFEST.md`` (file sizes and SHA-256 digests computed
at build time, plus the recorded validation evidence) and then packages the
CCP deliverables into::

    deliverables/PaveGuard_CCP_Final_Deliverables.zip
        PaveGuard_CCP_Final_Deliverables/
            PaveGuard_AI335_CCP_Presentation.pptx   (Phase 2 - 8 slides)
            PaveGuard_End_to_End_Project.ipynb       (Phase 3 - 23 sections)
            run_paveguard.bat                        (Phase 4 - Windows/WSL)
            run_paveguard.sh                         (Phase 4 - Linux/WSL)
            README.md                                (setup / usage / troubleshooting)
            requirements.txt                         (pinned environment)
            F2024AI046_CCP_AI335.pdf                 (CCP report, official filename)
            MANIFEST.md                              (this manifest)

Excluded on purpose: ``.venv``, ``.git``, ``data/raw``, caches, temporary
files, and superseded duplicate artefacts (the earlier slide PDF, which the
new ``.pptx`` replaces). Nothing is deleted from the repository - the ZIP is
a copy.

Verification: every entry is checked for existence and non-zero size before
zipping, the archive is read back with ``zipfile`` (``testzip()`` plus a
full listing), and the exclusion rules are asserted against the entry names.

Usage::

    python scripts/build_ccp_deliverables_zip.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DELIVERABLES = REPO_ROOT / "deliverables"
ZIP_PATH = DELIVERABLES / "PaveGuard_CCP_Final_Deliverables.zip"
MANIFEST_PATH = DELIVERABLES / "MANIFEST.md"
PREFIX = "PaveGuard_CCP_Final_Deliverables/"

# (repository path, name inside the ZIP)
ENTRIES: list[tuple[str, str]] = [
    ("deliverables/PaveGuard_AI335_CCP_Presentation.pptx",
     "PaveGuard_AI335_CCP_Presentation.pptx"),
    ("notebooks/PaveGuard_End_to_End_Project.ipynb",
     "PaveGuard_End_to_End_Project.ipynb"),
    ("run_paveguard.bat", "run_paveguard.bat"),
    ("run_paveguard.sh", "run_paveguard.sh"),
    ("README.md", "README.md"),
    ("requirements.txt", "requirements.txt"),
    ("reports/submission/F2024AI046_CCP_AI335.pdf", "F2024AI046_CCP_AI335.pdf"),
    ("deliverables/MANIFEST.md", "MANIFEST.md"),
]

FORBIDDEN = (".venv/", ".git/", "data/raw/", "__pycache__/", ".pytest_cache/",
             ".ipynb_checkpoints/")

# Validation actually observed on 23 Dec 2026 (commands + real output).
VALIDATION = """\
| Check | Command | Result |
| --- | --- | --- |
| Test suite | `.venv/bin/python -m pytest tests/ -q` | **65 passed**, 2 warnings (14.4 s) |
| App compiles | `.venv/bin/python -m py_compile app/app.py` | OK |
| Dependency consistency | `.venv/bin/pip check` | No broken requirements found |
| Presentation QA | `.venv/bin/python scripts/qa_pptx.py` | **11/11 checks passed** (8 slides <= cap, no clipping/overflow, 17 topics, 8 DOI/arXiv ids, 15 numbered refs, 4 registration IDs, DRAFT disclosed) |
| Slide visual inspection | preview PNGs of all 8 slides rendered from the saved `.pptx` | every slide inspected: colours correct, balanced, no clipping, references block renders |
| Notebook structure | nbformat validate + per-cell `compile()` | valid, 48 cells (24 markdown + 24 code), **0 syntax errors**, sections 1-23 sequential |
| Notebook execution | `.venv/bin/python scripts/build_end_to_end_notebook.py --execute` | **24/24 code cells executed, 0 errors**, 50 outputs, pytest inside the notebook: 65 passed; no download, no retraining (flags default off) |
| Frozen model | `sha256sum models/model.keras` | `f5b3032121173c5d0cdaf1a72f85e95478abb09b5e2fd76005f070921d93fb93` (unchanged) |
| Frozen thresholds | `models/thresholds.json` | D00 0.50, D10 0.30, D20 0.20, D40 0.25 (unchanged) |
| Linux launcher | `bash -n run_paveguard.sh`, `./run_paveguard.sh --check`, live start | syntax OK, checks OK, server answered HTTP 200, error paths exit 2/3/4 as documented |
| Windows launcher | `cmd.exe run_paveguard.bat` cases | exit codes 0 (help), 0 (check via WSL), 4 (bad distro), 5 (bad/derived project path), 2 (bad arg); live start served HTTP 200 |
| Browser QA | Playwright/Firefox against the launcher-started server | **29/29 checks passed** (desktop + mobile, no console/page errors, no horizontal overflow) |
| Repository state | `git status` / `git remote -v` | only new deliverables + docs modified; **no remote configured, no push, no deploy** |
"""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(rows: list[dict[str, object]], zip_size: int | None) -> str:
    lines = [
        "# PaveGuard - CCP final deliverables manifest",
        "",
        "Generated by `scripts/build_ccp_deliverables_zip.py` on 23 Dec 2026.",
        "Sizes and SHA-256 digests are computed from the files at build time.",
        "",
        "## Contents",
        "",
        "| File in ZIP | Source path | Bytes | SHA-256 |",
        "| --- | --- | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| `{row['zip_name']}` | `{row['source']}` | {row['bytes']:,} "
            f"| `{row['sha256']}` |"
        )
    lines += [
        "",
        f"The ZIP itself: `{ZIP_PATH.name}`"
        + (f" ({zip_size:,} bytes)" if zip_size else "")
        + ".",
        "",
        "## What each file is",
        "",
        "- **PaveGuard_AI335_CCP_Presentation.pptx** - the AI335 CCP deck, "
        "8 slides (official cap), built from the committed experiment artefacts "
        "by `scripts/build_ccp_pptx.py`; validated by `scripts/qa_pptx.py`.",
        "- **PaveGuard_End_to_End_Project.ipynb** - the reproducible "
        "end-to-end notebook, 23 sequential sections, generated by "
        "`scripts/build_end_to_end_notebook.py`. Loads committed artefacts by "
        "default; training, near-duplicate re-hash, full-batch inference, "
        "threshold re-tuning and the Gradio launch sit behind explicit flags.",
        "- **run_paveguard.bat** - Windows launcher that starts the demo "
        "through WSL (validated distro/project path, opens "
        "`http://127.0.0.1:7860`).",
        "- **run_paveguard.sh** - Linux/WSL launcher that validates the "
        "project, virtual environment, model and threshold files, then starts "
        "`app/app.py` preserving exit codes.",
        "- **README.md** - setup, usage, configuration and troubleshooting for "
        "the whole repository, including both launchers.",
        "- **requirements.txt** - the pinned Python environment.",
        "- **F2024AI046_CCP_AI335.pdf** - the CCP report under the official "
        "`LeaderRegID_CCP_AI335` filename convention.",
        "- **MANIFEST.md** - this file.",
        "",
        "> The ZIP is a deliverables package, not a standalone runnable copy: "
        "the notebook and launchers need the full repository (`src/`, "
        "`models/`, `reports/`, `app/`). See README.md section 5 for setup.",
        "",
        "## Validation evidence (23 Dec 2026)",
        "",
        VALIDATION,
        "## Exclusions",
        "",
        "`.venv/`, `.git/`, `data/raw/` (2.9 GB), `__pycache__/`, "
        "`.pytest_cache/`, notebook checkpoints, temporary files, and the "
        "superseded `F2024AI046_CCP_AI335_slides.pdf` (replaced by the new "
        "`.pptx`). No repository file was deleted to build this package.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ZIP_PATH)
    args = parser.parse_args()

    # --- 1. verify every source entry exists and is non-empty ---------------
    # (the manifest does not exist yet on the first run - it is written next)
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    for source, zip_name in ENTRIES:
        if zip_name == "MANIFEST.md":
            continue
        path = REPO_ROOT / source
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(source)
            continue
        rows.append({
            "source": source,
            "zip_name": zip_name,
            "bytes": path.stat().st_size,
            "sha256": sha256_of(path),
        })
    if missing:
        print("ERROR: missing or empty deliverable entries:")
        for item in missing:
            print(f"  - {item}")
        return 1

    # --- 2. write the manifest (it is itself an entry) ----------------------
    MANIFEST_PATH.write_text(build_manifest(rows, zip_size=None), encoding="utf-8")
    rows.append({
        "source": "deliverables/MANIFEST.md",
        "zip_name": "MANIFEST.md",
        "bytes": MANIFEST_PATH.stat().st_size,
        "sha256": sha256_of(MANIFEST_PATH),
    })

    # --- 3. build the archive ----------------------------------------------
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for row in rows:
            zf.write(REPO_ROOT / str(row["source"]), PREFIX + str(row["zip_name"]))
    zip_size = args.out.stat().st_size

    # --- 4. verify ----------------------------------------------------------
    problems: list[str] = []
    with zipfile.ZipFile(args.out) as zf:
        bad = zf.testzip()
        if bad is not None:
            problems.append(f"corrupt member: {bad}")
        names = zf.namelist()
        for name in names:
            if any(frag in name for frag in FORBIDDEN):
                problems.append(f"forbidden entry: {name}")
            if not name.startswith(PREFIX):
                problems.append(f"entry outside prefix: {name}")
        if len(names) != len(rows):
            problems.append(
                f"entry count {len(names)} != expected {len(rows)}"
            )
        for info in zf.infolist():
            if info.file_size == 0:
                problems.append(f"empty entry: {info.filename}")

    digest = sha256_of(args.out)
    print(f"manifest : {MANIFEST_PATH} ({MANIFEST_PATH.stat().st_size:,} bytes)")
    print(f"zip      : {args.out} ({zip_size:,} bytes)")
    print(f"sha256   : {digest}")
    print(f"entries  : {len(rows)}")
    for row in rows:
        print(f"  {PREFIX}{row['zip_name']:<46} {row['bytes']:>10,} bytes")
    if problems:
        print("\nVERIFICATION FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nzipfile.testzip(): None (all members OK); exclusions verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
