#!/usr/bin/env bash
# PaveGuard — Linux / WSL launcher for the Gradio demo.
#
# Validates the project directory, the virtual environment and the frozen
# model artefacts, then starts app/app.py. Every failure prints a specific,
# actionable message and exits with a documented code (see below).
#
# Usage:
#   ./run_paveguard.sh                 # validate + start the demo
#   ./run_paveguard.sh --check         # validate only, do not start
#   PAVEGUARD_PROJECT_DIR=/path ./run_paveguard.sh
#
# Exit codes:
#   0  success (or all checks passed with --check)
#   2  project directory not found / does not look like the PaveGuard repo
#   3  virtual environment missing (.venv/bin/python)
#   4  frozen model artefacts missing (models/model.keras or thresholds)
#   5  Python environment broken (imports fail / pip check fails)
#   6  demo app missing (app/app.py)
#   *  the app's own exit code is preserved when the server stops

set -u

# --- locate the project directory ------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PAVEGUARD_PROJECT_DIR:-$SCRIPT_DIR}"
CHECK_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    -h|--help)
      sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument '$arg' (supported: --check, --help)" >&2
      exit 2
      ;;
  esac
done

fail() {
  # fail <exit-code> <headline> <detail...>
  local code="$1"; shift
  echo "" >&2
  echo "ERROR: $1" >&2
  shift
  for line in "$@"; do echo "  $line" >&2; done
  exit "$code"
}

echo "PaveGuard launcher"
echo "  project : $PROJECT_DIR"

# --- 1. project directory ---------------------------------------------------
if [ ! -d "$PROJECT_DIR" ]; then
  fail 2 "project directory not found: $PROJECT_DIR" \
       "Set PAVEGUARD_PROJECT_DIR to the PaveGuard repository root," \
       "or run this script from inside the repository."
fi
if [ ! -f "$PROJECT_DIR/app/app.py" ] || [ ! -d "$PROJECT_DIR/src/paveguard" ]; then
  fail 2 "not a PaveGuard repository: $PROJECT_DIR" \
       "Expected to find app/app.py and src/paveguard/ here." \
       "Set PAVEGUARD_PROJECT_DIR to the correct repository root."
fi

# --- 2. virtual environment -------------------------------------------------
PY="$PROJECT_DIR/.venv/bin/python"
if [ ! -x "$PY" ]; then
  fail 3 "virtual environment missing: $PY" \
       "Create it and install the pinned dependencies:" \
       "  cd \"$PROJECT_DIR\"" \
       "  python3 -m venv .venv" \
       "  .venv/bin/pip install -r requirements.txt"
fi

# --- 3. frozen model artefacts ----------------------------------------------
for f in "models/model.keras" "models/thresholds.json" "models/model_metadata.json"; do
  if [ ! -f "$PROJECT_DIR/$f" ]; then
    fail 4 "frozen model artefact missing: $f" \
         "The demo refuses to start without the selected model." \
         "Restore it from the repository (it is committed), or rebuild it with:" \
         "  .venv/bin/python scripts/export_selected_model.py"
  fi
done

# --- 4. demo app ------------------------------------------------------------
if [ ! -f "$PROJECT_DIR/app/app.py" ]; then
  fail 6 "demo entry point missing: app/app.py" \
       "The repository looks incomplete; re-clone or restore app/app.py."
fi

# --- 5. quick environment sanity check --------------------------------------
if ! "$PY" -c "import gradio, tensorflow, PIL" >/dev/null 2>&1; then
  fail 5 "Python environment is missing required packages" \
       "gradio / tensorflow / pillow failed to import." \
       "Install the pinned requirements:" \
       "  \"$PY\" -m pip install -r \"$PROJECT_DIR/requirements.txt\""
fi

echo "  python  : $("$PY" -c 'import sys; print(sys.version.split()[0])')"
echo "  checks  : OK (project, venv, model, thresholds, app, imports)"

if [ "$CHECK_ONLY" -eq 1 ]; then
  echo "--check requested: not starting the server."
  exit 0
fi

# --- 6. start the demo ------------------------------------------------------
echo ""
echo "Starting the PaveGuard demo -> http://127.0.0.1:7860"
echo "Press Ctrl+C to stop."
echo ""
cd "$PROJECT_DIR" || exit 2
exec "$PY" app/app.py
