#!/usr/bin/env bash
# Use the active Python environment and keep new outputs separate from the supplied results.
set -euo pipefail
cd "$(dirname "$0")"
export EVENTFLOW_OUTPUT_DIR="${EVENTFLOW_OUTPUT_DIR:-$PWD/outputs}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$EVENTFLOW_OUTPUT_DIR/.matplotlib}"
mkdir -p "$EVENTFLOW_OUTPUT_DIR"
if [ $# -eq 0 ]; then
    exec bash ./run_all.sh checksums tests
elif [ "$*" = all ]; then
    exec bash ./run_all.sh
else
    exec bash ./run_all.sh "$@"
fi
