#!/usr/bin/env bash
# Regenerate every reported result from the raw CSVs, stopping at the first error.
#   ./run_all.sh                  all stages in order
#   ./run_all.sh validation       one or more named stages
# Expects the Python environment from requirements.txt to be active.
set -euo pipefail
cd "$(dirname "$0")"
STAGES=(checksums tests eda validation lightgbm)

run_notebook() {
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/$1.ipynb"
}
stage_checksums() {
    if command -v sha256sum >/dev/null; then (cd data && sha256sum -c CHECKSUMS.sha256)
    else (cd data && shasum -a 256 -c CHECKSUMS.sha256); fi
}
stage_tests()      { python -m pytest -q tests; }
stage_eda()        { run_notebook 01_eda; }
stage_validation() { run_notebook 02_validation; }
stage_lightgbm()   { run_notebook 03_lightgbm; }

if [ $# -eq 0 ]; then set -- "${STAGES[@]}"; fi
for stage in "$@"; do
    echo "=== $stage ($(date '+%F %T'))"
    "stage_$stage"
done
echo "=== done ($(date '+%F %T'))"
