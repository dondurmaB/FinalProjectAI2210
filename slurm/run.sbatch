#!/bin/bash
# Run any project command on the cluster, e.g.
#   sbatch slurm/run.sbatch python -m src.run_baselines --config configs/baselines.yaml
# Creates .venv from requirements.txt on first use (or when requirements.txt changes).
#SBATCH --job-name=eventflow
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

stamp=.venv/.requirements.sha
want=$(sha256sum requirements.txt | cut -d' ' -f1)
if [ ! -f "$stamp" ] || [ "$(cat "$stamp")" != "$want" ]; then
    # The cluster's python3 has no ensurepip, so the venv is created without pip and the
    # system pip installs pip into it first.
    python3 -m venv --without-pip .venv
    python3 -m pip --python .venv/bin/python install --quiet --upgrade pip
    .venv/bin/python -m pip install --quiet -r requirements.txt
    echo "$want" > "$stamp"
fi
source .venv/bin/activate
export PYTHONUNBUFFERED=1  # stream progress into the log

echo "host $(hostname) | commit $(git rev-parse --short HEAD 2>/dev/null || echo none) | $*"
"$@"
