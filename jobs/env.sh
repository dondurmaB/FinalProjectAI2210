# Sourced by every cluster job (run_all.sbatch and jobs/*.sbatch); submit from the repo root.
# Builds .venv from requirements.txt on first use or when requirements.txt changes, then activates it.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit jobs from the repo root}"

stamp=.venv/.requirements.sha
want=$(sha256sum requirements.txt | cut -d' ' -f1)
if [ ! -f "$stamp" ] || [ "$(cat "$stamp")" != "$want" ]; then
    if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
        echo "The venv is missing or out of date; run jobs/00_env_check.sbatch first (array tasks must not build it in parallel)." >&2
        exit 1
    fi
    # The cluster's python3 has no ensurepip, so the venv is created without pip and the
    # system pip installs pip into it first.
    python3 -m venv --without-pip .venv
    python3 -m pip --python .venv/bin/python install --quiet --upgrade pip
    .venv/bin/python -m pip install --quiet -r requirements.txt
    echo "$want" > "$stamp"
fi
source .venv/bin/activate

# Keep every thread pool inside the CPUs Slurm gave us (LightGBM/BLAS default to all cores of the node).
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" \
       MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1
# Outputs go to the git-ignored outputs/ folder, so the cluster's checkout stays clean and `git pull` always
# works. On the laptop: rsync -a mbzuai-hpc:FinalProjectAI2210/outputs/ ./ and commit there.
export EVENTFLOW_OUTPUT_DIR="$PWD/outputs"
echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | cpus ${SLURM_CPUS_PER_TASK:-?} | commit $(git rev-parse --short HEAD) | $(python --version)"
