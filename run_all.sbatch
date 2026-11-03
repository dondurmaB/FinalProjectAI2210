#!/bin/bash
# The full pipeline on the cluster: sbatch run_all.sbatch [stage ...]   (see run_all.sh)
#SBATCH --job-name=ef-run-all
# One job for everything (~16 h): the sequence stages need the GPU, so the whole run holds it.
# Starts only from an empty outputs/ (rsync and commit the previous results, then empty it yourself),
# so no stale file can feed a later stage. Needs the owner's OK.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=30:00:00
#SBATCH --output=logs/%x-%j.out
if [ $# -eq 0 ] && [ -n "$(ls -A "${SLURM_SUBMIT_DIR:?}/outputs" 2>/dev/null)" ]; then
    echo "outputs/ is not empty: the full run starts from an empty outputs/" >&2
    exit 1
fi
source jobs/env.sh
bash run_all.sh "$@"
