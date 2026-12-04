#!/bin/bash
# The full pipeline on the cluster: sbatch run_all.sbatch [stage ...]   (see run_all.sh)
#SBATCH --job-name=ef-run-all
# Named stages only, each group under ~6 h:  sbatch run_all.sbatch validation
# The full run is a chain of jobs, CPU stages on ws-ia and GPU stages on gpu: python3 jobs/run_all_chain.py --mode full
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
if [ $# -eq 0 ]; then
    echo "name the stages; the full run is python3 jobs/run_all_chain.py --mode full" >&2
    exit 1
fi
source jobs/env.sh
bash run_all.sh "$@"
