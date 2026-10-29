#!/bin/bash
# The full pipeline on the cluster: sbatch run_all.sbatch [stage ...]   (see run_all.sh)
#SBATCH --job-name=ef-run-all
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
bash run_all.sh "$@"
