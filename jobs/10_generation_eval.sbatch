#!/bin/bash
# Rollouts and diagnostics of the fold-0 generators (PLAN §6) on CPU:
#   sbatch jobs/10_generation_eval.sbatch --run E120 --run E121 --sweep E120
#SBATCH --job-name=ef-generation-eval
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.generate --fold 0 "$@"
