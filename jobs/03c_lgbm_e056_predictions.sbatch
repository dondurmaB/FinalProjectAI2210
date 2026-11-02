#!/bin/bash
# Refits E056 (final LightGBM) to save its cutoff predictions for the error analysis (notebook 06);
# checks the refit's per-fold scores against the logged ones. Same resources as the original fit
# (jobs/03b_lgbm_tuning.sbatch: 16 CPUs, ~72 min). Needs the owner's OK (~19 CPU-hours).
#SBATCH --job-name=ef-03c-lgbm-e056-pred
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.refit_lgbm
