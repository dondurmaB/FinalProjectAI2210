#!/bin/bash
# LightGBM hyperparameter search: one array task per trial (src/tune_lgbm.py). The ws-ia QOS allows
# 24 CPUs and 2 running jobs per user, so 2 tasks x 12 CPUs run at a time.
# Approved budget: 24 configs on all rows, ~60-100 CPU-hours. Then submit jobs/03b_lgbm_tuning.sbatch.
#SBATCH --job-name=ef-lgbm-search
#SBATCH --partition=ws-ia
#SBATCH --array=0-23%2
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
source jobs/env.sh
python -m src.tune_lgbm --trial "$SLURM_ARRAY_TASK_ID"
