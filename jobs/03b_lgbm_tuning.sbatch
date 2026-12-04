#!/bin/bash
# Aggregates the search, refits the chosen config at learning rate 0.03, temperature scaling.
#SBATCH --job-name=ef-03b-lgbm-tuning
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
bash run_all.sh lgbm_tuning
