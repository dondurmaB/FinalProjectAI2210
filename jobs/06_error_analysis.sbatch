#!/bin/bash
# Executes notebooks/06_error_analysis.ipynb (E082 error analysis; reads saved predictions only, ~1 min).
#SBATCH --job-name=ef-06-error-analysis
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
bash run_all.sh error_analysis
