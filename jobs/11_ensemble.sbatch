#!/bin/bash
# Ensembles of the final models, weights fitted on inner-validation predictions (src/ensemble.py):
#   sbatch jobs/11_ensemble.sbatch --member LightGBM=E056 --member GRU=E082:T --member Transformer=E113:T
#SBATCH --job-name=ef-ensemble
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.ensemble "$@"
