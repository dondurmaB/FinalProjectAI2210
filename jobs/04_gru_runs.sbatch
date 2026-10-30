#!/bin/bash
# Named GRU runs from configs/gru.yaml, in order:  sbatch jobs/04_gru_runs.sbatch E082 E083 ...
# Needs the owner's OK (GPU job).
#SBATCH --job-name=ef-gru-runs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.train_seq --config configs/gru.yaml --skip-done $(printf -- '--run %s ' "$@")
