#!/bin/bash
# Named Transformer runs from configs/transformer.yaml, in order:  sbatch jobs/05_transformer_runs.sbatch E113 ...
# Needs the owner's OK (GPU job).
#SBATCH --job-name=ef-transformer-runs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.train_seq --config configs/transformer.yaml --skip-done $(printf -- '--run %s ' "$@")
