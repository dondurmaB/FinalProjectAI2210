#!/bin/bash
# Transformer random search on fold 0: the 24 trials of configs/transformer.yaml (E089-E112), one after
# the other on one GPU. --skip-done: a resubmission continues after a timeout. Needs the owner's OK (GPU job).
#SBATCH --job-name=ef-transformer-search
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.train_seq --config configs/transformer.yaml --skip-done $(for i in $(seq 0 23); do printf -- '--trial %d ' "$i"; done)
