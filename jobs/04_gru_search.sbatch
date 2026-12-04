#!/bin/bash
# GRU random search on fold 0: the 24 trials of configs/gru.yaml (E058-E081), one after the other on
# one GPU (the gpu QOS allows 1 GPU per user). --skip-done: a resubmission continues after a timeout.
# Needs the owner's OK (GPU job).
#SBATCH --job-name=ef-gru-search
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.train_seq --config configs/gru.yaml --skip-done $(for i in $(seq 0 23); do printf -- '--trial %d ' "$i"; done)
