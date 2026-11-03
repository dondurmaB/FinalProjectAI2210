#!/bin/bash
# Transformer second round (DECISIONS #46): the 24 fold-0 trials of configs/transformer_round2.yaml
# (E122-E145), one after the other on one GPU. --skip-done: a resubmission continues after a timeout.
# Needs the owner's OK (GPU job). Then E146, the winner on 5 folds x 3 seeds, with --save-models.
#SBATCH --job-name=ef-transformer-r2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.train_seq --config configs/transformer_round2.yaml --skip-done $(for i in $(seq 0 23); do printf -- '--trial %d ' "$i"; done)
