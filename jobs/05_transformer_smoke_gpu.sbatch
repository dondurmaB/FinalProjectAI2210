#!/bin/bash
# Transformer pipeline check on one GPU: the sequence-model tests, then 2 epochs on fold 0, twice
# deterministic and once not (repeatability and the cost of determinism), epoch timing. Nothing is
# logged. Needs the owner's OK (GPU job).
#SBATCH --job-name=ef-transformer-smoke-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m pytest -q tests/test_seq_model.py
python -m src.train_seq --config configs/transformer.yaml --smoke
