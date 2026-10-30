#!/bin/bash
# GRU pipeline check on one GPU: one epoch on fold 0 twice, bitwise repeatability, epoch timing.
# Nothing is logged. Needs the owner's OK (GPU job).
#SBATCH --job-name=ef-gru-smoke-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -m src.train_seq --config configs/gru.yaml --smoke
