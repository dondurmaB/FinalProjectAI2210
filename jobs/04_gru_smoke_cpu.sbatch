#!/bin/bash
# GRU pipeline check on CPU (no GPU): data preparation, one epoch on fold 0 twice, bitwise repeatability.
# Nothing is logged. At most 8 CPUs x 30 min = 4 CPU-hours.
#SBATCH --job-name=ef-gru-smoke-cpu
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.train_seq --config configs/gru.yaml --smoke
