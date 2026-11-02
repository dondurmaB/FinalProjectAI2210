#!/bin/bash
# Named generator runs from configs/generator.yaml, in order:  sbatch jobs/09_generator_runs.sbatch E120 E121
# Saves each fold's weights to outputs/models/ for sampling. Needs the owner's OK (GPU job).
#SBATCH --job-name=ef-generator-runs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.train_seq --config configs/generator.yaml --skip-done $(printf -- '--run %s ' "$@")
