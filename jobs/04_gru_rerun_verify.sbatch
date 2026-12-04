#!/bin/bash
# Reruns logged GRU runs to save their predictions (cutoff + inner validation), requiring the logged
# per-seed, per-fold scores exactly; nothing is logged:  sbatch jobs/04_gru_rerun_verify.sbatch E082
# Needs the owner's OK (GPU job; E082 takes about 26 GPU-minutes).
#SBATCH --job-name=ef-gru-rerun-verify
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.train_seq --config configs/gru.yaml --verify $(printf -- '--run %s ' "$@")
