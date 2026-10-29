#!/bin/bash
# GPU driver check, to choose the torch build. Requests one GPU for at most 10 minutes.
#SBATCH --job-name=ef-gpu-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvidia-smi | head -5
python -c "import torch; print('torch', torch.__version__, 'built for CUDA', torch.version.cuda, '| cuda available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
