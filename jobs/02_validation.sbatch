#!/bin/bash
#SBATCH --job-name=ef-02-validation
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
bash run_all.sh validation
