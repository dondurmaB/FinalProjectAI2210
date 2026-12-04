#!/bin/bash
# Report tables and figures from the run records (src/report_tables.py); reads files only, ~1 min.
#SBATCH --job-name=ef-report-tables
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m src.report_tables
