#!/bin/bash
# One group of run_all.sh stages as a job of the chain (jobs/run_all_chain.py sets the partition and
# resources):  sbatch [resources] jobs/stage.sbatch STAGE ...
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
bash run_all.sh "$@"
