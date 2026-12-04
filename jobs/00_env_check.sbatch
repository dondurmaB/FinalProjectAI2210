#!/bin/bash
# Fresh-environment check: data checksums, clean install of requirements.txt, imports, unit tests.
#SBATCH --job-name=ef-env-check
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m pip check
python -c "import numpy, pandas, sklearn, lightgbm, scipy, matplotlib, yaml, torch; print('imports ok | torch', torch.__version__, '| lightgbm', lightgbm.__version__)"
bash run_all.sh checksums tests
