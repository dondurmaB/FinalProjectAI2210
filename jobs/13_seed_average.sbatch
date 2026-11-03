#!/bin/bash
# Seed averaging of the sequence finals (src/seed_average.py), then the ensembles with seed-averaged
# GRU and Transformer (src/ensemble.py --tag seedavg), compared fold by fold with the per-seed ensembles.
#   sbatch jobs/13_seed_average.sbatch
#SBATCH --job-name=ef-seedavg
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
source jobs/env.sh
python -m pytest -q tests/test_ensemble.py
python -m src.seed_average E082 E113  # both ways of averaging seeds (DECISIONS #44)
python -m src.ensemble --member LightGBM=E056 --member GRU=E082:T:logavg --member Transformer=E113:T:logavg --tag seedavg
python - <<'PY'
import pandas as pd
from src.ensemble import TABLES
from src.evaluation import paired_delta
old, new = (pd.read_csv(TABLES / f) for f in ("ensemble.csv", "ensemble_seedavg.csv"))
folds = [c for c in old if c.startswith("fold ")]
for _, r in new.iterrows():  # each seed-averaged combination vs the same combination with per-seed members
    o = old[(old["members"] == r["members"]) & (old["method"] == r["method"])].iloc[0]
    d = paired_delta(dict(enumerate(o[folds])), dict(enumerate(r[folds])))
    print(f"{r['members']}, {r['method']}: {o['CV log loss']:.4f} -> {r['CV log loss']:.4f}, "
          f"Δ {d['delta']:+.4f} ± {d['delta_std']:.4f} ({d['same_sign_folds']}/{d['n_folds']})")
PY
