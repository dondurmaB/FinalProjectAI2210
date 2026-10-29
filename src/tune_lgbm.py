"""Bounded random search over LightGBM hyperparameters; one trial per call.

    python -m src.tune_lgbm --trial 3        # one Slurm array task per trial on the cluster

24 trials (E032-E055); trial 0 is the default configuration (same as E014), the other 23 are drawn
from SEARCH_SPACE with a fixed seed. Learning rate stays 0.1 during the search; all features; all
training rows. Selection uses the *inner-validation* score (the early-stopping split inside each
training fold), so the frozen validation folds are used only to report scores. Each trial writes
only experiments/runs/<exp_id>.json; notebooks/03b_lightgbm_tuning.ipynb adds the log rows.
"""
import argparse
import warnings

import numpy as np

from src.data import load_train
from src.evaluation import run_cv
from src.experiment_log import write_run_json
from src.features import CATEGORICAL_FEATURES, FEATURE_GROUPS, feature_table, group_columns
from src.models.lgbm import DEFAULT_PARAMS, LGBM_VALIDATION, lgbm_fit_predict
from src.validation import SEED, load_splits

N_TRIALS = 24
FIRST_ID = 32
SEARCH_SPACE = {
    "num_leaves": [15, 31, 63, 127],
    "min_data_in_leaf": [50, 100, 200, 500, 1000],
    "feature_fraction": [0.5, 0.7, 0.9],
    "bagging_fraction": [0.6, 0.8, 1.0],
    "lambda_l2": "log-uniform 0.1-10",
}


def trial_id(i: int) -> str:
    return f"E{FIRST_ID + i:03d}"


def sample_configs(n: int = N_TRIALS, seed: int = SEED) -> list:
    """Trial 0 = defaults; then distinct random draws from SEARCH_SPACE."""
    rng = np.random.default_rng(seed)
    configs = [{k: DEFAULT_PARAMS[k] for k in SEARCH_SPACE}]
    while len(configs) < n:
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in SEARCH_SPACE.items() if isinstance(v, list)}
        cfg["lambda_l2"] = round(float(10 ** rng.uniform(-1, 1)), 3)
        if cfg not in configs:
            configs.append(cfg)
    return configs


def run_trial(i: int, table=None, splits=None) -> dict:
    if table is None:
        table = feature_table(load_train())
    if splits is None:
        splits = load_splits()
    cfg = sample_configs()[i]
    cols = group_columns(table.columns, FEATURE_GROUPS)
    records = []
    res = run_cv(lgbm_fit_predict(cols, CATEGORICAL_FEATURES, params=cfg, records=records), table, splits)
    c, a = res["cutoff"], res["all_positions"]
    inner = {r["fold"]: r["inner_val_logloss"] for r in records}
    row = write_run_json({
        "exp_id": trial_id(i), "model": "lightgbm",
        "features": "+".join(FEATURE_GROUPS) + f" ({len(cols)} cols)",
        "validation": f"{LGBM_VALIDATION}; train on all positions",
        "hyperparameters": {**{k: v for k, v in DEFAULT_PARAMS.items() if k not in ("num_class", "verbosity", "num_threads")},
                            **cfg, "train_fraction": 1.0, "early_stopping_rounds": 50, "inner_val_frac": 0.1},
        "val_logloss": a["mean"], "val_logloss_testlike": c["mean"], "val_testlike_std": c["std"],
        "test_logloss": "", "notes": f"hyperparameter search trial {i}" + (" (defaults)" if i == 0 else ""),
    }, details={"trial": i, "config": cfg, "cutoff_per_fold": c["per_fold"], "all_positions_per_fold": a["per_fold"],
                "inner_val_logloss_per_fold": inner, "inner_val_logloss_mean": float(np.mean(list(inner.values()))),
                "best_iteration_per_fold": {r["fold"]: r["best_iteration"] for r in records},
                "seconds": res["seconds"]})
    print(f"{row['exp_id']} trial {i} {cfg}: inner {np.mean(list(inner.values())):.4f} | cutoffs {c['mean']:.4f} "
          f"± {c['std']:.4f} | {res['seconds']:.0f}s")
    return row


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # NaN arithmetic at sequence starts is intended
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, required=True)
    run_trial(parser.parse_args().trial)
