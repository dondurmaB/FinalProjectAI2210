"""Random search over LightGBM hyperparameters; one trial per call.

    python -m src.tune_lgbm --trial 3        # one Slurm array task per trial on the cluster

Hyperparameters are the settings we choose before training, such as the size of the trees. Random search
tries a fixed number of random combinations and keeps the best one. Trying every combination would be far
too expensive: the four lists in SEARCH_SPACE alone give 4 * 5 * 3 * 3 = 180, before choosing lambda_l2.

* 24 trials, logged as E032-E055. Trial 0 is the default configuration (the same as E014), so the search
  always has the defaults to compare with; the other 23 are drawn from SEARCH_SPACE with a fixed seed.
* The learning rate stays at 0.1 during the search, because a smaller one needs many more trees. The
  chosen configuration was refitted afterwards with learning rate 0.03 (E056, DECISIONS #21).
* Every trial uses all features and all training rows.

How the winner is chosen: by the *inner-validation* score, i.e. on the 10% of the training systems that
are also used for early stopping in each fold. The frozen validation folds only report scores. If we
picked the trial with the best score on those folds, that score would be partly luck (the best of 24
noisy numbers looks better than it is) and no longer an honest estimate.

Each trial writes only experiments/runs/<exp_id>.json, so trials can run in parallel;
notebooks/03b_lightgbm_tuning.ipynb adds the log rows and compares the trials.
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
FIRST_ID = 32  # trial 0 is E032, trial 1 is E033, ...
# What is searched. A list means "pick one of these values". See DEFAULT_PARAMS in src/models/lgbm.py for
# the meaning of each setting.
SEARCH_SPACE = {
    "num_leaves": [15, 31, 63, 127],                 # more leaves = more complex trees
    "min_data_in_leaf": [50, 100, 200, 500, 1000],   # more rows per leaf = more careful trees
    "feature_fraction": [0.5, 0.7, 0.9],
    "bagging_fraction": [0.6, 0.8, 1.0],
    "lambda_l2": "log-uniform 0.1-10",               # only a description; drawn in sample_configs
}


def trial_id(i: int) -> str:
    """Experiment id of search trial i: trial_id(0) == "E032", trial_id(23) == "E055"."""
    return f"E{FIRST_ID + i:03d}"


def sample_configs(n: int = N_TRIALS, seed: int = SEED) -> list:
    """The configurations of all trials: a list of n dicts {hyperparameter: value}.

    Trial 0 has the default values; the others are distinct random draws from SEARCH_SPACE. The random
    generator starts from a fixed seed, so every call returns the same list. That is why each Slurm task
    can build the whole list on its own and simply take entry number i.
    """
    rng = np.random.default_rng(seed)
    configs = [{k: DEFAULT_PARAMS[k] for k in SEARCH_SPACE}]
    while len(configs) < n:
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in SEARCH_SPACE.items() if isinstance(v, list)}
        # Log-uniform: draw the exponent evenly from -1..1, so 0.1-1 is as likely as 1-10. Drawing the value
        # itself evenly from 0.1-10 would give a penalty below 1 only about 9% of the time.
        cfg["lambda_l2"] = round(float(10 ** rng.uniform(-1, 1)), 3)
        if cfg not in configs:  # skip a draw that repeats an earlier trial
            configs.append(cfg)
    return configs


def run_trial(i: int, table=None, splits=None) -> dict:
    """Cross-validate trial i on the 5 folds, write its run JSON and return its log row.

    table: the feature table (src.features.feature_table), splits: the frozen folds and cutoffs. Both are
    built or loaded here if not given; passing them in saves time when several trials run in one process.
    """
    if table is None:
        table = feature_table(load_train())
    if splits is None:
        splits = load_splits()
    cfg = sample_configs()[i]
    cols = group_columns(table.columns, FEATURE_GROUPS)
    records = []  # filled by lgbm_fit_predict: one entry per fold (best iteration, inner score, ...)
    res = run_cv(lgbm_fit_predict(cols, CATEGORICAL_FEATURES, params=cfg, records=records), table, splits)
    # c: scores at the frozen test-like cutoffs (reported). a: scores at all positions. inner: the score of
    # each fold on its inner-validation rows, the one used to choose the winner.
    c, a = res["cutoff"], res["all_positions"]
    inner = {r["fold"]: r["inner_val_logloss"] for r in records}
    row = write_run_json({
        "exp_id": trial_id(i), "model": "lightgbm",
        "features": "+".join(FEATURE_GROUPS) + f" ({len(cols)} cols)",
        "validation": f"{LGBM_VALIDATION}; train on all positions",
        # The full set of parameters: the defaults, overwritten by this trial's values, plus the settings of the
        # training procedure. Entries that do not describe the model (e.g. number of threads) are left out.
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
