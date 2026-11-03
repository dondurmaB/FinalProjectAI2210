"""LightGBM multiclass model on engineered history features, as a run_cv adapter.

Per fold, the training-fold systems are split again (grouped by sequence_id) into an inner-train
part and an inner-validation part. Early stopping looks only at the inner-validation part, scored at
test-like positions, so fold k's validation set is used for nothing but the reported score.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.calibration import fit_temperature
from src.features import EVENTS
from src.validation import MAX_PREFIX, MIN_PREFIX, N_CUTOFFS, SEED

LGBM_VALIDATION = (f"5-fold GroupKFold (seed {SEED}); {N_CUTOFFS} frozen cutoffs/system, prefix {MIN_PREFIX}-{MAX_PREFIX} "
                   f"matched to test (data/splits/folds_cutoffs.csv); early stopping on inner 10% of training-fold "
                   f"systems at prefix {MIN_PREFIX}-{MAX_PREFIX}")

# LightGBM's own defaults (learning rate 0.1, 31 leaves) plus mild regularisation; tuned later.
DEFAULT_PARAMS = {
    "objective": "multiclass",
    "num_class": len(EVENTS),
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_bin": 255,
    "num_threads": 0,
    "verbosity": -1,
}


def inner_split(train_rows: pd.DataFrame, inner_frac: float, seed: int):
    """Boolean masks (inner_train, inner_val) over train_rows, grouped by sequence_id."""
    ids = np.sort(train_rows["sequence_id"].unique())
    rng = np.random.default_rng(seed)
    inner_ids = rng.choice(ids, size=int(round(inner_frac * len(ids))), replace=False)
    is_inner = train_rows["sequence_id"].isin(inner_ids).to_numpy()
    return ~is_inner, is_inner


def lgbm_fit_predict(feature_cols, categorical_cols, params=None, train_fraction=1.0, inner_frac=0.1,
                     max_rounds=5000, early_stopping_rounds=50, seed=SEED, records=None, fit_temp=False,
                     inner_preds=None, save_models=None):
    """Adapter for src.evaluation.run_cv.

    train_fraction < 1 subsamples the inner-train rows (seeded), to keep ablations affordable.
    Each fold appends {fold, best_iteration, inner_val_logloss, n_train, n_inner_val, importance}
    to `records` if a list is given; with fit_temp=True also the temperature fitted on the inner
    validation rows (the returned probabilities stay uncalibrated; see src.calibration).
    With a list as `inner_preds`, each fold also appends its predictions on the inner-validation rows
    (sequence_id, prefix_len, fold, one column per event), e.g. to fit ensemble weights without fold k.
    With a path prefix as `save_models`, each fold's booster is saved to <prefix>_fold<k>.txt, cut at its
    best iteration (src/predict_test.py loads them).
    """
    params = {**DEFAULT_PARAMS, **(params or {}), "seed": seed}
    cats = [c for c in categorical_cols if c in feature_cols]
    label = {e: i for i, e in enumerate(EVENTS)}

    def fit_predict(train_rows, frames, fold=0):
        fold_seed = seed + 1000 * (fold + 1)
        is_train, is_val = inner_split(train_rows, inner_frac, fold_seed)
        prefix = train_rows["event_index"].to_numpy() + 1
        is_val &= (prefix >= MIN_PREFIX) & (prefix <= MAX_PREFIX)  # early-stop on test-like positions
        if train_fraction < 1.0:
            rng = np.random.default_rng(fold_seed + 1)
            is_train &= rng.random(len(train_rows)) < train_fraction
        tr, va = train_rows[is_train], train_rows[is_val]
        dtrain = lgb.Dataset(tr[feature_cols], tr["target"].map(label), categorical_feature=cats, free_raw_data=True)
        dval = lgb.Dataset(va[feature_cols], va["target"].map(label), categorical_feature=cats, reference=dtrain)
        booster = lgb.train(params, dtrain, num_boost_round=max_rounds, valid_sets=[dval], valid_names=["inner_val"],
                            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
        temperature = None
        if fit_temp:
            inner_proba = booster.predict(va[feature_cols], num_iteration=booster.best_iteration)
            temperature = fit_temperature(inner_proba, va["target"].map(label).to_numpy())
        if records is not None:
            records.append({"temperature": temperature,
                "fold": fold, "best_iteration": booster.best_iteration,
                "inner_val_logloss": booster.best_score["inner_val"]["multi_logloss"],
                "n_train": len(tr), "n_inner_val": len(va),
                "importance": dict(zip(feature_cols, booster.feature_importance("gain").tolist())),
            })
        if inner_preds is not None:
            p = booster.predict(va[feature_cols], num_iteration=booster.best_iteration)
            inner_preds.append(pd.concat([pd.DataFrame({"sequence_id": va["sequence_id"].to_numpy(),
                                                        "prefix_len": va["event_index"].to_numpy() + 1, "fold": fold}),
                                          pd.DataFrame(p / p.sum(axis=1, keepdims=True), columns=EVENTS)], axis=1))
        if save_models is not None:
            booster.save_model(f"{save_models}_fold{fold}.txt", num_iteration=booster.best_iteration)
        probas = [booster.predict(f[feature_cols], num_iteration=booster.best_iteration) for f in frames]
        return EVENTS, [p / p.sum(axis=1, keepdims=True) for p in probas]

    return fit_predict
