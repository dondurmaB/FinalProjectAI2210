"""LightGBM on the engineered history features (the classical model), as a run_cv adapter.

LightGBM is gradient boosting with decision trees: it builds many small trees one after another,
and each new tree corrects the mistakes of the trees before it. For 14 classes it grows one tree per
class in every round, and a softmax turns the 14 scores into probabilities.

The number of rounds is chosen by early stopping: keep adding trees while the log loss on held-out
data improves, and stop after `early_stopping_rounds` rounds without improvement. To keep fold k's
validation systems untouched, the held-out data comes from the training folds: per fold, the training
systems are split again (grouped by sequence_id) into an inner-train part (90%) and an
inner-validation part (10%), and early stopping only looks at test-like positions (prefix 90-220) of
the inner-validation part.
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

# LightGBM's own defaults (learning rate 0.1, 31 leaves) plus mild regularisation; tuned later
# (src/tune_lgbm.py).
DEFAULT_PARAMS = {
    "objective": "multiclass",
    "num_class": len(EVENTS),
    "learning_rate": 0.1,      # how much each new tree is allowed to change the prediction
    "num_leaves": 31,          # size (complexity) of each tree
    "min_data_in_leaf": 100,   # a leaf needs at least this many rows: avoids fitting noise
    "feature_fraction": 0.8,   # each tree sees a random 80% of the features...
    "bagging_fraction": 0.8,   # ...and a random 80% of the rows
    "bagging_freq": 1,
    "lambda_l2": 1.0,          # L2 penalty on the leaf values
    "max_bin": 255,
    "num_threads": 0,          # 0 = LightGBM's default number of threads
    "verbosity": -1,
}


def inner_split(train_rows: pd.DataFrame, inner_frac: float, seed: int):
    """Boolean masks (inner_train, inner_val) over train_rows: a random `inner_frac` of the systems
    goes to inner validation, with all of their rows (grouped by sequence_id)."""
    ids = np.sort(train_rows["sequence_id"].unique())
    rng = np.random.default_rng(seed)
    inner_val_ids = rng.choice(ids, size=int(round(inner_frac * len(ids))), replace=False)
    is_inner_val = train_rows["sequence_id"].isin(inner_val_ids).to_numpy()
    return ~is_inner_val, is_inner_val


def lgbm_fit_predict(feature_cols, categorical_cols, params=None, train_fraction=1.0, inner_frac=0.1,
                     max_rounds=5000, early_stopping_rounds=50, seed=SEED, records=None, fit_temp=False,
                     inner_preds=None, save_models=None):
    """Returns a fit_predict(train_rows, frames, fold) function for src.evaluation.run_cv.

    Options:
    * train_fraction < 1 trains on a seeded random part of the inner-train rows (cheaper ablations).
    * records: a list; each fold appends {temperature, fold, best_iteration, inner_val_logloss,
      n_train, n_inner_val, importance}. With fit_temp=True the temperature fitted on the inner
      validation rows is included (the returned probabilities stay uncalibrated; see src.calibration).
    * inner_preds: a list; each fold appends its predictions on the inner-validation rows
      (sequence_id, prefix_len, fold, one column per event), e.g. to fit ensemble weights without fold k.
    * save_models: a path prefix; each fold's model is saved to <prefix>_fold<k>.txt, cut at its best
      iteration (src/predict_test.py loads them).
    """
    params = {**DEFAULT_PARAMS, **(params or {}), "seed": seed}
    cats = [c for c in categorical_cols if c in feature_cols]
    label = {event: i for i, event in enumerate(EVENTS)}  # event name -> class number 0..13

    def fit_predict(train_rows, frames, fold=0):
        fold_seed = seed + 1000 * (fold + 1)

        # 1. Inner split of the training systems; early stopping uses test-like positions only.
        is_train, is_val = inner_split(train_rows, inner_frac, fold_seed)
        prefix = train_rows["event_index"].to_numpy() + 1
        is_val &= (prefix >= MIN_PREFIX) & (prefix <= MAX_PREFIX)
        if train_fraction < 1.0:
            rng = np.random.default_rng(fold_seed + 1)
            is_train &= rng.random(len(train_rows)) < train_fraction
        train_part, val_part = train_rows[is_train], train_rows[is_val]

        # 2. Train with early stopping on the inner-validation rows.
        dtrain = lgb.Dataset(train_part[feature_cols], train_part["target"].map(label), categorical_feature=cats,
                             free_raw_data=True)
        dval = lgb.Dataset(val_part[feature_cols], val_part["target"].map(label), categorical_feature=cats,
                           reference=dtrain)
        booster = lgb.train(params, dtrain, num_boost_round=max_rounds, valid_sets=[dval], valid_names=["inner_val"],
                            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
        best = booster.best_iteration  # the round with the best inner-validation log loss

        # 3. Optional extras: temperature, a record of the fold, inner-validation predictions, the model.
        temperature = None
        if fit_temp:
            inner_proba = booster.predict(val_part[feature_cols], num_iteration=best)
            temperature = fit_temperature(inner_proba, val_part["target"].map(label).to_numpy())
        if records is not None:
            records.append({
                "temperature": temperature,
                "fold": fold, "best_iteration": best,
                "inner_val_logloss": booster.best_score["inner_val"]["multi_logloss"],
                "n_train": len(train_part), "n_inner_val": len(val_part),
                "importance": dict(zip(feature_cols, booster.feature_importance("gain").tolist())),
            })
        if inner_preds is not None:
            p = booster.predict(val_part[feature_cols], num_iteration=best)
            keys = pd.DataFrame({"sequence_id": val_part["sequence_id"].to_numpy(),
                                 "prefix_len": val_part["event_index"].to_numpy() + 1, "fold": fold})
            inner_preds.append(pd.concat([keys, pd.DataFrame(p / p.sum(axis=1, keepdims=True), columns=EVENTS)], axis=1))
        if save_models is not None:
            booster.save_model(f"{save_models}_fold{fold}.txt", num_iteration=best)

        # 4. Predict every frame. The probabilities already sum to 1 up to rounding; dividing by the
        #    row sum makes that exact enough for the scorer's check.
        probas = [booster.predict(frame[feature_cols], num_iteration=best) for frame in frames]
        return EVENTS, [p / p.sum(axis=1, keepdims=True) for p in probas]

    return fit_predict
