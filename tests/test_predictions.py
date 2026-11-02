"""Saved inner-validation predictions (src.models.lgbm, src.train_seq): LightGBM and the sequence models
predict on the same inner-validation rows, so ensemble weights can be fitted on them without fold k."""
import numpy as np
import pandas as pd
import torch

from src.data import load_train
from src.features import CATEGORICAL_FEATURES, EVENTS, FEATURE_GROUPS, feature_table, group_columns
from src.models.lgbm import inner_split, lgbm_fit_predict
from src.seq_data import build_sequence_data
from src.train_seq import INNER_FRAC, positions, train_fold
from src.validation import MAX_PREFIX, MIN_PREFIX, SEED
from tests.test_seq_model import synthetic

FOLD = 2


def sequence_inner_keys(data, train_idx, fold):
    """(sequence_id, prefix_len) of the sequence models' inner-validation positions, as train_fold builds them."""
    rows = pd.DataFrame({"sequence_id": data.ids[train_idx]})
    _, is_va = inner_split(rows, INNER_FRAC, SEED + 1000 * (fold + 1))
    seq, pos = positions(data.lengths, train_idx[is_va], MIN_PREFIX, MAX_PREFIX)
    return set(zip(data.ids[seq], pos + 1))


def test_lightgbm_and_sequence_models_share_inner_validation_rows():
    train = load_train()
    ids = np.random.default_rng(0).choice(np.sort(train["sequence_id"].unique()), 80, replace=False)
    sample = train[train["sequence_id"].isin(ids)].reset_index(drop=True)
    table = feature_table(sample)
    inner = []
    fit = lgbm_fit_predict(group_columns(table.columns, FEATURE_GROUPS), CATEGORICAL_FEATURES,
                           params={"num_threads": 2}, max_rounds=3, early_stopping_rounds=1, inner_preds=inner)
    fit(table, [], fold=FOLD)
    lgbm = inner[0]
    assert (lgbm["fold"] == FOLD).all() and np.allclose(lgbm[EVENTS].sum(axis=1), 1)
    data = build_sequence_data(sample)
    want = sequence_inner_keys(data, np.arange(len(data.ids)), FOLD)
    assert len(want) > 0 and set(zip(lgbm["sequence_id"], lgbm["prefix_len"])) == want


def test_train_fold_returns_its_inner_validation_predictions():
    data = build_sequence_data(synthetic(n_seq=30, min_len=100, max_len=130))
    cfg = {"model": "gru", "window": 256, "inputs": {"categoricals": False, "sensors": False, "time": True, "lgbm_features": False},
           "model_params": {"event_dim": 8, "d_input": 16, "hidden": 16, "layers": 1, "dropout": 0.0},
           "train": {"batch_size": 8, "lr": 0.01, "weight_decay": 0.0, "max_epochs": 1, "patience": 1, "lr_patience": 1,
                     "grad_clip": 1.0, "warmup_steps": 2}}  # warmup as in the Transformer's configuration
    train_idx, val_idx = np.arange(25), np.arange(25, 30)
    res = train_fold(cfg, data, FOLD, 0, train_idx, val_idx, torch.device("cpu"), log=lambda *_: None)
    pred = res["inner_pred"]
    assert set(zip(pred["sequence_id"], pred["prefix_len"])) == sequence_inner_keys(data, train_idx, FOLD)
    seq = data.index_of(pred["sequence_id"].to_numpy())
    y = data.target[seq, pred["prefix_len"].to_numpy() - 1]
    p = pred[EVENTS].to_numpy()[np.arange(len(pred)), y]
    assert np.isclose(-np.log(p).mean(), res["inner_val_logloss"], atol=1e-5)  # the score early stopping saw


def test_a_rerun_must_reproduce_the_logged_scores(monkeypatch):
    import pytest
    import src.train_seq as ts
    per_seed = {0: {"cutoff_per_fold": {0: 1.25, 1: 1.5}, "calibrated_per_fold": {0: 1.2, 1: 1.4}}}
    logged = {"details": {"per_seed": {"0": {"cutoff_per_fold": {"0": 1.25, "1": 1.5},
                                             "calibrated_per_fold": {"0": 1.2, "1": 1.4}}}}}
    monkeypatch.setattr(ts, "load_run", lambda exp_id: logged)
    assert ts.verify_rerun("E000", per_seed, log=lambda *_: None)["identical"]
    per_seed[0]["calibrated_per_fold"][1] += 1e-12
    with pytest.raises(SystemExit):
        ts.verify_rerun("E000", per_seed, log=lambda *_: None)
