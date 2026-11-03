"""Dry run of the test-prediction stage (src.predict_test) on tiny synthetic data, without test labels:
final runs save their fold models, the stage reloads them, and the families and ensemble come out as
specified (DECISIONS #45)."""
import numpy as np
import pandas as pd
import pytest
import torch

import src.data
import src.ensemble as ens
import src.predict_test as pt
import src.train_seq as ts
from src.data import add_next_event_target
from src.evaluation import run_cv
from src.features import CATEGORICAL_FEATURES, EVENTS, FEATURE_GROUPS, feature_table, group_columns
from src.models.lgbm import lgbm_fit_predict
from src.seq_data import build_sequence_data
from src.validation import cutoff_examples
from tests.test_seq_model import synthetic

GRU = {"model": "gru", "window": 256, "folds": [0, 1], "seeds": [0, 1],
       "inputs": {"categoricals": True, "sensors": True, "time": True, "lgbm_features": False},
       "model_params": {"event_dim": 8, "cat_dim": 2, "d_input": 16, "hidden": 16, "layers": 1, "dropout": 0.0},
       "train": {"batch_size": 8, "lr": 0.01, "weight_decay": 0.0, "max_epochs": 1, "patience": 1, "lr_patience": 1,
                 "grad_clip": 1.0}}


@pytest.fixture
def final_runs(tmp_path, monkeypatch):
    """A GRU (E901, 2 folds x 2 seeds) and a LightGBM (E902) trained as the final stages do, on synthetic data."""
    for module, name, path in [(ts, "MODEL_DIR", tmp_path / "models"), (ts, "PRED_DIR", tmp_path / "pred"),
                               (ens, "PRED_DIR", tmp_path / "pred")]:
        monkeypatch.setattr(module, name, path)
    monkeypatch.setattr(ts, "log_experiment", lambda *a, **k: None)
    train = synthetic(n_seq=40, min_len=100, max_len=130)
    ids = np.sort(train["sequence_id"].unique())
    splits = pd.DataFrame({"sequence_id": ids, "fold": np.arange(len(ids)) % 2, "prefix_len": 95})
    examples = cutoff_examples(add_next_event_target(train), splits)
    ts.run_experiment("E901", GRU, build_sequence_data(train), splits, examples, torch.device("cpu"),
                      log=lambda *_: None, save_models=True)
    table = feature_table(train)
    inner = []
    res = run_cv(lgbm_fit_predict(group_columns(table.columns, FEATURE_GROUPS), CATEGORICAL_FEATURES, params={"num_threads": 1},
                                  max_rounds=5, early_stopping_rounds=2, inner_preds=inner, save_models=ts.MODEL_DIR / "E902"),
                 table, splits, all_positions=False)
    res["pred"].to_parquet(ts.PRED_DIR / "E902.parquet", index=False)
    pd.concat(inner).to_parquet(ts.PRED_DIR / "E902_inner.parquet", index=False)
    test = synthetic(n_seq=7, seed=5, min_len=90, max_len=110).assign(sequence_id=lambda d: "T" + d["sequence_id"])
    return train, splits, table, test


def config(rule):
    return {"families": {"LightGBM": {"exp": "E902", "temperature": False}, "GRU": {"exp": "E901", "temperature": True}},
            "averaging": rule, "ensemble": {"members": ["LightGBM", "GRU"], "method": "log-probability"}}


def test_saved_models_reproduce_their_cutoff_predictions(final_runs):
    train, splits, table, _ = final_runs
    assert pt.fold_models("E901") == {0: [0, 1], 1: [0, 1]} and pt.fold_models("E902") == {0: [None], 1: [None]}
    cut = pd.read_parquet(ts.PRED_DIR / "E901.parquet")
    data = build_sequence_data(train)
    for (k, s), want in cut.groupby(["fold", "seed"]):
        model, cat, num, ckpt = ts.load_model("E901", k, s, data)
        assert ckpt["temperature"] == want["temperature"].iloc[0]
        seq = data.index_of(want["sequence_id"].to_numpy())
        lp = ts.predict_log_proba(model, cat, num, seq, want["prefix_len"].to_numpy() - 1, 256, data.max_len)
        np.testing.assert_allclose(ts.proba_frame(want["sequence_id"].to_numpy(), want["prefix_len"].to_numpy(), lp)[EVENTS],
                                   want[EVENTS], atol=1e-6)
    lgbm = pd.read_parquet(ts.PRED_DIR / "E902.parquet")
    rows = lgbm[["sequence_id", "prefix_len"]].assign(event_index=lgbm["prefix_len"] - 1).merge(table, how="left")
    for k in (0, 1):
        sel = rows["sequence_id"].map(splits.set_index("sequence_id")["fold"]).to_numpy() == k
        booster = pt.lgb.Booster(model_file=str(ts.MODEL_DIR / f"E902_fold{k}.txt"))
        p = booster.predict(rows.loc[sel, booster.feature_name()])
        np.testing.assert_allclose(p / p.sum(1, keepdims=True), lgbm.loc[sel, EVENTS], atol=1e-12)


@pytest.mark.parametrize("rule", ["probability", "log-probability"])
def test_test_predictions_dry_run(final_runs, monkeypatch, rule):
    train, splits, _, test = final_runs

    def no_labels(*_):
        raise AssertionError("the prediction stage read the test labels")
    monkeypatch.setattr(src.data, "load_test_labels", no_labels)
    res = pt.predict(config(rule), test, train, splits)
    lengths = test.groupby("sequence_id").size()
    for name, frame in res["predictions"].items():
        assert list(frame["sequence_id"]) == list(lengths.index) and (frame["prefix_len"].to_numpy() == lengths.to_numpy()).all()
    # the GRU family = all fold and seed models, temperature-scaled, combined with the rule
    inputs = pt.test_inputs(test)
    probas = []
    for k in (0, 1):
        for s in (0, 1):
            model, cat, num, ckpt = ts.load_model("E901", k, s, inputs["data"])
            lp = ts.predict_log_proba(model, cat, num, np.arange(7), inputs["pos"], 256, inputs["data"].max_len)
            probas.append(pt.apply_temperature(np.exp(lp) / np.exp(lp).sum(1, keepdims=True), ckpt["temperature"]))
    want = pt.combine_equal(probas, rule)
    np.testing.assert_allclose(res["predictions"]["GRU"][EVENTS], want, atol=1e-9)
    w = res["weights"]
    assert list(w["fold"]) == [0, 1] and np.allclose(w[["LightGBM", "GRU"]].sum(1), 1)


def test_prediction_stage_needs_the_owner_choices(final_runs):
    train, splits, _, test = final_runs
    with pytest.raises(SystemExit):
        pt.predict({**config("probability"), "ensemble": None}, test, train, splits)
    with pytest.raises(SystemExit):
        pt.predict(config(None), test, train, splits)


def test_test_score_runs_once(tmp_path, monkeypatch):
    import src.test_score as tsc
    labels = pd.DataFrame({"sequence_id": ["a", "b"], "next_event": [EVENTS[0], EVENTS[3]]})
    p = np.full((2, len(EVENTS)), 1 / len(EVENTS))
    (tmp_path / "test").mkdir()
    pd.DataFrame({"sequence_id": ["b", "a"], "prefix_len": [100, 120]}).assign(**dict(zip(EVENTS, p.T))).to_parquet(
        tmp_path / "test" / "ensemble.parquet")
    for name, value in [("LOCK", tmp_path / "out" / ".test_scored"), ("TABLES", tmp_path / "tables"),
                        ("TEST_DIR", tmp_path / "test"), ("load_test_labels", lambda: labels)]:
        monkeypatch.setattr(tsc, name, value)
    (tmp_path / "out").mkdir()
    tsc.main()
    scores = pd.read_csv(tmp_path / "tables" / "test_scores.csv")
    assert np.isclose(scores["test log loss"].iloc[0], np.log(len(EVENTS)))
    with pytest.raises(SystemExit):
        tsc.main()
