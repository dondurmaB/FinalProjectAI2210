"""Test predictions from the saved fold models (DECISIONS #44, #45). Reads no test labels.

    python -m src.predict_test      # configs/final.yaml -> results/predictions/test/<name>.parquet

The test prefixes are the test sequences as given: every model predicts the next event after the last
observed row of each test sequence (prefix_len = its number of rows), from that sequence's rows only.

For each model family of configs/final.yaml and each fold k:
* a sequence model: the fold's seed models, each temperature-scaled with its own temperature if the
  family is, combined with the averaging rule (equal weights);
* LightGBM: the fold's booster.
A family's test prediction combines its 5 fold predictions with the same rule. The final ensemble: per
fold, the families' fold predictions combined with that fold's convex weights, fitted on the fold's
inner-validation predictions (seed-averaged with the rule) exactly as src.ensemble does; then the 5
folds combined with the rule. So every fold model is used with its own temperature and weights.

Output: results/predictions/test/<family>.parquet and ensemble.parquet (sequence_id, prefix_len, one
probability per event), results/tables/test_ensemble_weights.csv. Scored once by src/test_score.py.
"""
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import yaml

import src.ensemble as ens
import src.train_seq as ts
from src.calibration import apply_temperature
from src.data import REPO_ROOT, add_next_event_target, load_test, load_train
from src.features import EVENTS, build_features
from src.seq_data import build_sequence_data
from src.validation import cutoff_examples, load_splits

CONFIG = REPO_ROOT / "configs" / "final.yaml"
TEST_DIR = ens.PRED_DIR / "test"


def combine_equal(probas: list, rule: str) -> np.ndarray:
    return ens.combine(probas, np.full(len(probas), 1 / len(probas)), rule)


def fold_models(exp_id: str) -> dict:
    """{fold: [seed, ...]} of the saved models of an experiment (seeds [None] for LightGBM boosters)."""
    found = {}
    for path in sorted(ts.MODEL_DIR.glob(f"{exp_id}_fold*")):
        m = re.fullmatch(rf"{exp_id}_fold(\d+)(?:_seed(\d+))?\.(pt|txt)", path.name)
        if m:
            found.setdefault(int(m[1]), []).append(None if m[2] is None else int(m[2]))
    assert found and len({tuple(s) for s in found.values()}) == 1, f"{exp_id}: missing or uneven fold models {found}"
    return found


def test_inputs(test: pd.DataFrame) -> dict:
    """Everything the models read from the test rows: sequence arrays, the last position and LightGBM
    features of each test sequence, in sequence_id order."""
    data = build_sequence_data(test)
    feats = build_features(test)
    last = feats.groupby("sequence_id", sort=True).tail(1).reset_index(drop=True)
    assert (last["sequence_id"].to_numpy() == data.ids).all()
    return {"data": data, "pos": data.lengths - 1, "lgbm": last,
            "keys": pd.DataFrame({"sequence_id": data.ids, "prefix_len": data.lengths})}


def family_fold_predictions(exp_id: str, scaled: bool, inputs: dict, rule: str, device) -> dict:
    """{fold: [n_test, 14] probabilities}: the fold's booster, or its seed models combined with the rule."""
    out = {}
    for k, seeds in fold_models(exp_id).items():
        if seeds == [None]:
            booster = lgb.Booster(model_file=str(ts.MODEL_DIR / f"{exp_id}_fold{k}.txt"))
            p = booster.predict(inputs["lgbm"][booster.feature_name()])
            out[k] = p / p.sum(axis=1, keepdims=True)
            continue
        per_seed = []
        for s in seeds:
            model, cat, num, ckpt = ts.load_model(exp_id, k, s, inputs["data"], device)
            data = inputs["data"]
            lp = ts.predict_log_proba(model, cat, num, np.arange(len(data.ids)), inputs["pos"], int(ckpt["config"]["window"]),
                                      data.max_len)
            p = ts.proba_frame(data.ids, inputs["pos"] + 1, lp)[EVENTS].to_numpy()
            per_seed.append(apply_temperature(p, ckpt["temperature"]) if scaled else p)
        out[k] = combine_equal(per_seed, rule)
    return out


def ensemble_fold_weights(families: dict, names: list, method: str, rule: str, train: pd.DataFrame, splits: pd.DataFrame) -> dict:
    """{fold: weights over `names`}, fitted on the inner-validation predictions as src.ensemble does."""
    train = add_next_event_target(train)
    examples = cutoff_examples(train, splits)
    targets = train.assign(prefix_len=train["event_index"] + 1)[ens.KEYS + ["target"]]
    inner = []
    for n in names:
        f = families[n]
        member = ens.load_member(f["exp"], f["temperature"], examples, targets, average=rule)  # LightGBM: one "seed"
        inner.append(member[None][1])
    return ens.fold_weights(inner, method)


def predict(cfg: dict, test: pd.DataFrame, train: pd.DataFrame, splits: pd.DataFrame, device="cpu") -> dict:
    """{name: prediction frame} for every family and the final ensemble, plus the ensemble weights."""
    rule, final = cfg.get("averaging"), cfg.get("ensemble")
    if rule not in ens.METHODS or not final:
        raise SystemExit("configs/final.yaml: set `averaging` (DECISIONS #44) and `ensemble` (the owner's choice) first")
    inputs = test_inputs(test)
    folds = {n: family_fold_predictions(f["exp"], f["temperature"], inputs, rule, device) for n, f in cfg["families"].items()}
    out = {n: inputs["keys"].assign(**dict(zip(EVENTS, combine_equal(list(p.values()), rule).T))) for n, p in folds.items()}
    names = list(final["members"])
    w = ensemble_fold_weights(cfg["families"], names, final["method"], rule, train, splits)
    assert all(set(folds[n]) == set(w) for n in names), "ensemble members and weights cover different folds"
    per_fold = [ens.combine([folds[n][k] for n in names], w[k], final["method"]) for k in sorted(w)]
    out["ensemble"] = inputs["keys"].assign(**dict(zip(EVENTS, combine_equal(per_fold, rule).T)))
    weights = pd.DataFrame([{"fold": k, **dict(zip(names, v))} for k, v in w.items()])
    for name, frame in out.items():
        p = frame[EVENTS].to_numpy()
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1) and frame["sequence_id"].is_unique, name
    return {"predictions": out, "weights": weights}


def main():
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = predict(cfg, load_test(), load_train(), load_splits(), device)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in res["predictions"].items():
        frame.to_parquet(TEST_DIR / f"{name}.parquet", index=False)
    ens.TABLES.mkdir(parents=True, exist_ok=True)
    res["weights"].to_csv(ens.TABLES / "test_ensemble_weights.csv", index=False)
    n = len(res["predictions"]["ensemble"])
    print(f"test predictions for {n} sequences: {sorted(res['predictions'])} -> {TEST_DIR}")
    print(res["weights"].to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
