"""Test predictions from the saved fold models (DECISIONS #44, #45). Reads no test labels.

    python -m src.predict_test      # configs/final.yaml -> results/predictions/test/<name>.parquet

The task: each test sequence is a history that stops just before the event to predict. Every model
predicts the next event after the last observed row of each test sequence (prefix_len = its number of
rows), from that sequence's rows only.

Which models: cross-validation trained 5 models per family, one per fold, each on the other 4 folds. We do
not train a new model on all the data; we reuse these 5 and combine their predictions. Every fold model
then keeps the temperature and the ensemble weights that were fitted for it.

How one prediction is built, from the inside out:

1. Seeds -> one prediction per fold and family.
   * GRU and Transformer: the fold's 3 seed models, each temperature-scaled with its own temperature if the
     family is reported that way, are combined with equal weights.
   * LightGBM: the fold has a single model (a "booster"), so there is nothing to combine.
2. Folds -> the test prediction of a family: its 5 fold predictions combined with equal weights.
3. Families -> the final ensemble: within each fold, the families' predictions from step 1 are combined
   with that fold's weights; then the 5 folds are combined with equal weights.

"Combined with equal weights" always uses the averaging rule of configs/final.yaml (log-probability
averaging, see src/seed_average.py). The ensemble weights of step 3 are >= 0 and sum to 1. They are fitted
on the fold's inner-validation predictions, exactly as in src/ensemble.py, so they come from training
systems only.

Why no labels here: the test labels must not influence any choice. This script never opens the label file,
so nothing in it can depend on the answers. Scoring is a separate step (src/test_score.py), run once.

Output: results/predictions/test/<family>.parquet and ensemble.parquet (sequence_id, prefix_len, one
probability per event), and results/tables/test_ensemble_weights.csv.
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
    """Average several [n, 14] probability arrays with equal weights.

    rule: "probability" or "log-probability", as in src.ensemble.combine.
    """
    return ens.combine(probas, np.full(len(probas), 1 / len(probas)), rule)


def fold_models(exp_id: str) -> dict:
    """Which models of an experiment are saved on disk: {fold: [seed, ...]}.

    Found from the file names in models/:
        E082_fold0_seed1.pt  -> fold 0, seed 1 (a sequence model)
        E056_fold0.txt       -> fold 0, seed None (a LightGBM booster; there is only one per fold)
    Example: {0: [0, 1, 2], 1: [0, 1, 2], ...} for the GRU, {0: [None], 1: [None], ...} for LightGBM.
    """
    found = {}
    for path in sorted(ts.MODEL_DIR.glob(f"{exp_id}_fold*")):
        # Groups of the pattern: 1 = fold number, 2 = seed number (missing for LightGBM), 3 = file type.
        m = re.fullmatch(rf"{exp_id}_fold(\d+)(?:_seed(\d+))?\.(pt|txt)", path.name)
        if m:
            found.setdefault(int(m[1]), []).append(None if m[2] is None else int(m[2]))
    # Every fold must have the same seeds; a missing file would silently change the average.
    assert found and len({tuple(s) for s in found.values()}) == 1, f"{exp_id}: missing or uneven fold models {found}"
    return found


def test_inputs(test: pd.DataFrame) -> dict:
    """Everything the models read from the test rows, with the test sequences in sequence_id order.

    Returns a dict:
        data  the padded step arrays for the GRU and the Transformer (src/seq_data.py)
        pos   the last real step of each sequence, where the prediction is made
        lgbm  the LightGBM features of that same last row, one row per sequence
        keys  sequence_id and prefix_len (number of observed events): the first columns of every output
    """
    data = build_sequence_data(test)
    feats = build_features(test)
    last = feats.groupby("sequence_id", sort=True).tail(1).reset_index(drop=True)
    # Row i must be the same sequence for all models; otherwise we would average different systems.
    assert (last["sequence_id"].to_numpy() == data.ids).all()
    return {"data": data, "pos": data.lengths - 1, "lgbm": last,
            "keys": pd.DataFrame({"sequence_id": data.ids, "prefix_len": data.lengths})}


def family_fold_predictions(exp_id: str, scaled: bool, inputs: dict, rule: str, device) -> dict:
    """Step 1 of the module docstring: one prediction per fold, {fold: [n_test, 14] probabilities}.

    exp_id: the experiment whose saved models are used, e.g. "E082".
    scaled: True = apply each seed model's own temperature before combining the seeds.
    inputs: the output of test_inputs. rule: how to average the seeds (see combine_equal).
    """
    out = {}
    for k, seeds in fold_models(exp_id).items():
        if seeds == [None]:  # LightGBM: one booster per fold
            booster = lgb.Booster(model_file=str(ts.MODEL_DIR / f"{exp_id}_fold{k}.txt"))
            # booster.feature_name() gives the columns in the order used in training.
            p = booster.predict(inputs["lgbm"][booster.feature_name()])
            out[k] = p / p.sum(axis=1, keepdims=True)
            continue

        per_seed = []  # GRU or Transformer: predict with every seed model of this fold
        for s in seeds:
            # load_model standardises the test inputs with the statistics saved in training: nothing is fitted
            # on the test data. ckpt is the saved file's content (config, temperature, ...).
            model, cat, num, ckpt = ts.load_model(exp_id, k, s, inputs["data"], device)
            data = inputs["data"]
            # lp = log-probabilities of the next event after the last observed step of every test sequence.
            lp = ts.predict_log_proba(model, cat, num, np.arange(len(data.ids)), inputs["pos"], int(ckpt["config"]["window"]),
                                      data.max_len)
            p = ts.proba_frame(data.ids, inputs["pos"] + 1, lp)[EVENTS].to_numpy()
            per_seed.append(apply_temperature(p, ckpt["temperature"]) if scaled else p)
        out[k] = combine_equal(per_seed, rule)
    return out


def ensemble_fold_weights(families: dict, names: list, method: str, rule: str, train: pd.DataFrame, splits: pd.DataFrame) -> dict:
    """The ensemble weights of every fold: {fold: one weight per name in `names`}.

    families: the `families` section of configs/final.yaml; names: the members of the ensemble.
    method: how the members are combined; rule: how the seeds of each member are averaged first.
    The weights are fitted on the saved inner-validation predictions (training systems), with the same
    functions as src/ensemble.py. Example: {0: [0.13, 0.52, 0.35], ...} for LightGBM, GRU, Transformer.
    """
    train = add_next_event_target(train)
    examples = cutoff_examples(train, splits)
    targets = train.assign(prefix_len=train["event_index"] + 1)[ens.KEYS + ["target"]]
    inner = []
    for n in names:
        f = families[n]
        member = ens.load_member(f["exp"], f["temperature"], examples, targets, average=rule)  # LightGBM: one "seed"
        # A member is {seed: (cutoff frame, inner frame)}; after averaging, the only key is None. We take the
        # inner frame, because the weights must not be fitted on the scored cutoffs.
        inner.append(member[None][1])
    return ens.fold_weights(inner, method)


def predict(cfg: dict, test: pd.DataFrame, train: pd.DataFrame, splits: pd.DataFrame, device="cpu") -> dict:
    """Build all test predictions: steps 1-3 of the module docstring.

    cfg: the content of configs/final.yaml. test: the test events. train, splits: the training events and
    frozen folds, needed only to fit the ensemble weights.

    Returns {"predictions": {name: frame}, "weights": frame}. There is one prediction frame per family and
    one called "ensemble", each with sequence_id, prefix_len and one probability column per event.
    """
    rule, final = cfg.get("averaging"), cfg.get("ensemble")
    if rule not in ens.METHODS or not final:
        raise SystemExit("configs/final.yaml: set `averaging` (DECISIONS #44) and `ensemble` (the owner's choice) first")

    # Step 1: one prediction per fold, for every family.
    inputs = test_inputs(test)
    folds = {n: family_fold_predictions(f["exp"], f["temperature"], inputs, rule, device) for n, f in cfg["families"].items()}

    # Step 2: combine the folds of each family. The probabilities are an [n_test, 14] array; .T turns it into
    # 14 rows, so that zip pairs each event name with its column of probabilities.
    out = {n: inputs["keys"].assign(**dict(zip(EVENTS, combine_equal(list(p.values()), rule).T))) for n, p in folds.items()}

    # Step 3: the ensemble. First combine the families inside each fold, then the folds.
    names = list(final["members"])
    w = ensemble_fold_weights(cfg["families"], names, final["method"], rule, train, splits)
    assert all(set(folds[n]) == set(w) for n in names), "ensemble members and weights cover different folds"
    per_fold = [ens.combine([folds[n][k] for n in names], w[k], final["method"]) for k in sorted(w)]
    out["ensemble"] = inputs["keys"].assign(**dict(zip(EVENTS, combine_equal(per_fold, rule).T)))
    weights = pd.DataFrame([{"fold": k, **dict(zip(names, v))} for k, v in w.items()])

    # Final check: valid probabilities, and each test sequence predicted once.
    for name, frame in out.items():
        p = frame[EVENTS].to_numpy()
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1) and frame["sequence_id"].is_unique, name
    return {"predictions": out, "weights": weights}


def main():
    """Predict the test set with the models of configs/final.yaml and save the predictions and weights."""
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
