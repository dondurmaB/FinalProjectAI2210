"""Scoring: multiclass log loss, and the shared cross-validation loop that every model goes through.

Log loss (lower is better) looks at the probability the model gave to the event that really happened:

    log loss = mean over examples of  -log p(true next event)

A confident correct prediction (p = 0.9) costs 0.11, an unsure one (p = 0.3) costs 1.20, and a
confident wrong one (p = 0.01 on the true event) costs 4.61. So the metric rewards honest probabilities,
not only the right top guess. Predicting 1/14 for every event gives ln(14) = 2.639.
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.validation import cutoff_examples, fold_of


def multiclass_logloss(y_true, proba: np.ndarray, classes) -> float:
    """Mean of -log p(true class). The columns of `proba` must follow the order of `classes`."""
    proba = np.asarray(proba, dtype=float)
    if not np.allclose(proba.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Predicted probabilities do not sum to 1.")
    return float(log_loss(y_true, proba, labels=list(classes)))


def per_example_logloss(y_true, proba: np.ndarray, classes) -> np.ndarray:
    """-log p(true class) for every row (the same clipping as sklearn's log_loss).

    The probability is clipped to at least `eps` (about 2e-16), so a zero probability gives a large
    but finite loss instead of infinity.
    """
    proba = np.asarray(proba, dtype=float)
    true_column = pd.Index(classes).get_indexer(np.asarray(y_true))  # column of the true class in `proba`
    if (true_column < 0).any():
        raise ValueError("A true label is not among the predicted classes.")
    eps = np.finfo(proba.dtype).eps
    p_true = proba[np.arange(len(proba)), true_column]
    return -np.log(np.clip(p_true, eps, 1.0))


def score_cutoff_predictions(pred: pd.DataFrame, examples: pd.DataFrame, classes) -> dict:
    """Score predictions on the frozen cutoff examples. Every model is scored through this function.

    pred: one row per (sequence_id, prefix_len), with one probability column per class name.
    examples: the output of src.validation.cutoff_examples (it has the `fold` and `target` columns).

    It refuses to score unless `pred` covers exactly the frozen examples, no more and no fewer.
    The headline score is the mean of the 5 per-fold scores, so every fold counts equally.
    """
    keys = ["sequence_id", "prefix_len"]
    if pred.duplicated(keys).any():
        raise ValueError("Duplicate predictions for the same cutoff.")

    # Line the predictions up with the examples. indicator=True adds a `_merge` column that says
    # whether each example found a prediction ("both") or not ("left_only").
    merged = examples[keys + ["fold", "target"]].merge(pred, on=keys, how="left", indicator=True)
    if (merged["_merge"] != "both").any() or len(pred) != len(examples):
        raise ValueError("Predictions do not match the frozen cutoff examples exactly.")

    proba = merged[list(classes)].to_numpy(dtype=float)
    if not np.allclose(proba.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Predicted probabilities do not sum to 1.")
    losses = per_example_logloss(merged["target"], proba, classes)
    per_fold = pd.Series(losses).groupby(merged["fold"].to_numpy()).mean()
    return {
        "mean": float(per_fold.mean()),
        "std": float(per_fold.std(ddof=1)),
        "per_fold": {int(fold): float(score) for fold, score in per_fold.items()},
        "n": int(len(losses)),
        "losses": losses,  # one loss per example, in the row order of `examples`
    }


def run_cv(fit_predict, data: pd.DataFrame, splits: pd.DataFrame, train_filter=None, all_positions: bool = True):
    """Cross-validate a row-based model (baselines, LightGBM) on the frozen folds.

    fit_predict(train_rows, frames, fold=k) must return (classes, [probabilities for each frame]).
    It is called once per fold k with:
      * train_rows: every row of the training folds' systems (optionally narrowed by
        train_filter(rows) -> boolean mask), and
      * frames: the frames to predict, first the fold's cutoff examples and then, if all_positions,
        every row of the fold's validation systems.

    Returns a dict with the cutoff score (the headline number), the all-positions score and timings.
    """
    seq_fold = data["sequence_id"].map(fold_of(splits)).to_numpy()  # fold of every row's system
    examples = cutoff_examples(data, splits)
    cutoff_preds, all_losses = [], []
    start = time.time()

    for fold in sorted(int(f) for f in splits["fold"].unique()):
        # 1. Training rows: all rows of the systems in the other folds.
        train_rows = data[seq_fold != fold]
        if train_filter is not None:
            train_rows = train_rows[train_filter(train_rows)]

        # 2. What to predict: the frozen cutoffs of this fold, and optionally every row of its systems.
        val_examples = examples[examples["fold"] == fold]
        frames = [val_examples]
        if all_positions:
            val_rows = data[seq_fold == fold]
            frames.append(val_rows)

        # 3. Fit a fresh model on the training rows and predict every frame.
        classes, probas = fit_predict(train_rows, frames, fold=fold)

        # 4. Keep the cutoff predictions (scored at the end) and the per-row losses of all positions.
        cutoff_keys = val_examples[["sequence_id", "prefix_len"]].reset_index(drop=True)
        cutoff_probas = pd.DataFrame(probas[0], columns=list(classes))
        cutoff_preds.append(pd.concat([cutoff_keys, cutoff_probas], axis=1))
        if all_positions:
            all_losses.append(pd.DataFrame({
                "sequence_id": val_rows["sequence_id"].to_numpy(),
                "event_index": val_rows["event_index"].to_numpy(),
                "fold": fold,
                "loss": per_example_logloss(val_rows["target"], probas[1], classes),
            }))

    pred = pd.concat(cutoff_preds, ignore_index=True)
    result = {"cutoff": score_cutoff_predictions(pred, examples, classes), "pred": pred,
              "n_train_rows_last_fold": len(train_rows), "seconds": round(time.time() - start, 1)}
    if all_positions:
        losses = pd.concat(all_losses, ignore_index=True)
        per_fold = losses.groupby("fold")["loss"].mean()
        result["all_positions"] = {"mean": float(per_fold.mean()), "std": float(per_fold.std(ddof=1)),
                                   "per_fold": {int(fold): float(score) for fold, score in per_fold.items()},
                                   "losses": losses}
    return result


def paired_delta(per_fold_ref: dict, per_fold_new: dict) -> dict:
    """Compare two models fold by fold on the same frozen examples.

    Δ = new - reference for each fold; a negative Δ means the new model is better. Pairing by fold
    removes the part of the noise that comes from some folds simply being harder than others.

    Returns the mean Δ, its standard deviation across folds, and in how many folds Δ has the same
    sign as the mean (5 of 5 = a consistent improvement or a consistent loss).
    """
    ref = pd.Series({int(fold): score for fold, score in per_fold_ref.items()})
    new = pd.Series({int(fold): score for fold, score in per_fold_new.items()})
    assert list(ref.index) == list(new.index), "per-fold scores must cover the same folds"
    deltas = new - ref
    sign_of_mean = np.sign(deltas.mean())
    return {"delta": float(deltas.mean()), "delta_std": float(deltas.std(ddof=1)),
            "same_sign_folds": int((np.sign(deltas) == sign_of_mean).sum()), "n_folds": len(deltas),
            "per_fold": {int(fold): float(delta) for fold, delta in deltas.items()}}
