"""Multiclass log loss and the shared cross-validation scoring that every model goes through."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.validation import cutoff_examples, fold_of


def multiclass_logloss(y_true, proba: np.ndarray, classes) -> float:
    """Mean of -log p(true class). `proba` columns must follow `classes`."""
    proba = np.asarray(proba, dtype=float)
    if not np.allclose(proba.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Predicted probabilities do not sum to 1.")
    return float(log_loss(y_true, proba, labels=list(classes)))


def per_example_logloss(y_true, proba: np.ndarray, classes) -> np.ndarray:
    """-log p(true class) for each row, with the same clipping as sklearn's log_loss."""
    proba = np.asarray(proba, dtype=float)
    col = pd.Index(classes).get_indexer(np.asarray(y_true))
    if (col < 0).any():
        raise ValueError("A true label is not among the predicted classes.")
    eps = np.finfo(proba.dtype).eps
    return -np.log(np.clip(proba[np.arange(len(proba)), col], eps, 1.0))


def score_cutoff_predictions(pred: pd.DataFrame, examples: pd.DataFrame, classes) -> dict:
    """Score predictions on the frozen cutoff examples. The single entry point for every model.

    pred: one row per (sequence_id, prefix_len) with one probability column per class name.
    examples: output of src.validation.cutoff_examples (has fold and target).
    Refuses to score unless pred covers exactly the frozen examples, no more and no fewer.
    """
    keys = ["sequence_id", "prefix_len"]
    if pred.duplicated(keys).any():
        raise ValueError("Duplicate predictions for the same cutoff.")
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
        "per_fold": {int(k): float(v) for k, v in per_fold.items()},
        "n": int(len(losses)),
        "losses": losses,  # per example, aligned with `examples`
    }


def run_cv(fit_predict, data: pd.DataFrame, splits: pd.DataFrame, train_filter=None, all_positions: bool = True):
    """Cross-validate a row-based model on the frozen folds.

    fit_predict(train_rows, frames, fold=k) -> (classes, [proba for each frame in frames]).
    It is called once per fold with the training-fold rows (all positions, optionally narrowed by
    `train_filter(rows) -> bool mask`) and the frames to predict: the fold's cutoff examples and,
    if all_positions, every row of the fold's validation sequences.

    Returns a dict with the cutoff score (headline), the all-positions score and timings.
    """
    seq_fold = data["sequence_id"].map(fold_of(splits)).to_numpy()
    examples = cutoff_examples(data, splits)
    cutoff_preds, all_losses, all_folds = [], [], []
    start = time.time()
    for k in sorted(int(f) for f in splits["fold"].unique()):
        train_rows = data[seq_fold != k]
        if train_filter is not None:
            train_rows = train_rows[train_filter(train_rows)]
        val_examples = examples[examples["fold"] == k]
        frames = [val_examples] + ([data[seq_fold == k]] if all_positions else [])
        classes, probas = fit_predict(train_rows, frames, fold=k)
        cutoff_preds.append(pd.concat([val_examples[["sequence_id", "prefix_len"]].reset_index(drop=True),
                                       pd.DataFrame(probas[0], columns=list(classes))], axis=1))
        if all_positions:
            all_losses.append(pd.DataFrame({
                "sequence_id": frames[1]["sequence_id"].to_numpy(),
                "event_index": frames[1]["event_index"].to_numpy(),
                "fold": k,
                "loss": per_example_logloss(frames[1]["target"], probas[1], classes),
            }))
    pred = pd.concat(cutoff_preds, ignore_index=True)
    result = {"cutoff": score_cutoff_predictions(pred, examples, classes), "pred": pred,
              "n_train_rows_last_fold": len(train_rows), "seconds": round(time.time() - start, 1)}
    if all_positions:
        losses = pd.concat(all_losses, ignore_index=True)
        per_fold = losses.groupby("fold")["loss"].mean()
        result["all_positions"] = {"mean": float(per_fold.mean()), "std": float(per_fold.std(ddof=1)),
                                   "per_fold": {int(k): float(v) for k, v in per_fold.items()},
                                   "losses": losses}
    return result


def paired_delta(per_fold_ref: dict, per_fold_new: dict) -> dict:
    """Per-fold Δ log loss (new - reference) on the same frozen examples.

    Returns the mean Δ, its std across folds, and in how many folds Δ has the same sign as the mean.
    Negative Δ = the new model is better.
    """
    ref = pd.Series({int(k): v for k, v in per_fold_ref.items()})
    new = pd.Series({int(k): v for k, v in per_fold_new.items()})
    assert list(ref.index) == list(new.index), "per-fold scores must cover the same folds"
    d = new - ref
    sign = np.sign(d.mean())
    return {"delta": float(d.mean()), "delta_std": float(d.std(ddof=1)),
            "same_sign_folds": int((np.sign(d) == sign).sum()), "n_folds": len(d),
            "per_fold": {int(k): float(v) for k, v in d.items()}}
