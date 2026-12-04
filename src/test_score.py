"""The final, one-time test evaluation (DECISIONS #45).

    python -m src.test_score     # results/predictions/test/*.parquet -> results/tables/test_scores.csv

It compares the saved test predictions (src/predict_test.py) with the true next events, and computes the
same log loss as the cross-validation for each model family and for the final ensemble.

Why only once: the test score should tell us how good the model is on systems that played no part in
building it. If we looked at the score, changed something, and looked again, we would slowly pick the
version that happens to fit these 900 sequences, and the score would look better than the model really is.
So every choice (models, hyperparameters, temperatures, averaging rule, ensemble) was made without the test
labels, and the final models are scored on them a single time, at the end. To enforce this, the script
leaves a lock file behind and refuses to run again while that file exists.

Besides the spec's sanity-check baselines (src/run_baselines.py, E001-E003), this is the only code that
reads eventflow_test_labels.csv.

The lock (.test_scored under the output root: outputs/ on the cluster) is git-ignored and never
committed, so a fresh clone can run this once; results/tables/test_scores.csv is committed as usual.
"""
import numpy as np
import pandas as pd

from src.data import OUTPUT_ROOT, load_test_labels
from src.ensemble import TABLES
from src.evaluation import per_example_logloss
from src.features import EVENTS
from src.predict_test import TEST_DIR

LOCK = OUTPUT_ROOT / ".test_scored"  # its existence means "the test set has been scored"


def score(pred: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """The test log loss of one set of predictions.

    pred: one row per test sequence, with sequence_id and one probability column per event.
    labels: the true next event of each test sequence (columns sequence_id, next_event).

    Returns {"test log loss", "standard error", "n"}. The standard error says how much the mean would
    typically change with another random sample of n test sequences: std of the losses / sqrt(n).
    Raises an error unless `pred` covers each labelled sequence exactly once.
    """
    # Match predictions and labels by sequence_id, not by row order. A left merge keeps every labelled sequence;
    # one without a prediction gets NaN, which the check below catches.
    merged = labels[["sequence_id", "next_event"]].merge(pred, on="sequence_id", how="left", validate="one_to_one")
    if len(pred) != len(labels) or merged[EVENTS].isna().any().any():
        raise ValueError("predictions do not cover the test sequences exactly")
    losses = per_example_logloss(merged["next_event"], merged[EVENTS].to_numpy(dtype=float), EVENTS)
    return {"test log loss": float(losses.mean()), "standard error": float(losses.std(ddof=1) / np.sqrt(len(losses))),
            "n": len(losses)}


def main():
    """Score every file of test predictions, save the table, and lock the test set."""
    if LOCK.exists():
        raise SystemExit(f"{LOCK} exists: the test set is scored once")
    paths = sorted(TEST_DIR.glob("*.parquet"))
    if not paths:
        raise SystemExit(f"no test predictions in {TEST_DIR}; run src.predict_test first")
    labels = load_test_labels()
    table = pd.DataFrame([{"prediction": p.stem, **score(pd.read_parquet(p), labels)} for p in paths])
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "test_scores.csv", index=False)
    # Lock only after the table is saved, so a crash before this point does not block a proper run.
    LOCK.write_text(f"test set scored: {', '.join(table['prediction'])}\n")
    print(table.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
