"""The final, one-time test evaluation (DECISIONS #45).

    python -m src.test_score     # results/predictions/test/*.parquet -> results/tables/test_scores.csv

Besides the spec's sanity-check baselines (src/run_baselines.py, E001-E003), this is the only code that
reads eventflow_test_labels.csv. It scores every saved test prediction (each model family and the final
ensemble) with the same log loss as the cross-validation, and refuses to run again once its lock exists.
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

LOCK = OUTPUT_ROOT / ".test_scored"


def score(pred: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Test log loss of one prediction frame; it must cover each labelled sequence exactly once."""
    merged = labels[["sequence_id", "next_event"]].merge(pred, on="sequence_id", how="left", validate="one_to_one")
    if len(pred) != len(labels) or merged[EVENTS].isna().any().any():
        raise ValueError("predictions do not cover the test sequences exactly")
    losses = per_example_logloss(merged["next_event"], merged[EVENTS].to_numpy(dtype=float), EVENTS)
    return {"test log loss": float(losses.mean()), "standard error": float(losses.std(ddof=1) / np.sqrt(len(losses))),
            "n": len(losses)}


def main():
    if LOCK.exists():
        raise SystemExit(f"{LOCK} exists: the test set is scored once")
    paths = sorted(TEST_DIR.glob("*.parquet"))
    if not paths:
        raise SystemExit(f"no test predictions in {TEST_DIR}; run src.predict_test first")
    labels = load_test_labels()
    table = pd.DataFrame([{"prediction": p.stem, **score(pd.read_parquet(p), labels)} for p in paths])
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "test_scores.csv", index=False)
    LOCK.write_text(f"test set scored: {', '.join(table['prediction'])}\n")
    print(table.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
