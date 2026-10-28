"""Local validation splits. Every split is grouped by sequence_id."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def group_holdout_split(df: pd.DataFrame, val_fraction: float, seed: int):
    """Template split: hold out a random fraction of whole sequences.

    Returns positional row indices (train_idx, val_idx).
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, groups=df["sequence_id"]))
    assert not set(df["sequence_id"].iloc[train_idx]) & set(df["sequence_id"].iloc[val_idx])
    return train_idx, val_idx


def testlike_mask(df: pd.DataFrame, min_prefix: int, max_prefix: int) -> np.ndarray:
    """Rows whose prefix length (events observed so far, incl. this row) lies in the test range.

    A test sequence with prefix length L ends at event_index L - 1, so this selects the
    prediction points that resemble the test set's cutoffs.
    """
    prefix_len = df["event_index"].to_numpy() + 1
    return (prefix_len >= min_prefix) & (prefix_len <= max_prefix)
