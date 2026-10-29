"""Leakage tests for src.features.build_features. Run with: python -m pytest tests

Features for row t may only use rows <= t of the same sequence. In particular nothing may depend on
the total sequence length (relative position, events remaining) or on rows after t.
"""
import numpy as np
import pandas as pd
import pytest

from src.data import load_train
from src.features import ALL_SENSORS, EVENTS, FEATURE_GROUPS, build_features, group_columns

KEYS = ["sequence_id", "event_index"]
N_SEQUENCES = 60


@pytest.fixture(scope="module")
def sample():
    train = load_train()
    ids = np.sort(train["sequence_id"].unique())
    picked = np.random.default_rng(0).choice(ids, N_SEQUENCES, replace=False)
    return train[train["sequence_id"].isin(picked)].reset_index(drop=True)


@pytest.fixture(scope="module")
def full_features(sample):
    return build_features(sample)


def truncate(df, rng):
    """Cut every sequence at a random length between 1 and its full length."""
    lengths = df.groupby("sequence_id").size()
    keep = df["sequence_id"].map({sid: rng.integers(1, n + 1) for sid, n in lengths.items()})
    return df[df["event_index"] < keep].reset_index(drop=True)


def perturb_future(df, rng):
    """Keep each sequence's length, but replace everything after a random cutoff with random values.

    Returns the perturbed frame and the per-row mask of rows at or before the cutoff.
    """
    df = df.copy()
    lengths = df.groupby("sequence_id").size()
    cut = df["sequence_id"].map({sid: rng.integers(0, n) for sid, n in lengths.items()})
    future = (df["event_index"] > cut).to_numpy()
    n = int(future.sum())
    df.loc[future, "event_type"] = rng.choice(EVENTS, n)
    df.loc[future, "severity"] = rng.integers(0, 4, n)
    df.loc[future, ALL_SENSORS] = rng.normal(size=(n, len(ALL_SENSORS)))
    gaps = np.where(future, rng.uniform(0.05, 3.0, len(df)), 0.0)  # new, still increasing timestamps
    df["timestamp"] = df["timestamp"] + pd.Series(gaps).groupby(df["sequence_id"]).cumsum().to_numpy()
    return df, ~future


def changed_columns(reference, other, rows_mask=None):
    """Feature columns whose values differ between the two feature frames on their shared rows."""
    if rows_mask is not None:
        other = other[rows_mask]
    merged = other.merge(reference, on=KEYS, suffixes=("_other", "_ref"), validate="one_to_one")
    assert len(merged) == len(other)
    feature_cols = [c for c in reference.columns if c not in KEYS]
    return [c for c in feature_cols
            if not np.array_equal(merged[f"{c}_other"].to_numpy(), merged[f"{c}_ref"].to_numpy(), equal_nan=True)]


def test_every_group_is_built(full_features):
    for g in FEATURE_GROUPS:
        assert group_columns(full_features.columns, [g]), f"group {g} produced no columns"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_truncation_does_not_change_features(sample, full_features, seed):
    """Total sequence length must not matter: truncated copies give identical features on shared rows."""
    truncated = truncate(sample, np.random.default_rng(seed))
    assert changed_columns(full_features, build_features(truncated)) == []


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_future_rows_do_not_change_features(sample, full_features, seed):
    """Rows after t must not matter: scrambling them leaves features at rows <= t unchanged."""
    perturbed, past = perturb_future(sample, np.random.default_rng(seed))
    feats = build_features(perturbed)
    past_rows = perturbed.loc[past, KEYS]
    mask = feats.set_index(KEYS).index.isin(pd.MultiIndex.from_frame(past_rows))
    assert changed_columns(full_features, feats, rows_mask=mask) == []


def test_position_features_are_absolute(sample, full_features):
    """Position features are allowed only as absolute position: events seen and elapsed time."""
    pos = group_columns(full_features.columns, ["position"])
    assert sorted(pos) == ["position__elapsed_time", "position__events_seen"]
    raw = sample.sort_values(KEYS).reset_index(drop=True)
    first = raw.groupby("sequence_id")["timestamp"].transform("first")
    np.testing.assert_array_equal(full_features["position__events_seen"], (raw["event_index"] + 1).astype(np.float32))
    np.testing.assert_array_equal(full_features["position__elapsed_time"], (raw["timestamp"] - first).astype(np.float32))
    truncated = truncate(sample, np.random.default_rng(7))
    assert changed_columns(full_features[KEYS + pos], build_features(truncated)[KEYS + pos]) == []


def test_checker_catches_leaky_features(sample, full_features):
    """The checks above must have power: deliberately leaky features are flagged."""
    def leaky(df):
        feats = build_features(df)
        length = df.groupby("sequence_id")["event_index"].transform("size").to_numpy()
        feats["leak__relative_position"] = (feats["event_index"] + 1) / length
        feats["leak__events_remaining"] = length - feats["event_index"]
        feats["leak__next_gap"] = df.groupby("sequence_id")["timestamp"].shift(-1).to_numpy() - df["timestamp"].to_numpy()
        return feats

    reference = leaky(sample)
    flagged = set(changed_columns(reference, leaky(truncate(sample, np.random.default_rng(8)))))
    assert {"leak__relative_position", "leak__events_remaining", "leak__next_gap"} <= flagged
    assert not any(c.split("__")[0] in FEATURE_GROUPS for c in flagged)
