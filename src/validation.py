"""Local validation. Every split is grouped by sequence_id.

The agreed protocol (DECISIONS.md #8): 5-fold GroupKFold over systems; each validation system is
scored at 5 frozen cutoffs with 90-220 observed events, sampled so that the pooled prefix-length
distribution is uniform on 90-220 like the test prefixes. The folds and cutoffs live in
data/splits/folds_cutoffs.csv and every model is scored on exactly those examples.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.data import REPO_ROOT

SEED = 2210
N_FOLDS = 5
N_CUTOFFS = 5
MIN_PREFIX, MAX_PREFIX = 90, 220
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "folds_cutoffs.csv"


def make_folds(sequence_ids, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.Series:
    """Fold number (0..n_folds-1) per sequence_id, from a shuffled GroupKFold."""
    ids = np.sort(pd.unique(np.asarray(sequence_ids)))
    folds = np.empty(len(ids), dtype=int)
    splitter = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val_idx) in enumerate(splitter.split(ids, groups=ids)):
        folds[val_idx] = k
    return pd.Series(folds, index=pd.Index(ids, name="sequence_id"), name="fold")


def uniform_marginal_weights(tops: np.ndarray, prefixes: np.ndarray, n_cutoffs: int, n_iter: int = 200) -> np.ndarray:
    """Weights w(p) such that, if every sequence draws n_cutoffs prefix lengths from its own valid
    range [min_prefix, top] with probability proportional to w(p), each prefix length is equally
    common over all sequences (iterative proportional fitting).

    Without this, short sequences (which can only offer early cutoffs) make early cutoffs
    over-represented compared with the test set.
    """
    w = np.ones(len(prefixes))
    for _ in range(n_iter):
        expected = np.zeros(len(prefixes))
        for top in tops:
            n = int((prefixes <= top).sum())
            expected[:n] += n_cutoffs * w[:n] / w[:n].sum()
        w *= np.sqrt(expected.mean() / expected)
    return w / w.sum()


def sample_cutoffs(seq_lengths: pd.Series, n_cutoffs: int = N_CUTOFFS, min_prefix: int = MIN_PREFIX,
                   max_prefix: int = MAX_PREFIX, seed: int = SEED) -> pd.DataFrame:
    """Per sequence, `n_cutoffs` distinct prefix lengths from [min_prefix, min(max_prefix, length - 1)]
    (the upper bound keeps a real next event after the cutoff), weighted so that pooled over all
    sequences the prefix length is uniform on [min_prefix, max_prefix], like the test prefixes.

    A prefix length p means: the model sees events 0..p-1 and predicts event p.
    """
    seq_lengths = seq_lengths.sort_index()
    prefixes = np.arange(min_prefix, max_prefix + 1)
    tops = np.minimum(max_prefix, seq_lengths.to_numpy() - 1)
    assert (tops - min_prefix + 1 >= n_cutoffs).all(), "a sequence is too short for the cutoff range"
    w = uniform_marginal_weights(tops, prefixes, n_cutoffs)
    rng = np.random.default_rng(seed)
    rows = []
    for sid, top in zip(seq_lengths.index, tops):
        n = int((prefixes <= top).sum())
        chosen = rng.choice(prefixes[:n], size=n_cutoffs, replace=False, p=w[:n] / w[:n].sum())
        rows += [(sid, int(p)) for p in np.sort(chosen)]
    return pd.DataFrame(rows, columns=["sequence_id", "prefix_len"])


def make_splits(train: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Folds and cutoffs for every training sequence: columns sequence_id, fold, prefix_len."""
    lengths = train.groupby("sequence_id").size()
    folds = make_folds(lengths.index, seed=seed)
    cutoffs = sample_cutoffs(lengths, seed=seed)
    cutoffs.insert(1, "fold", cutoffs["sequence_id"].map(folds).to_numpy())
    return cutoffs


def save_splits(splits: pd.DataFrame, path=SPLITS_PATH) -> None:
    """Write the frozen splits. Refuses to overwrite a different existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_csv(path)
        if not existing.equals(splits.reset_index(drop=True)):
            raise RuntimeError(f"{path} exists and differs; the splits are frozen. Delete it deliberately to regenerate.")
        return
    splits.to_csv(path, index=False)


def load_splits(path=SPLITS_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def fold_of(splits: pd.DataFrame) -> pd.Series:
    """sequence_id -> fold."""
    return splits.groupby("sequence_id")["fold"].first()


def cutoff_examples(data: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """The frozen validation examples: for each (sequence_id, prefix_len), the last observed row
    (event_index = prefix_len - 1) with its target (the event at index prefix_len).

    `data` must already have the next-event `target` column (src.data.add_next_event_target).
    """
    keyed = splits.assign(event_index=splits["prefix_len"] - 1)
    out = data.merge(keyed, on=["sequence_id", "event_index"], how="inner", validate="one_to_one")
    assert len(out) == len(splits), "some cutoffs have no matching row"
    return out.sort_values(["fold", "sequence_id", "prefix_len"]).reset_index(drop=True)


# --- Template split, kept for the original sanity-check baselines (E001-E003) ---

def group_holdout_split(df: pd.DataFrame, val_fraction: float, seed: int):
    """Template split: hold out a random fraction of whole sequences.

    Returns positional row indices (train_idx, val_idx).
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, groups=df["sequence_id"]))
    assert not set(df["sequence_id"].iloc[train_idx]) & set(df["sequence_id"].iloc[val_idx])
    return train_idx, val_idx


def testlike_mask(df: pd.DataFrame, min_prefix: int, max_prefix: int) -> np.ndarray:
    """Rows whose prefix length (events observed so far, incl. this row) lies in the given range."""
    prefix_len = df["event_index"].to_numpy() + 1
    return (prefix_len >= min_prefix) & (prefix_len <= max_prefix)
