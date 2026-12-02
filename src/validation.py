"""Local validation: how the training data is split to compare models fairly.

Two ideas make the validation look like the real test task (DECISIONS.md #8):

1. Grouped folds. All events of one system go to the same fold (5-fold GroupKFold on sequence_id).
   If a system's early events were in training and its later events in validation, the model could
   simply remember that system, and the validation score would be too optimistic.

2. Test-like cutoffs. A test history stops after 90-220 observed events and we predict the next one.
   So each validation system is scored at 5 frozen "cutoffs": prefix lengths between 90 and 220,
   chosen so that, over all systems together, every prefix length in 90-220 is equally common
   (like the test prefixes).

The folds and cutoffs are saved once in data/splits/folds_cutoffs.csv, and every model is scored on
exactly those examples.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.data import REPO_ROOT

SEED = 2210  # random seed of the folds and cutoffs (the course template uses the same number)
N_FOLDS = 5
N_CUTOFFS = 5  # scored cutoffs per validation system
MIN_PREFIX, MAX_PREFIX = 90, 220  # range of test-like prefix lengths
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "folds_cutoffs.csv"


def make_folds(sequence_ids, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.Series:
    """The fold number (0 .. n_folds-1) of every sequence_id, from a shuffled GroupKFold."""
    unique_ids = np.sort(pd.unique(np.asarray(sequence_ids)))
    folds = np.empty(len(unique_ids), dtype=int)
    splitter = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    # Each split returns (train positions, validation positions); we only need the validation part.
    for fold, (_, val_positions) in enumerate(splitter.split(unique_ids, groups=unique_ids)):
        folds[val_positions] = fold
    return pd.Series(folds, index=pd.Index(unique_ids, name="sequence_id"), name="fold")


def uniform_marginal_weights(tops: np.ndarray, prefixes: np.ndarray, n_cutoffs: int, n_iter: int = 200) -> np.ndarray:
    """Sampling weights that make every prefix length equally common over all sequences.

    Each sequence draws `n_cutoffs` prefix lengths from its own allowed range [min_prefix, top], with
    probability proportional to the weights. A short sequence can only offer early prefix lengths, so
    with equal weights the early lengths would be too common compared with the test set.

    The weights are found by iterative proportional fitting: count how often each prefix length would
    be drawn on average, then raise the weights of lengths drawn too rarely and lower the weights of
    lengths drawn too often. Repeat until the counts are (almost) equal.

    tops: the largest allowed prefix length of each sequence.
    prefixes: all prefix lengths, sorted (min_prefix, min_prefix + 1, ..., max_prefix).
    """
    weights = np.ones(len(prefixes))
    for _ in range(n_iter):
        # expected[j] = average number of cutoffs that land on prefix length prefixes[j].
        expected = np.zeros(len(prefixes))
        for top in tops:
            n_allowed = int((prefixes <= top).sum())  # this sequence may use the first n_allowed lengths
            expected[:n_allowed] += n_cutoffs * weights[:n_allowed] / weights[:n_allowed].sum()
        # Lengths drawn more often than the average get smaller weights, rarer ones larger weights.
        # The square root makes each correction gentler, so the iteration settles smoothly.
        weights *= np.sqrt(expected.mean() / expected)
    return weights / weights.sum()


def sample_cutoffs(seq_lengths: pd.Series, n_cutoffs: int = N_CUTOFFS, min_prefix: int = MIN_PREFIX,
                   max_prefix: int = MAX_PREFIX, seed: int = SEED) -> pd.DataFrame:
    """Choose `n_cutoffs` different prefix lengths for every sequence.

    A prefix length p means: the model sees events 0 .. p-1 and predicts event p.
    The lengths come from [min_prefix, min(max_prefix, length - 1)]; the upper bound makes sure a real
    next event exists after the cutoff. They are weighted (uniform_marginal_weights) so that, pooled
    over all sequences, every prefix length in [min_prefix, max_prefix] is equally common.

    Returns one row per (sequence_id, prefix_len).
    """
    seq_lengths = seq_lengths.sort_index()
    prefixes = np.arange(min_prefix, max_prefix + 1)
    tops = np.minimum(max_prefix, seq_lengths.to_numpy() - 1)
    assert (tops - min_prefix + 1 >= n_cutoffs).all(), "a sequence is too short for the cutoff range"
    weights = uniform_marginal_weights(tops, prefixes, n_cutoffs)
    rng = np.random.default_rng(seed)
    rows = []
    for sequence_id, top in zip(seq_lengths.index, tops):
        n_allowed = int((prefixes <= top).sum())
        probabilities = weights[:n_allowed] / weights[:n_allowed].sum()
        chosen = rng.choice(prefixes[:n_allowed], size=n_cutoffs, replace=False, p=probabilities)
        for prefix_len in np.sort(chosen):
            rows.append((sequence_id, int(prefix_len)))
    return pd.DataFrame(rows, columns=["sequence_id", "prefix_len"])


def make_splits(train: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Folds and cutoffs for every training sequence: columns sequence_id, fold, prefix_len."""
    lengths = train.groupby("sequence_id").size()
    folds = make_folds(lengths.index, seed=seed)
    cutoffs = sample_cutoffs(lengths, seed=seed)
    cutoffs.insert(1, "fold", cutoffs["sequence_id"].map(folds).to_numpy())
    return cutoffs


def save_splits(splits: pd.DataFrame, path=SPLITS_PATH) -> None:
    """Write the frozen splits. Refuses to overwrite an existing file with different content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_csv(path)
        if not existing.equals(splits.reset_index(drop=True)):
            raise RuntimeError(f"{path} exists and differs; the splits are frozen. Delete it deliberately to regenerate.")
        return
    splits.to_csv(path, index=False)


def load_splits(path=SPLITS_PATH) -> pd.DataFrame:
    """The frozen folds and cutoffs (columns sequence_id, fold, prefix_len)."""
    return pd.read_csv(path)


def fold_of(splits: pd.DataFrame) -> pd.Series:
    """A Series that maps sequence_id -> fold number."""
    return splits.groupby("sequence_id")["fold"].first()


def cutoff_examples(data: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """The frozen validation examples, one row per (sequence_id, prefix_len).

    For a cutoff with prefix length p, the example is the last observed row (event_index = p - 1),
    and its target is the event at index p.
    `data` must already have the `target` column (src.data.add_next_event_target).
    """
    keyed = splits.assign(event_index=splits["prefix_len"] - 1)
    out = data.merge(keyed, on=["sequence_id", "event_index"], how="inner", validate="one_to_one")
    assert len(out) == len(splits), "some cutoffs have no matching row"
    return out.sort_values(["fold", "sequence_id", "prefix_len"]).reset_index(drop=True)


# --- The course template's split, kept for the original sanity-check baselines (E001-E003) ---------

def group_holdout_split(df: pd.DataFrame, val_fraction: float, seed: int):
    """Hold out a random fraction of whole sequences, as in the course template.

    Returns the row positions (train_idx, val_idx).
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, groups=df["sequence_id"]))
    train_ids = set(df["sequence_id"].iloc[train_idx])
    val_ids = set(df["sequence_id"].iloc[val_idx])
    assert not train_ids & val_ids, "a sequence is in both parts"
    return train_idx, val_idx


def testlike_mask(df: pd.DataFrame, min_prefix: int, max_prefix: int) -> np.ndarray:
    """True for rows whose prefix length (events observed so far, including this row) is in the range."""
    prefix_len = df["event_index"].to_numpy() + 1
    return (prefix_len >= min_prefix) & (prefix_len <= max_prefix)
