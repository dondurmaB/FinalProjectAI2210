"""Loading the raw CSVs and constructing next-event targets."""
import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
# Where runs write their outputs (experiment records, tables, figures, predictions, executed notebooks).
# Default: the repo itself. Cluster jobs set EVENTFLOW_OUTPUT_DIR to the git-ignored <repo>/outputs, so the
# cluster's checkout never changes; results are rsynced to the laptop and committed there.
OUTPUT_ROOT = Path(os.environ.get("EVENTFLOW_OUTPUT_DIR", REPO_ROOT))
TRAIN_FILE = "eventflow_train.csv"
TEST_FILE = "eventflow_test.csv"
TEST_LABELS_FILE = "eventflow_test_labels.csv"


def data_dir() -> Path:
    """Data folder: $EVENTFLOW_DATA_DIR if set, else <repo>/data."""
    path = Path(os.environ.get("EVENTFLOW_DATA_DIR", REPO_ROOT / "data"))
    missing = [f for f in (TRAIN_FILE, TEST_FILE, TEST_LABELS_FILE) if not (path / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {path}. See README, section Data.")
    return path


def _read_events(name: str) -> pd.DataFrame:
    df = pd.read_csv(data_dir() / name)
    # Rows are documented as chronological; sort anyway so nothing depends on file order.
    return df.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)


def load_train() -> pd.DataFrame:
    return _read_events(TRAIN_FILE)


def load_test() -> pd.DataFrame:
    return _read_events(TEST_FILE)


def load_test_labels() -> pd.DataFrame:
    """Final-evaluation labels only. Never use for training, tuning or selection."""
    return pd.read_csv(data_dir() / TEST_LABELS_FILE)


def add_next_event_target(df: pd.DataFrame) -> pd.DataFrame:
    """Target of row t is the event_type of row t+1 in the same sequence.

    The last row of each sequence has no observed next event and is dropped.
    """
    out = df.copy()
    out["target"] = out.groupby("sequence_id")["event_type"].shift(-1)
    return out.dropna(subset=["target"]).reset_index(drop=True)


def test_last_rows(test: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Last observed row of each test sequence, in the order of the label file."""
    last = test.groupby("sequence_id").tail(1).set_index("sequence_id")
    return last.loc[labels["sequence_id"]].reset_index()
