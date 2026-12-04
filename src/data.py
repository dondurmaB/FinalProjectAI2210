"""Loading the raw CSV files and building the next-event target.

The project uses three files from the course release (see README, section Data):

* eventflow_train.csv       complete event histories of 6,500 training systems
* eventflow_test.csv        900 test histories that stop just before the event to predict
* eventflow_test_labels.csv the true next event of each test history (final evaluation only)

Each row is one event of one system (`sequence_id`), and `event_index` counts the events of that
system from 0. The prediction target of a row is simply the event on the next row of the same system.
"""
import os
from pathlib import Path

import pandas as pd

# The folder that contains src/, configs/, data/, ...
REPO_ROOT = Path(__file__).resolve().parents[1]

# Where runs write their outputs (experiment records, tables, figures, predictions, executed notebooks).
# By default this is the repository itself. Cluster jobs set EVENTFLOW_OUTPUT_DIR to the git-ignored
# <repo>/outputs folder, so the cluster's checkout never changes; results are copied back and committed.
OUTPUT_ROOT = Path(os.environ.get("EVENTFLOW_OUTPUT_DIR", REPO_ROOT))

TRAIN_FILE = "eventflow_train.csv"
TEST_FILE = "eventflow_test.csv"
TEST_LABELS_FILE = "eventflow_test_labels.csv"


def results_path(*parts: str) -> Path:
    """Where to read a results file: the copy of the current run if there is one, else the tracked copy.

    Example: results_path("tables", "ensemble.csv") is

        OUTPUT_ROOT/results/tables/ensemble.csv    if that file exists (this run has written it),
        REPO_ROOT/results/tables/ensemble.csv      otherwise (the copy committed to the repository).

    So the tables and figures can be rebuilt in an empty output folder without rerunning the experiments.
    The tracked copy may be missing too; a caller that can do without the file checks `.exists()`.
    Only for reading: new files are always written under OUTPUT_ROOT.
    """
    new = OUTPUT_ROOT.joinpath("results", *parts)
    return new if new.exists() else REPO_ROOT.joinpath("results", *parts)


def data_dir() -> Path:
    """The folder with the three CSV files: $EVENTFLOW_DATA_DIR if it is set, otherwise <repo>/data."""
    path = Path(os.environ.get("EVENTFLOW_DATA_DIR", REPO_ROOT / "data"))
    missing = [name for name in (TRAIN_FILE, TEST_FILE, TEST_LABELS_FILE) if not (path / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {path}. See README, section Data.")
    return path


def _read_events(file_name: str) -> pd.DataFrame:
    """Read one event file, with the rows of each system in chronological order."""
    events = pd.read_csv(data_dir() / file_name)
    # The rows are documented as chronological. We sort anyway, so that no later step depends on the
    # order of the rows in the file. A stable sort keeps the file order for equal keys.
    events = events.sort_values(["sequence_id", "event_index"], kind="stable")
    return events.reset_index(drop=True)


def load_train() -> pd.DataFrame:
    """All training events, sorted by (sequence_id, event_index)."""
    return _read_events(TRAIN_FILE)


def load_test() -> pd.DataFrame:
    """All test events (the observed prefixes), sorted by (sequence_id, event_index)."""
    return _read_events(TEST_FILE)


def load_test_labels() -> pd.DataFrame:
    """The true next event of each test sequence (columns sequence_id, next_event).

    Only for the final evaluation. Never use it for training, tuning or model selection.
    """
    return pd.read_csv(data_dir() / TEST_LABELS_FILE)


def add_next_event_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `target` column: the event type of the next row of the same system.

    Example for one system:

        event_index  event_type         target
        0            LOAD_INCREASE      TEMP_WARNING
        1            TEMP_WARNING       COOLING_ACTIVATED
        2            COOLING_ACTIVATED  (none: dropped)

    The last row of each system has no observed next event, so it is dropped.
    """
    out = df.copy()
    # shift(-1) moves every value one row up inside each sequence: row t receives the event of row t+1.
    out["target"] = out.groupby("sequence_id")["event_type"].shift(-1)
    out = out.dropna(subset=["target"])
    return out.reset_index(drop=True)


def test_last_rows(test: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """The last observed row of each test sequence, in the same order as the label file.

    A test history stops right before the event we must predict, so its last row is the "current"
    event of the prediction.
    """
    last_rows = test.groupby("sequence_id").tail(1).set_index("sequence_id")
    return last_rows.loc[labels["sequence_id"]].reset_index()
