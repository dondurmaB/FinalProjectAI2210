"""Append-only experiment log: experiments/experiment_log.csv, one row per experiment."""
import csv
import datetime
import json
import subprocess

from src.data import REPO_ROOT

LOG_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"
COLUMNS = [
    "exp_id", "date", "git_commit", "model", "features", "validation", "hyperparameters",
    "val_logloss", "val_logloss_testlike", "test_logloss", "notes",
]


def git_commit() -> str:
    """Short hash of HEAD, with '-dirty' if tracked code differs from it (outputs are ignored)."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        outputs = [":!experiments", ":!results", ":!notebooks"]
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", ".", *outputs], cwd=REPO_ROOT) != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_experiment(row: dict) -> None:
    """Append one row. Unknown keys are rejected so the log stays consistent."""
    unknown = set(row) - set(COLUMNS)
    if unknown:
        raise KeyError(f"Unknown log columns: {unknown}")
    row = {"date": datetime.date.today().isoformat(), "git_commit": git_commit(), **row}
    if isinstance(row.get("hyperparameters"), dict):
        row["hyperparameters"] = json.dumps(row["hyperparameters"], sort_keys=True)
    for key in ("val_logloss", "val_logloss_testlike", "test_logloss"):
        if isinstance(row.get(key), float):
            row[key] = f"{row[key]:.4f}"
    with open(LOG_PATH, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)
