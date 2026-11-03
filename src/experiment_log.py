"""Experiment records.

experiments/experiment_log.csv: summary, one row per experiment, sorted by id.
experiments/runs/<exp_id>.json: the full record of that run (config, per-fold scores, timings, and the
host and Slurm job that produced it).

Both are written under src.data.OUTPUT_ROOT (on the cluster the git-ignored outputs/ folder) and read
from there first, then from the tracked copies in the repo.

Column meaning since E004 (5-fold protocol): val_logloss_testlike = mean over folds at the frozen
cutoffs (the headline number), val_testlike_std = std over folds, val_logloss = mean over folds at
all positions of the validation sequences. E001-E003 used the template's single 20% holdout.
"""
import csv
import datetime
import fcntl
import json
import os
import socket
import subprocess

from src.data import OUTPUT_ROOT, REPO_ROOT

LOG_PATH = OUTPUT_ROOT / "experiments" / "experiment_log.csv"
RUNS_DIR = OUTPUT_ROOT / "experiments" / "runs"
TRACKED_LOG = REPO_ROOT / "experiments" / "experiment_log.csv"
TRACKED_RUNS = REPO_ROOT / "experiments" / "runs"
COLUMNS = [
    "exp_id", "date", "git_commit", "model", "features", "validation", "hyperparameters",
    "val_logloss", "val_logloss_testlike", "val_testlike_std", "test_logloss", "notes",
]


def git_commit() -> str:
    """Short hash of HEAD, with '-dirty' if code or configs differ from it (docs and outputs are ignored)."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        code = ["src", "configs", "tests", "requirements.txt"]
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", *code], cwd=REPO_ROOT) != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# Commit at process start: a pull during a long run must not relabel that run.
COMMIT_AT_START = git_commit()


def write_run_json(row: dict, details: dict | None = None) -> dict:
    """Write experiments/runs/<exp_id>.json (row + host + Slurm job + details). Returns the completed row.

    Safe to call from parallel jobs (e.g. a Slurm array): each run writes only its own file.
    """
    unknown = set(row) - set(COLUMNS)
    if unknown:
        raise KeyError(f"Unknown log columns: {unknown}")
    row = {"date": datetime.date.today().isoformat(), "git_commit": COMMIT_AT_START, **row}
    record = {**row, "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "details": details or {}}
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUNS_DIR / f"{row['exp_id']}.json", "w") as f:
        json.dump(record, f, indent=1, default=float)
    return row


def run_json_path(exp_id: str):
    """The run's JSON: the output folder's copy if there is one, else the tracked copy (may not exist)."""
    out = RUNS_DIR / f"{exp_id}.json"
    return out if out.exists() else TRACKED_RUNS / f"{exp_id}.json"


def load_run(exp_id: str) -> dict:
    with open(run_json_path(exp_id)) as f:
        return json.load(f)


def _read_rows(path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["exp_id"]: r for r in csv.DictReader(f)}


def upsert_log_row(row: dict) -> None:
    """Add or replace the experiment's row in the CSV, under an exclusive lock on a sidecar file, so jobs
    running at the same time (a GPU search and a CPU ensemble job) cannot lose each other's rows.

    With a separate output folder, the CSV written there is the tracked log with the rows this folder
    has produced laid over it, so after an rsync it can replace the tracked log as is.
    """
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _upsert(row)


def _upsert(row: dict) -> None:
    row = {c: row.get(c, "") for c in COLUMNS}
    if isinstance(row.get("hyperparameters"), dict):
        row["hyperparameters"] = json.dumps(row["hyperparameters"], sort_keys=True)
    for key in ("val_logloss", "val_logloss_testlike", "val_testlike_std", "test_logloss"):
        if isinstance(row.get(key), float):
            row[key] = f"{row[key]:.4f}"
    rows = _read_rows(TRACKED_LOG)
    if LOG_PATH != TRACKED_LOG:
        rows.update(_read_rows(LOG_PATH))
    rows[row["exp_id"]] = row
    rows = [rows[k] for k in sorted(rows)]
    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def log_from_run_json(exp_id: str) -> dict:
    """Add the CSV row for a run that so far only wrote its JSON (e.g. a Slurm array task)."""
    record = load_run(exp_id)
    upsert_log_row(record)
    return record


def log_experiment(row: dict, details: dict | None = None) -> None:
    """Record one experiment in experiments/runs/<exp_id>.json and in the CSV.

    Experiment ids are fixed in the notebooks, so re-running a notebook (e.g. via run_all.sh)
    replaces that experiment's row instead of adding a duplicate. Unknown keys are rejected.
    """
    upsert_log_row(write_run_json(row, details))
