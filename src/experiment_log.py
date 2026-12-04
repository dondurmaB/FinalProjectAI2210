"""Experiment records: every run writes down what was run, with which code, and how well it scored.

Each experiment has a fixed id (E001, E002, ...) and is saved in two places:

* experiments/runs/<exp_id>.json: the full record of one run (configuration, per-fold scores, timings,
  and the host and Slurm job that produced it);
* experiments/experiment_log.csv: the summary table, one row per experiment, sorted by id.

The JSON is for the code (later steps read scores and hyperparameters back with load_run), the CSV is for
people who want to compare experiments at a glance.

Where the files live: both are written under src.data.OUTPUT_ROOT. By default that is the repository
itself; on the cluster it is the git-ignored outputs/ folder. Reading looks in that folder first, and
then in the "tracked" copies, the ones committed to the repository.

Meaning of the score columns since E004 (5-fold protocol, src/validation.py):

* val_logloss_testlike: mean over the folds at the frozen test-like cutoffs (the headline number);
* val_testlike_std: standard deviation over the folds of that score;
* val_logloss: mean over the folds at all positions of the validation sequences;
* test_logloss: filled in only for the three reference baselines, E001-E003.

E001-E003 used the course template's single 20% holdout instead of the 5 folds.
"""
import csv
import datetime
import fcntl
import json
import os
import socket
import subprocess

from src.data import OUTPUT_ROOT, REPO_ROOT

# Where this process writes, and the committed copies it can fall back on when reading.
# Without a separate output folder the two are the same files.
LOG_PATH = OUTPUT_ROOT / "experiments" / "experiment_log.csv"
RUNS_DIR = OUTPUT_ROOT / "experiments" / "runs"
TRACKED_LOG = REPO_ROOT / "experiments" / "experiment_log.csv"
TRACKED_RUNS = REPO_ROOT / "experiments" / "runs"
# The columns of the CSV, in order. A row with any other key is rejected (see write_run_json).
COLUMNS = [
    "exp_id", "date", "git_commit", "model", "features", "validation", "hyperparameters",
    "val_logloss", "val_logloss_testlike", "val_testlike_std", "test_logloss", "notes",
]


def git_commit() -> str:
    """The short hash of the current git commit, so that a result can be traced back to its code.

    "-dirty" is added if tracked code, configs, tests or requirements have uncommitted changes, because
    then the hash alone does not describe what was run. Changed docs or outputs do not count.
    Examples: "9804ebf", "9804ebf-dirty", or "unknown" if git is not available.
    """
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        code = ["src", "configs", "tests", "requirements.txt"]
        # `git diff --quiet` prints nothing; its exit code is 0 for "no differences" and 1 for "differences".
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", *code], cwd=REPO_ROOT) != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# Read once, when the program starts: if someone pulls new code during a long run, the run must still be
# labelled with the commit it started from.
COMMIT_AT_START = git_commit()


def write_run_json(row: dict, details: dict | None = None) -> dict:
    """Write experiments/runs/<exp_id>.json and return the completed row.

    row: the values of the CSV columns (keys from COLUMNS; "exp_id" is required). The date and the git
         commit are filled in here, unless the row already has them.
    details: anything else worth keeping that does not fit in a table, e.g. the score of every fold.

    The file holds the row, the host name, the Slurm job id (null outside Slurm) and the details.
    Safe to call from parallel jobs (e.g. a Slurm array): each run writes only its own file.
    """
    unknown = set(row) - set(COLUMNS)  # catches typos such as "val_loglos", which would be lost silently
    if unknown:
        raise KeyError(f"Unknown log columns: {unknown}")
    # **row comes last, so a date or commit given by the caller wins over these defaults.
    row = {"date": datetime.date.today().isoformat(), "git_commit": COMMIT_AT_START, **row}
    record = {**row, "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "details": details or {}}
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUNS_DIR / f"{row['exp_id']}.json", "w") as f:
        # default=float: numpy numbers are not valid JSON, so convert them to plain Python floats.
        json.dump(record, f, indent=1, default=float)
    return row


def run_json_path(exp_id: str):
    """The run's JSON: the output folder's copy if there is one, else the tracked copy (may not exist)."""
    out = RUNS_DIR / f"{exp_id}.json"
    return out if out.exists() else TRACKED_RUNS / f"{exp_id}.json"


def load_run(exp_id: str) -> dict:
    """The full record of a run, as written by write_run_json.

    Example: load_run("E056")["details"]["cutoff_per_fold"] -> {"0": ..., "1": ..., ...}
    JSON turns all dictionary keys into text, so the fold numbers come back as "0", not 0.
    """
    with open(run_json_path(exp_id)) as f:
        return json.load(f)


def _read_rows(path) -> dict:
    """The rows of a log CSV as {exp_id: row}; an empty dict if the file does not exist yet."""
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["exp_id"]: r for r in csv.DictReader(f)}


def upsert_log_row(row: dict) -> None:
    """Add the experiment's row to the CSV, or replace it if the id is already there ("update or insert").

    Why the lock: adding a row means reading the whole file and writing it again. If two jobs did this at
    the same moment (say a GPU search and a CPU ensemble job), both would read the same old file, and the
    one that writes last would erase the other's new row. So each job first takes an exclusive lock on
    a small extra file next to the CSV (experiment_log.lock), and any other job waits until it is free.
    """
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # waits here if needed; released when the `with` block closes the file
        _upsert(row)


def _upsert(row: dict) -> None:
    """The work of upsert_log_row; call it only while holding the lock.

    With a separate output folder, the CSV written there is the tracked log with the rows this folder has
    produced laid over it. So it is always a complete log, and after copying the results back it can
    replace the tracked file as it is.
    """
    # Keep only the CSV columns (a full JSON record also has "host", "details", ...); missing ones stay empty.
    row = {c: row.get(c, "") for c in COLUMNS}
    if isinstance(row.get("hyperparameters"), dict):
        # A dict has to fit in one CSV cell, so store it as JSON text; sorted keys keep the text stable.
        row["hyperparameters"] = json.dumps(row["hyperparameters"], sort_keys=True)
    for key in ("val_logloss", "val_logloss_testlike", "val_testlike_std", "test_logloss"):
        if isinstance(row.get(key), float):
            row[key] = f"{row[key]:.4f}"

    # Start from the tracked log, lay this output folder's rows over it, then add the new row.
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
    """Add the CSV row of a run that so far only wrote its JSON (e.g. a Slurm array task).

    Returns the run's full record, like load_run.
    """
    record = load_run(exp_id)
    upsert_log_row(record)
    return record


def log_experiment(row: dict, details: dict | None = None) -> None:
    """Record one experiment in both places: its JSON file and its row in the CSV.

    This is the function most code calls. The arguments are those of write_run_json. Example:

        log_experiment({"exp_id": "E002", "model": "uniform", "val_logloss": 2.6391},
                       details={"note": "anything that does not fit in the table"})

    Experiment ids are fixed in the code, configs and notebooks, so running something again (e.g. through
    run_all.sh) replaces that experiment's record instead of adding a duplicate. Unknown keys are rejected.
    """
    upsert_log_row(write_run_json(row, details))
