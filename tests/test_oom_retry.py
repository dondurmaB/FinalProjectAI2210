"""The out-of-memory safeguard of src/train_seq.py: a run that hits a CUDA out-of-memory error is
restarted from scratch and gives the same result as a clean run; the retries are recorded."""
import numpy as np
import pandas as pd
import pytest
import torch

import src.train_seq as ts
from src.data import add_next_event_target
from src.seq_data import build_sequence_data
from src.validation import cutoff_examples
from tests.test_predict_test import GRU
from tests.test_seq_model import synthetic


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "PRED_DIR", tmp_path / "pred")
    logged = []
    monkeypatch.setattr(ts, "log_experiment", lambda row, details=None: logged.append(details))
    monkeypatch.setattr(ts.time, "sleep", lambda s: None)
    train = synthetic(n_seq=40, min_len=100, max_len=130)
    ids = np.sort(train["sequence_id"].unique())
    splits = pd.DataFrame({"sequence_id": ids, "fold": np.arange(len(ids)) % 2, "prefix_len": 95})
    examples = cutoff_examples(add_next_event_target(train), splits)
    return build_sequence_data(train), splits, examples, logged


def failing_train_fold(monkeypatch, n_failures):
    """train_fold that raises a CUDA out-of-memory error on its first n_failures calls."""
    real, calls = ts.train_fold, {"n": 0}

    def train_fold(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= n_failures:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 246.00 MiB (simulated)")
        return real(*args, **kwargs)
    monkeypatch.setattr(ts, "train_fold", train_fold)


def run(setup, **kwargs):
    data, splits, examples, _ = setup
    res = ts.run_with_oom_retry("E901", GRU, data, splits, examples, torch.device("cpu"), log=lambda *_: None, **kwargs)
    return res, pd.read_parquet(ts.PRED_DIR / "E901.parquet")


def test_retry_gives_the_same_result_as_a_clean_run(setup, monkeypatch):
    clean, clean_pred = run(setup)
    failing_train_fold(monkeypatch, 1)
    retried, retried_pred = run(setup)
    assert retried == clean
    pd.testing.assert_frame_equal(retried_pred, clean_pred)
    logged = setup[3]
    assert logged[0]["oom_retries"] == []
    assert [r["attempt"] for r in logged[1]["oom_retries"]] == [1]
    assert "out of memory" in logged[1]["oom_retries"][0]["error"]


def test_fails_after_the_last_retry(setup, monkeypatch):
    failing_train_fold(monkeypatch, 3)
    with pytest.raises(torch.OutOfMemoryError):
        run(setup, retries=2)
    assert setup[3] == []  # nothing logged
