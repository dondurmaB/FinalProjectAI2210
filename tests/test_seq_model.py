"""Leakage and alignment tests for the sequence-model pipeline (src.seq_data, src.models.gru, src.train_seq).

Synthetic sequences only, so these run in seconds without the data files.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from src.features import ALL_SENSORS, EVENTS, VOCAB
from src.models.gru import GRUModel
from src.models.transformer import TransformerModel
from src.seq_data import StepNormaliser, build_sequence_data
from src.train_seq import positions, predict_log_proba, training_windows


def synthetic(n_seq=6, seed=0, min_len=20, max_len=40):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_seq):
        n = int(rng.integers(min_len, max_len + 1))
        ts = np.cumsum(rng.exponential(1.0, n))
        for t in range(n):
            row = {"sequence_id": f"S{i:02d}", "event_index": t, "timestamp": ts[t],
                   "event_type": rng.choice(EVENTS), "subsystem": rng.choice(VOCAB["subsystem"]),
                   "severity": int(rng.integers(0, 4)), "shift_code": int(rng.integers(0, 3)),
                   "operator_group": rng.choice(VOCAB["operator_group"]), "device_family": "F1", "firmware_channel": "FW2"}
            row.update({c: (np.nan if rng.random() < 0.05 else rng.normal()) for c in ALL_SENSORS})
            rows.append(row)
    return pd.DataFrame(rows)


def perturb_after(df, cut, seed=1):
    """Scramble every row with event_index > cut (events, sensors, later timestamps)."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    future = (df["event_index"] > cut).to_numpy()
    df.loc[future, "event_type"] = rng.choice(EVENTS, future.sum())
    df.loc[future, ALL_SENSORS] = rng.normal(size=(future.sum(), len(ALL_SENSORS)))
    df.loc[future, "timestamp"] += rng.uniform(0.1, 2.0, future.sum()).cumsum()
    return df


def inputs(data, norm):
    return torch.as_tensor(data.cat), torch.as_tensor(norm.transform(data))


def test_arrays_are_aligned():
    df = synthetic()
    data = build_sequence_data(df)
    first = df[df["sequence_id"] == data.ids[0]]
    ev = first["event_type"].map({e: i for i, e in enumerate(EVENTS)}).to_numpy()
    L = len(first)
    assert data.lengths[0] == L
    np.testing.assert_array_equal(data.cat[0, :L, 0], ev + 1)
    np.testing.assert_array_equal(data.target[0, :L - 1], ev[1:])
    assert (data.target[0, L - 1:] == -1).all() and (data.cat[0, L:] == 0).all()
    gaps = np.diff(first["timestamp"].to_numpy())
    np.testing.assert_allclose(data.log_gap[0, 1:L], np.log(gaps), rtol=1e-5)
    assert np.isnan(data.log_gap[0, 0])


def test_inputs_use_only_past_rows():
    """Per-step inputs at steps <= cut are unchanged when every later row is scrambled."""
    df, cut = synthetic(), 12
    a = build_sequence_data(df, lgbm_features=True)
    b = build_sequence_data(perturb_after(df, cut), lgbm_features=True)
    for name in ("cat", "sensors", "log_gap", "extra"):
        np.testing.assert_array_equal(getattr(a, name)[:, :cut + 1], getattr(b, name)[:, :cut + 1], err_msg=name)


def test_normaliser_fits_on_given_sequences_only():
    df = synthetic()
    data = build_sequence_data(df, lgbm_features=True)
    other = build_sequence_data(df.assign(**{c: np.where(df["sequence_id"] == "S05", 1e6, df[c]) for c in ALL_SENSORS}),
                                lgbm_features=True)
    fit_on = np.arange(5)  # S00..S04
    na = StepNormaliser(lgbm_features=True).fit(data, fit_on)
    nb = StepNormaliser(lgbm_features=True).fit(other, fit_on)
    for block in na.stats:
        for x, y in zip(na.stats[block], nb.stats[block]):
            np.testing.assert_array_equal(x, y)


SMALL_MODELS = {
    "gru": lambda n_num: GRUModel(n_num=n_num, hidden=16, d_input=16, layers=2),
    "transformer": lambda n_num: TransformerModel(n_num=n_num, d_model=16, layers=2, heads=2, ff_mult=2),
    "transformer_no_positions": lambda n_num: TransformerModel(n_num=n_num, d_model=16, layers=2, heads=2, ff_mult=2,
                                                               positions=False),
}


@pytest.mark.parametrize("name", SMALL_MODELS)
def test_output_is_causal(name):
    df, cut = synthetic(), 15
    torch.manual_seed(0)
    a, b = build_sequence_data(df), build_sequence_data(perturb_after(df, cut))
    norm = StepNormaliser().fit(a, np.arange(len(a.ids)))
    model = SMALL_MODELS[name](norm.transform(a).shape[2]).eval()
    with torch.no_grad():
        la, lb = model(*inputs(a, norm)), model(*inputs(b, norm))
    torch.testing.assert_close(la[:, :cut + 1], lb[:, :cut + 1], rtol=0, atol=0)
    assert not torch.equal(la[:, cut + 2:], lb[:, cut + 2:])  # the check has power: later outputs do change


@pytest.mark.parametrize("name", SMALL_MODELS)
def test_prediction_matches_a_pass_over_the_prefix_only(name):
    """Full-history and windowed predictions equal a forward pass over exactly the allowed steps."""
    df = synthetic()
    data = build_sequence_data(df)
    norm = StepNormaliser().fit(data, np.arange(len(data.ids)))
    cat, num = inputs(data, norm)
    torch.manual_seed(0)
    model = SMALL_MODELS[name](num.shape[2]).eval()
    seq, pos = positions(data.lengths, np.arange(len(data.ids)))
    for window in (data.max_len, 7):
        lp = predict_log_proba(model, cat, num, seq, pos, window, data.max_len)
        for j in [0, 5, len(seq) // 2, len(seq) - 1]:
            lo = max(0, pos[j] - window + 1)
            with torch.no_grad():
                ref = torch.log_softmax(model(cat[seq[j]:seq[j] + 1, lo:pos[j] + 1], num[seq[j]:seq[j] + 1, lo:pos[j] + 1])[0, -1].double(), -1)
            np.testing.assert_allclose(lp[j], ref.numpy(), atol=1e-5)


def test_training_windows_cover_each_position_once():
    lengths = np.array([20, 33, 8])
    for window in (4, 7, 16, 64):
        seq, start, loss_from = training_windows(lengths, np.arange(3), window)
        for i, L in enumerate(lengths):
            covered = np.concatenate([np.arange(f, min(s + window, L - 1)) for q, s, f in zip(seq, start, loss_from) if q == i])
            np.testing.assert_array_equal(np.sort(covered), np.arange(L - 1))
            assert (start[seq == i] + window - loss_from[seq == i] >= 1).all()
