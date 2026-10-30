"""Per-step inputs for the sequence models (GRU, later the Transformer).

Sequences are stored padded to the longest one: step t of sequence i holds only what is known at
row t of that system. That is its categoricals, its raw sensors, the gap since the previous event,
and optionally the LightGBM history features of row t, which are causal by construction
(tests/test_no_leakage.py). The target at step t is the event at t+1; the last row of a sequence and
the padding have target -1.

Learned preprocessing (standardising sensors, gaps and features) is fitted by StepNormaliser on the
inner-train systems of a fold only.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features import ALL_SENSORS, CATEGORICAL_FEATURES, EVENTS, VOCAB, build_features, group_columns

# Fixed vocabularies; code 0 is reserved for padding, so value j of the vocabulary gets code j + 1.
SEQ_CATEGORICALS = {
    "event_type": EVENTS,
    "subsystem": VOCAB["subsystem"],
    "severity": [0, 1, 2, 3],
    "shift_code": [0, 1, 2],
    "operator_group": VOCAB["operator_group"],
    "device_family": VOCAB["device_family"],
    "firmware_channel": VOCAB["firmware_channel"],
}
Z_CLIP = 10.0  # standardised values are clipped, so one extreme reading cannot dominate a step


def lgbm_input_columns(feature_columns) -> list:
    """LightGBM history features used as extra GRU inputs: every group except `current` (the raw row is
    already an input) and without the categorical codes (embedded or implied by the sequence)."""
    groups = ["position", "lags", "counts", "recency", "time", "sensors", "missing"]
    return [c for c in group_columns(feature_columns, groups) if c not in CATEGORICAL_FEATURES]


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Fixed (not learned) compression for heavy-tailed features such as 'time since X'."""
    return np.sign(x) * np.log1p(np.abs(x))


@dataclass
class SequenceData:
    ids: np.ndarray        # [n_seq] sequence_id, sorted
    lengths: np.ndarray    # [n_seq] number of events
    cat: np.ndarray        # [n_seq, T, n_cat] int64 codes, 0 = padding
    sensors: np.ndarray    # [n_seq, T, 16] float32 raw readings, NaN = missing or padding
    log_gap: np.ndarray    # [n_seq, T] float32 log(gap before event t); NaN at t = 0 and padding
    target: np.ndarray     # [n_seq, T] int64 next-event code 0..13, -1 = no next event
    extra: np.ndarray | None = None  # [n_seq, T, n_extra] float32 LightGBM features (signed log1p), NaN kept
    extra_names: list | None = None

    @property
    def max_len(self) -> int:
        return self.cat.shape[1]

    def index_of(self, sequence_ids) -> np.ndarray:
        pos = np.searchsorted(self.ids, sequence_ids)
        assert (self.ids[pos] == np.asarray(sequence_ids)).all(), "unknown sequence_id"
        return pos


def build_sequence_data(df: pd.DataFrame, lgbm_features: bool = False) -> SequenceData:
    """Padded per-step arrays for every sequence of df (raw rows, e.g. load_train())."""
    df = df.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)
    seq, ids = pd.factorize(df["sequence_id"], sort=True)
    t = df["event_index"].to_numpy()
    if not (t == df.groupby("sequence_id").cumcount().to_numpy()).all():
        raise ValueError("event_index must be contiguous from 0 within each sequence")
    lengths = np.bincount(seq)
    n, T = len(ids), int(lengths.max())

    cat = np.zeros((n, T, len(SEQ_CATEGORICALS)), dtype=np.int64)
    for j, (col, vocab) in enumerate(SEQ_CATEGORICALS.items()):
        codes = pd.Categorical(df[col], categories=vocab).codes.astype(np.int64)
        cat[seq, t, j] = codes + 1  # unknown values (code -1) become 0, like padding
    sensors = np.full((n, T, len(ALL_SENSORS)), np.nan, dtype=np.float32)
    sensors[seq, t] = df[ALL_SENSORS].to_numpy(np.float32)
    ts = df["timestamp"].to_numpy(float)
    gap = np.where(t > 0, ts - np.roll(ts, 1), np.nan)
    log_gap = np.full((n, T), np.nan, dtype=np.float32)
    log_gap[seq, t] = np.log(np.maximum(gap, 1e-6))
    ev = cat[:, :, 0] - 1  # -1 at padding
    target = np.full((n, T), -1, dtype=np.int64)
    target[:, :-1] = ev[:, 1:]
    target[target < 0] = -1

    data = SequenceData(ids=np.asarray(ids), lengths=lengths, cat=cat, sensors=sensors, log_gap=log_gap, target=target)
    if lgbm_features:
        feats = build_features(df)  # same row order as df (sorted by sequence_id, event_index)
        names = lgbm_input_columns(feats.columns)
        data.extra = np.full((n, T, len(names)), np.nan, dtype=np.float32)
        data.extra[seq, t] = signed_log1p(feats[names].to_numpy(np.float32))
        data.extra_names = names
    return data


class StepNormaliser:
    """Mean/std per numeric channel, fitted on the steps of the given (inner-train) sequences only.

    transform() returns the numeric input of every step: standardised values with NaN set to 0 (the
    training mean), followed by 0/1 indicators of which values were missing.
    """

    def __init__(self, sensors: bool = True, time: bool = True, lgbm_features: bool = False):
        self.use = {"sensors": sensors, "time": time, "extra": lgbm_features}

    def _blocks(self, data: SequenceData) -> dict:
        blocks = {}
        if self.use["sensors"]:
            blocks["sensors"] = data.sensors
        if self.use["time"]:
            blocks["time"] = data.log_gap[:, :, None]
        if self.use["extra"]:
            if data.extra is None:
                raise ValueError("build_sequence_data(..., lgbm_features=True) is needed for this input")
            blocks["extra"] = data.extra
        return blocks

    def fit(self, data: SequenceData, seq_idx: np.ndarray) -> "StepNormaliser":
        self.stats = {}
        for name, x in self._blocks(data).items():
            sub = x[seq_idx]
            valid = np.arange(data.max_len)[None, :] < data.lengths[seq_idx][:, None]
            vals = sub[valid]  # [n_steps, channels]
            mean = np.nanmean(vals, axis=0)
            std = np.nanstd(vals, axis=0)
            # Missingness indicators only for channels that are ever missing at a real step.
            has_nan = np.isnan(vals).any(axis=0)
            self.stats[name] = (np.nan_to_num(mean), np.where(std > 1e-6, std, 1.0), has_nan)
        return self

    def transform(self, data: SequenceData) -> np.ndarray:
        parts = []
        for name, x in self._blocks(data).items():
            mean, std, has_nan = self.stats[name]
            z = np.clip((x - mean) / std, -Z_CLIP, Z_CLIP)
            missing = np.isnan(z)
            parts += [np.where(missing, 0.0, z).astype(np.float32), missing[:, :, has_nan].astype(np.float32)]
        if not parts:
            return np.zeros(data.cat.shape[:2] + (0,), dtype=np.float32)
        return np.concatenate(parts, axis=2)

    def channel_names(self, data: SequenceData) -> list:
        names = []
        for name, x in self._blocks(data).items():
            base = {"sensors": ALL_SENSORS, "time": ["log_gap"], "extra": data.extra_names}[name]
            has_nan = self.stats[name][2]
            names += list(base) + [f"{b}__missing" for b, h in zip(base, has_nan) if h]
        return names
