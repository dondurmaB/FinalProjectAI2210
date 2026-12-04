"""Inputs for the sequence models (GRU, Transformer, generator) as padded 3-D arrays.

LightGBM needs one row of hand-made features per event. A sequence model instead reads the history
step by step, so we store every system as a sequence of steps, one step per event:

    cat[i, t, :]      the categorical codes of event t of system i (event type, subsystem, ...)
    sensors[i, t, :]  its 16 raw sensor readings
    log_gap[i, t]     log of the time since the previous event
    target[i, t]      the next event (the event type at step t + 1): what the model must predict

Systems have different lengths (120-250 events), but arrays must be rectangular, so shorter systems
are padded at the end up to the longest one. Padding uses code 0 for categoricals and NaN for numbers,
and a target of -1 means "no next event here" (the last real step, and all padding). The loss ignores
those positions.

Step t holds only what is known at row t: no step ever contains information from the future.
Learned preprocessing (standardising the numeric inputs) is fitted by StepNormaliser on the
inner-train systems of a fold only.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features import ALL_SENSORS, CATEGORICAL_FEATURES, EVENTS, VOCAB, build_features, group_columns

# Fixed vocabularies. Code 0 is reserved for padding, so the j-th value of a vocabulary gets code j + 1.
SEQ_CATEGORICALS = {
    "event_type": EVENTS,
    "subsystem": VOCAB["subsystem"],
    "severity": [0, 1, 2, 3],
    "shift_code": [0, 1, 2],
    "operator_group": VOCAB["operator_group"],
    "device_family": VOCAB["device_family"],
    "firmware_channel": VOCAB["firmware_channel"],
}
Z_CLIP = 10.0  # standardised values are clipped to [-10, 10], so one extreme reading cannot dominate a step


def lgbm_input_columns(feature_columns) -> list:
    """LightGBM history features that can be given to the GRU as extra inputs (an ablation, E083).

    Every group except `current` (the raw row is already an input), and without the categorical
    codes (those are embedded, or implied by the sequence itself).
    """
    groups = ["position", "lags", "counts", "recency", "time", "sensors", "missing"]
    return [c for c in group_columns(feature_columns, groups) if c not in CATEGORICAL_FEATURES]


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """sign(x) * log(1 + |x|): a fixed (not learned) squashing of heavy-tailed values such as
    "time since X", so that very large values do not dominate. It keeps the sign and maps 0 to 0."""
    return np.sign(x) * np.log1p(np.abs(x))


@dataclass
class SequenceData:
    """All systems as padded arrays. n_seq = number of systems, T = length of the longest one."""
    ids: np.ndarray        # [n_seq] sequence_id, sorted
    lengths: np.ndarray    # [n_seq] number of events of each system
    cat: np.ndarray        # [n_seq, T, 7] int64 categorical codes, 0 = padding
    sensors: np.ndarray    # [n_seq, T, 16] float32 raw readings, NaN = missing or padding
    log_gap: np.ndarray    # [n_seq, T] float32 log(gap before event t); NaN at t = 0 and at padding
    target: np.ndarray     # [n_seq, T] int64 next-event code 0..13, -1 = no next event
    extra: np.ndarray | None = None  # [n_seq, T, n_extra] float32 LightGBM features (signed log1p), NaN kept
    extra_names: list | None = None

    @property
    def max_len(self) -> int:
        """T, the number of steps of every padded sequence."""
        return self.cat.shape[1]

    def index_of(self, sequence_ids) -> np.ndarray:
        """Array positions (row numbers in the arrays above) of the given sequence_ids."""
        positions = np.searchsorted(self.ids, sequence_ids)  # self.ids is sorted, so a binary search works
        assert (self.ids[positions] == np.asarray(sequence_ids)).all(), "unknown sequence_id"
        return positions


def build_sequence_data(df: pd.DataFrame, lgbm_features: bool = False) -> SequenceData:
    """Padded step arrays for every system in `df` (raw event rows, e.g. load_train()).

    With lgbm_features=True, the LightGBM history features of each row are added as `extra` inputs.
    """
    df = df.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)
    # seq_number[r] = which system row r belongs to (0 .. n_seq-1); ids = the sorted sequence_ids.
    seq_number, ids = pd.factorize(df["sequence_id"], sort=True)
    step = df["event_index"].to_numpy()  # step t of that system
    if not (step == df.groupby("sequence_id").cumcount().to_numpy()).all():
        raise ValueError("event_index must be contiguous from 0 within each sequence")
    lengths = np.bincount(seq_number)
    n_seq, max_len = len(ids), int(lengths.max())

    # Every row r of df is written to position [seq_number[r], step[r]] of the arrays below;
    # positions that no row fills stay as padding.
    cat = np.zeros((n_seq, max_len, len(SEQ_CATEGORICALS)), dtype=np.int64)
    for j, (col, vocab) in enumerate(SEQ_CATEGORICALS.items()):
        codes = pd.Categorical(df[col], categories=vocab).codes.astype(np.int64)
        cat[seq_number, step, j] = codes + 1  # unknown values (code -1) become 0, like padding

    sensors = np.full((n_seq, max_len, len(ALL_SENSORS)), np.nan, dtype=np.float32)
    sensors[seq_number, step] = df[ALL_SENSORS].to_numpy(np.float32)

    # Gap before each event = its timestamp minus the previous row's timestamp (not defined at step 0).
    timestamp = df["timestamp"].to_numpy(float)
    gap = np.where(step > 0, timestamp - np.roll(timestamp, 1), np.nan)
    log_gap = np.full((n_seq, max_len), np.nan, dtype=np.float32)
    log_gap[seq_number, step] = np.log(np.maximum(gap, 1e-6))

    # The target of step t is the event type at step t + 1: shift the event codes one step left.
    event = cat[:, :, 0] - 1  # event codes 0..13, and -1 at padding
    target = np.full((n_seq, max_len), -1, dtype=np.int64)
    target[:, :-1] = event[:, 1:]
    target[target < 0] = -1

    data = SequenceData(ids=np.asarray(ids), lengths=lengths, cat=cat, sensors=sensors, log_gap=log_gap, target=target)
    if lgbm_features:
        features = build_features(df)  # same row order as df (sorted by sequence_id, event_index)
        names = lgbm_input_columns(features.columns)
        data.extra = np.full((n_seq, max_len, len(names)), np.nan, dtype=np.float32)
        data.extra[seq_number, step] = signed_log1p(features[names].to_numpy(np.float32))
        data.extra_names = names
    return data


class StepNormaliser:
    """Standardises the numeric inputs of every step: (value - mean) / std per channel.

    Neural networks train best when inputs are on a similar scale (around 0, spread about 1).
    The mean and std of each channel are computed on the real steps of the inner-train systems only
    (fit), then applied to every system (transform), so no information from validation systems leaks
    into training.

    transform() returns, per step: the standardised values with NaN replaced by 0 (= the training
    mean), followed by 0/1 indicators that say which values were missing. The model can then tell a
    real average reading from a missing one.
    """

    def __init__(self, sensors: bool = True, time: bool = True, lgbm_features: bool = False):
        self.use = {"sensors": sensors, "time": time, "extra": lgbm_features}

    def _input_blocks(self, data: SequenceData) -> dict:
        """The numeric input arrays that are switched on, each shaped [n_seq, T, channels]."""
        blocks = {}
        if self.use["sensors"]:
            blocks["sensors"] = data.sensors
        if self.use["time"]:
            blocks["time"] = data.log_gap[:, :, None]  # add a channel axis: [n_seq, T] -> [n_seq, T, 1]
        if self.use["extra"]:
            if data.extra is None:
                raise ValueError("build_sequence_data(..., lgbm_features=True) is needed for this input")
            blocks["extra"] = data.extra
        return blocks

    def fit(self, data: SequenceData, seq_idx: np.ndarray) -> "StepNormaliser":
        """Learn mean and std per channel from the real (non-padding) steps of the systems seq_idx."""
        self.stats = {}
        for name, x in self._input_blocks(data).items():
            chosen = x[seq_idx]
            # is_real[i, t] is True for real steps and False for padding.
            is_real = np.arange(data.max_len)[None, :] < data.lengths[seq_idx][:, None]
            values = chosen[is_real]  # [n_real_steps, channels]
            mean = np.nanmean(values, axis=0)  # nan* functions skip missing readings
            std = np.nanstd(values, axis=0)
            # Missing-value indicators only for channels that are ever missing at a real step.
            has_nan = np.isnan(values).any(axis=0)
            self.stats[name] = (np.nan_to_num(mean), np.where(std > 1e-6, std, 1.0), has_nan)
        return self

    def transform(self, data: SequenceData) -> np.ndarray:
        """The numeric input of every step, [n_seq, T, n_num] float32 (see the class docstring)."""
        parts = []
        for name, x in self._input_blocks(data).items():
            mean, std, has_nan = self.stats[name]
            z = np.clip((x - mean) / std, -Z_CLIP, Z_CLIP)
            missing = np.isnan(z)
            parts.append(np.where(missing, 0.0, z).astype(np.float32))
            parts.append(missing[:, :, has_nan].astype(np.float32))
        if not parts:
            return np.zeros(data.cat.shape[:2] + (0,), dtype=np.float32)
        return np.concatenate(parts, axis=2)

    def channel_names(self, data: SequenceData) -> list:
        """Names of the channels returned by transform(), in the same order."""
        names = []
        for name, x in self._input_blocks(data).items():
            base = {"sensors": ALL_SENSORS, "time": ["log_gap"], "extra": data.extra_names}[name]
            has_nan = self.stats[name][2]
            names += list(base) + [f"{b}__missing" for b, h in zip(base, has_nan) if h]
        return names
