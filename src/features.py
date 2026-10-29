"""Feature construction. Every feature for row t may only use rows <= t of the same sequence.

Nothing may depend on the total sequence length or on rows after t (no relative position, no
events remaining). tests/test_no_leakage.py checks this by recomputing features on truncated
sequences.

Features are organised in named groups (FEATURE_GROUPS) so they can be ablated one at a time.
Column names are prefixed with the group name, e.g. "lags__event_lag1".
"""
import numpy as np
import pandas as pd

CATEGORICAL_COLS = [
    "event_type", "subsystem", "shift_code", "operator_group", "device_family", "firmware_channel",
]
# Identifiers and absolute position/time, excluded from the current-row baseline as in the template.
NON_FEATURE_COLS = {"sequence_id", "event_index", "timestamp", "target"}

# Fixed vocabularies (from the data description), so no encoder is fitted on the data.
EVENTS = [
    "COMPONENT_REPLACED", "CONTROL_ALERT", "COOLING_ACTIVATED", "COOLING_FAULT", "EMERGENCY_STOP",
    "LOAD_DECREASE", "LOAD_INCREASE", "MAINTENANCE_CHECK", "PRESSURE_WARNING", "RECOVERY",
    "ROUTINE_CHECK", "SENSOR_RESET", "TEMP_WARNING", "VIBRATION_WARNING",
]
VOCAB = {
    "event_type": EVENTS,
    "subsystem": ["Control", "Cooling", "General", "Hydraulics", "Motor", "Power"],
    "operator_group": ["G0", "G1", "G2", "G3", "G4"],
    "device_family": ["F0", "F1", "F2", "F3"],
    "firmware_channel": ["FW0", "FW1", "FW2", "FW3"],
}
ALL_SENSORS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading", "vibration_probe_b",
    "pressure_reading", "power_draw", "coolant_flow", "control_signal", "ambient_index",
    "efficiency_estimate", "acoustic_level", "telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4",
]
# Sensors with information beyond the event type in the EDA (§6); the rest look like noise.
SIGNAL_SENSORS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading", "vibration_probe_b",
    "pressure_reading", "power_draw", "coolant_flow", "control_signal", "efficiency_estimate",
]
N_LAGS = 5
COUNT_WINDOWS = (10, 50)
GAP_WINDOWS = (5, 20)
TIME_WINDOW = 5.0  # time units; the median gap is ~1, so ~5 events on average
SENSOR_WINDOWS = (5, 20)
MIN_BASELINE_ROWS = 5


def template_feature_columns(df: pd.DataFrame):
    """Current-row features of the course template: (categorical_cols, numeric_cols)."""
    categorical = [c for c in CATEGORICAL_COLS if c in df.columns]
    excluded = NON_FEATURE_COLS | set(categorical)
    numeric = [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]
    return categorical, numeric


def _codes(series: pd.Series, vocab) -> np.ndarray:
    """Integer codes from a fixed vocabulary; unknown or missing -> NaN."""
    out = pd.Categorical(series, categories=vocab).codes.astype(float)
    out[out < 0] = np.nan
    return out


class _Seq:
    """Within-sequence helpers on a frame sorted by (sequence_id, event_index)."""

    def __init__(self, df: pd.DataFrame):
        self.key = df["sequence_id"].to_numpy()
        self.idx = df["event_index"].to_numpy()  # contiguous from 0 within each sequence
        self.group = df.groupby("sequence_id", sort=False)

    def shift(self, values, k: int, fill=np.nan) -> np.ndarray:
        """Value k rows earlier in the same sequence."""
        values = np.asarray(values, dtype=float)
        out = np.full(len(values), fill, dtype=float)
        if k < len(values):
            out[k:] = values[:-k]
            out[self.idx < k] = fill
        return out

    def cumsum(self, values) -> np.ndarray:
        return pd.Series(np.asarray(values, dtype=float)).groupby(self.key, sort=False).cumsum().to_numpy()

    def window_sum(self, values, w: int) -> np.ndarray:
        """Sum over the last w rows including the current one (fewer at the start)."""
        cs = self.cumsum(values)
        return cs - self.shift(cs, w, fill=0.0)

    def ffill(self, values) -> np.ndarray:
        return pd.Series(np.asarray(values, dtype=float)).groupby(self.key, sort=False).ffill().to_numpy()


def _current(df, s):
    out = {f"current__{c}": _codes(df[c], VOCAB[c]) for c in VOCAB}
    out["current__severity"] = df["severity"].to_numpy(float)
    out["current__shift_code"] = df["shift_code"].to_numpy(float)
    for c in ALL_SENSORS:
        out[f"current__{c}"] = df[c].to_numpy(float)
    return out


def _position(df, s):
    first_ts = df.groupby("sequence_id", sort=False)["timestamp"].transform("first").to_numpy()
    return {
        "position__events_seen": s.idx + 1.0,
        "position__elapsed_time": df["timestamp"].to_numpy(float) - first_ts,
    }


def _lags(df, s):
    ev = _codes(df["event_type"], EVENTS)
    out = {}
    for k in range(1, N_LAGS + 1):
        out[f"lags__event_lag{k}"] = s.shift(ev, k)
    out["lags__severity_lag1"] = s.shift(df["severity"].to_numpy(float), 1)
    return out


def _counts(df, s):
    ev = _codes(df["event_type"], EVENTS)
    out = {}
    seen = s.idx + 1.0
    for j, name in enumerate(EVENTS):
        hit = (ev == j).astype(float)
        for w in COUNT_WINDOWS:
            out[f"counts__frac_last{w}_{name}"] = s.window_sum(hit, w) / np.minimum(seen, w)
        out[f"counts__frac_all_{name}"] = s.cumsum(hit) / seen
    return out


def _recency(df, s):
    ev = _codes(df["event_type"], EVENTS)
    ts = df["timestamp"].to_numpy(float)
    out = {}
    for j, name in enumerate(EVENTS):
        hit = ev == j
        last_idx = s.ffill(np.where(hit, s.idx, np.nan))
        last_ts = s.ffill(np.where(hit, ts, np.nan))
        out[f"recency__events_since_{name}"] = s.idx - last_idx  # NaN if never seen yet
        out[f"recency__time_since_{name}"] = ts - last_ts
    return out


def _time(df, s):
    ts = df["timestamp"].to_numpy(float)
    gap = ts - s.shift(ts, 1)  # gap before the current event; NaN at the first event
    has_gap = ~np.isnan(gap)
    gap0 = np.where(has_gap, gap, 0.0)
    out = {"time__gap": gap, "time__log_gap": np.log(gap)}
    for w in GAP_WINDOWS:
        n = s.window_sum(has_gap, w)
        mean = s.window_sum(gap0, w) / np.where(n > 0, n, np.nan)
        out[f"time__gap_mean{w}"] = mean
        sq = s.window_sum(gap0 ** 2, w) / np.where(n > 1, n, np.nan)
        out[f"time__gap_std{w}"] = np.sqrt(np.maximum(sq - mean ** 2, 0.0))
    n_all = s.cumsum(has_gap)
    mean_all = s.cumsum(gap0) / np.where(n_all > 0, n_all, np.nan)
    out["time__gap_mean_all"] = mean_all
    out["time__rate_ratio5"] = mean_all / out["time__gap_mean5"]  # > 1: events arriving faster than usual
    # Events within the last TIME_WINDOW time units (incl. current). Sequences are made disjoint on a
    # single axis by offsetting each one by 1000 time units (timestamps are < 500).
    seq_no = pd.factorize(s.key)[0].astype(float)
    axis = seq_no * 1000.0 + ts
    start = np.searchsorted(axis, axis - TIME_WINDOW, side="left")
    out[f"time__events_last{TIME_WINDOW:g}t"] = np.arange(len(ts)) - start + 1.0
    return out


def _sensors(df, s):
    out = {}
    for c in SIGNAL_SENSORS:
        x = df[c].to_numpy(float)
        ok = ~np.isnan(x)
        x0 = np.where(ok, x, 0.0)
        # Baseline: expanding mean/std of strictly earlier rows of this system (never the whole sequence).
        n_past = s.shift(s.cumsum(ok), 1, fill=0.0)
        sum_past = s.shift(s.cumsum(x0), 1, fill=0.0)
        sq_past = s.shift(s.cumsum(x0 ** 2), 1, fill=0.0)
        enough = n_past >= MIN_BASELINE_ROWS
        mean_past = np.where(enough, sum_past / np.maximum(n_past, 1), np.nan)
        std_past = np.sqrt(np.maximum(sq_past / np.maximum(n_past, 1) - mean_past ** 2, 0.0))
        out[f"sensors__{c}_dev"] = x - mean_past
        out[f"sensors__{c}_z"] = (x - mean_past) / np.where(std_past > 1e-9, std_past, np.nan)
        rolling = {}
        for w in SENSOR_WINDOWS:
            n = s.window_sum(ok, w)
            rolling[w] = s.window_sum(x0, w) / np.where(n > 0, n, np.nan)
        out[f"sensors__{c}_mean{SENSOR_WINDOWS[0]}_dev"] = rolling[SENSOR_WINDOWS[0]] - mean_past
        out[f"sensors__{c}_trend"] = rolling[SENSOR_WINDOWS[0]] - rolling[SENSOR_WINDOWS[1]]
        out[f"sensors__{c}_diff1"] = x - s.shift(x, 1)
    for a, b, name in [("temperature_reading", "temp_probe_b", "temp"), ("vibration_reading", "vibration_probe_b", "vib")]:
        diff = df[a].to_numpy(float) - df[b].to_numpy(float)
        out[f"sensors__{name}_probe_diff"] = diff
        absdiff = np.abs(diff)
        ok = ~np.isnan(absdiff)
        n = s.window_sum(ok, 5)
        out[f"sensors__{name}_probe_absdiff_mean5"] = s.window_sum(np.where(ok, absdiff, 0.0), 5) / np.where(n > 0, n, np.nan)
    return out


def _missing(df, s):
    miss = df[ALL_SENSORS].isna().sum(axis=1).to_numpy(float)
    return {"missing__n_missing": miss, "missing__n_missing_last10": s.window_sum(miss, 10)}


GROUP_BUILDERS = {
    "current": _current,
    "position": _position,
    "lags": _lags,
    "counts": _counts,
    "recency": _recency,
    "time": _time,
    "sensors": _sensors,
    "missing": _missing,
}
FEATURE_GROUPS = list(GROUP_BUILDERS)
GROUP_DESCRIPTIONS = {
    "current": "current row as in the template: categoricals (fixed-vocabulary codes), severity, shift, all 16 raw sensors",
    "position": "events seen so far, elapsed time since the first event",
    "lags": f"event type of the previous {N_LAGS} events, previous severity",
    "counts": f"share of each event type in the last {COUNT_WINDOWS} events and since the start",
    "recency": "events and time since the last occurrence of each event type",
    "time": f"last gap, mean/std of the last {GAP_WINDOWS} gaps, overall mean gap, rate ratio, events in the last {TIME_WINDOW:g} time units",
    "sensors": f"{len(SIGNAL_SENSORS)} signal sensors: deviation and z-score vs the system's expanding past mean, "
               f"rolling-{SENSOR_WINDOWS[0]} deviation, trend (mean{SENSOR_WINDOWS[0]} - mean{SENSOR_WINDOWS[1]}), first difference; probe disagreement",
    "missing": "number of missing sensors in the current row and in the last 10 rows",
}
CATEGORICAL_FEATURES = [f"current__{c}" for c in VOCAB] + [f"lags__event_lag{k}" for k in range(1, N_LAGS + 1)]


def build_features(df: pd.DataFrame, groups=FEATURE_GROUPS) -> pd.DataFrame:
    """Features for every row of `df` (any number of whole or truncated sequences).

    Returns a frame aligned with df sorted by (sequence_id, event_index), with sequence_id and
    event_index as keys followed by the feature columns.
    """
    df = df.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)
    if not (df["event_index"].to_numpy() == df.groupby("sequence_id").cumcount().to_numpy()).all():
        raise ValueError("event_index must be contiguous from 0 within each sequence")
    s = _Seq(df)
    cols = {}
    for g in groups:
        cols.update(GROUP_BUILDERS[g](df, s))
    feats = pd.DataFrame(cols).astype(np.float32)
    feats.insert(0, "event_index", df["event_index"].to_numpy())
    feats.insert(0, "sequence_id", df["sequence_id"].to_numpy())
    return feats


def group_columns(columns, groups) -> list:
    """Feature columns belonging to the given groups."""
    prefixes = tuple(f"{g}__" for g in groups)
    return [c for c in columns if c.startswith(prefixes)]


def feature_table(train: pd.DataFrame, groups=FEATURE_GROUPS) -> pd.DataFrame:
    """Features of every training row that has a next event, joined with that next event as `target`."""
    from src.data import add_next_event_target
    targets = add_next_event_target(train)[["sequence_id", "event_index", "target"]]
    return build_features(train, groups).merge(targets, on=["sequence_id", "event_index"], how="inner",
                                               validate="one_to_one")
