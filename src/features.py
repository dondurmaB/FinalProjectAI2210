"""Feature engineering for LightGBM: one row of numbers per event, describing the history so far.

The golden rule: the features of row t may only use rows 0 .. t of the same system. Nothing may
depend on the total sequence length or on rows after t (no "relative position", no "events
remaining"), because at prediction time the future is unknown. tests/test_no_leakage.py checks this
by recomputing the features on cut-off sequences and comparing.

Features come in named groups, so each group can be removed or added on its own (ablations):

    current   the current row itself, as in the course template
    position  how far into the history we are
    lags      the previous 5 event types: short-term order ("what just happened")
    counts    how common each event type has been recently and overall
    recency   how long ago each event type last happened
    time      gaps between events: bursts and slowdowns
    sensors   sensor readings compared with this system's own past
    missing   how many sensor readings are missing

Column names start with the group name, e.g. "lags__event_lag1".
"""
import numpy as np
import pandas as pd

from src.data import add_next_event_target

CATEGORICAL_COLS = [
    "event_type", "subsystem", "shift_code", "operator_group", "device_family", "firmware_channel",
]
# Identifiers and absolute position/time, left out of the current-row baseline as in the template.
NON_FEATURE_COLS = {"sequence_id", "event_index", "timestamp", "target"}

# Fixed vocabularies (from the data description), so no encoder has to be fitted on the data.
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
# Sensors that carried information beyond the event type in the EDA (notebook 01, section 6);
# the other six looked like noise.
SIGNAL_SENSORS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading", "vibration_probe_b",
    "pressure_reading", "power_draw", "coolant_flow", "control_signal", "efficiency_estimate",
]
N_LAGS = 5                # previous event types used as features
COUNT_WINDOWS = (10, 50)  # "share of event X in the last 10 / 50 events"
GAP_WINDOWS = (5, 20)     # "mean / std of the last 5 / 20 gaps"
TIME_WINDOW = 5.0         # time units; the median gap is about 1, so about 5 events on average
SENSOR_WINDOWS = (5, 20)  # short and long rolling means of each sensor
MIN_BASELINE_ROWS = 5     # a system needs this many earlier readings before we trust its own average


def template_feature_columns(df: pd.DataFrame):
    """The current-row features of the course template: (categorical_cols, numeric_cols)."""
    categorical = [c for c in CATEGORICAL_COLS if c in df.columns]
    excluded = NON_FEATURE_COLS | set(categorical)
    numeric = [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]
    return categorical, numeric


def _codes(series: pd.Series, vocab) -> np.ndarray:
    """Integer codes from a fixed vocabulary (vocab[0] -> 0, vocab[1] -> 1, ...).

    Unknown or missing values become NaN, which LightGBM handles as "missing".
    """
    codes = pd.Categorical(series, categories=vocab).codes.astype(float)
    codes[codes < 0] = np.nan  # pandas uses -1 for "not in the vocabulary"
    return codes


class SequenceHelper:
    """Fast "within one system" operations on a frame sorted by (sequence_id, event_index).

    The whole training set is one long column of rows, with the systems one after another. These
    helpers work on that long column at once (vectorised, no Python loop over systems), but never
    let values leak from one system into the next.
    """

    def __init__(self, df: pd.DataFrame):
        self.key = df["sequence_id"].to_numpy()
        self.idx = df["event_index"].to_numpy()  # 0, 1, 2, ... within each system
        self.group = df.groupby("sequence_id", sort=False)

    def shift(self, values, k: int, fill=np.nan) -> np.ndarray:
        """The value from k rows earlier in the same system.

        Example for one system, k = 1:  [a, b, c, d]  ->  [fill, a, b, c]
        We shift the whole long column by k rows, then reset the first k rows of every system
        (event_index < k), because those values came from the end of the previous system.
        """
        values = np.asarray(values, dtype=float)
        out = np.full(len(values), fill, dtype=float)
        if k < len(values):
            out[k:] = values[:-k]
            out[self.idx < k] = fill
        return out

    def cumsum(self, values) -> np.ndarray:
        """Running total within each system: [1, 0, 1, 1] -> [1, 1, 2, 3]."""
        values = pd.Series(np.asarray(values, dtype=float))
        return values.groupby(self.key, sort=False).cumsum().to_numpy()

    def window_sum(self, values, w: int) -> np.ndarray:
        """Sum over the last w rows, including the current one (fewer rows at the start of a system).

        Uses running totals: sum of rows t-w+1 .. t  =  cumsum[t] - cumsum[t-w].
        """
        running_total = self.cumsum(values)
        return running_total - self.shift(running_total, w, fill=0.0)

    def ffill(self, values) -> np.ndarray:
        """Forward fill within each system: [nan, 3, nan, nan, 5] -> [nan, 3, 3, 3, 5]."""
        values = pd.Series(np.asarray(values, dtype=float))
        return values.groupby(self.key, sort=False).ffill().to_numpy()


# --- feature groups ---------------------------------------------------------------------------------
# Each function returns a dict {column name: array with one value per row}.

def _current_features(df, seq):
    """The current row as in the course template: categorical codes, severity, shift and all 16 sensors."""
    out = {f"current__{col}": _codes(df[col], VOCAB[col]) for col in VOCAB}
    out["current__severity"] = df["severity"].to_numpy(float)
    out["current__shift_code"] = df["shift_code"].to_numpy(float)
    for sensor in ALL_SENSORS:
        out[f"current__{sensor}"] = df[sensor].to_numpy(float)
    return out


def _position_features(df, seq):
    """How many events we have seen so far, and the time since the system's first event.

    These helped very little in the ablations (adding them to the current row: -0.005).
    """
    first_timestamp = df.groupby("sequence_id", sort=False)["timestamp"].transform("first").to_numpy()
    return {
        "position__events_seen": seq.idx + 1.0,
        "position__elapsed_time": df["timestamp"].to_numpy(float) - first_timestamp,
    }


def _lag_features(df, seq):
    """The event types of the previous N_LAGS events, and the previous severity.

    Why: the last few events say a lot about the next one (in the EDA, n-gram models improve up to
    order 3). Adding lags to the current row helps (-0.126), but once counts and recency are there
    they add almost nothing (removing them from the full set: +0.003).
    """
    event_code = _codes(df["event_type"], EVENTS)
    out = {}
    for k in range(1, N_LAGS + 1):
        out[f"lags__event_lag{k}"] = seq.shift(event_code, k)
    out["lags__severity_lag1"] = seq.shift(df["severity"].to_numpy(float), 1)
    return out


def _count_features(df, seq):
    """For each event type: its share among the last 10 and 50 events, and since the start.

    Why: a system that has produced many warnings recently is in a different state from a quiet one.
    Adding this group to the current row: -0.137.
    """
    event_code = _codes(df["event_type"], EVENTS)
    out = {}
    events_seen = seq.idx + 1.0
    for j, name in enumerate(EVENTS):
        is_this_event = (event_code == j).astype(float)  # 1.0 where the row is this event type
        for w in COUNT_WINDOWS:
            # Divide by the number of rows in the window (fewer than w at the start of a system).
            out[f"counts__frac_last{w}_{name}"] = seq.window_sum(is_this_event, w) / np.minimum(events_seen, w)
        out[f"counts__frac_all_{name}"] = seq.cumsum(is_this_event) / events_seen
    return out


def _recency_features(df, seq):
    """For each event type: how many events and how much time since it last happened.

    NaN if it has not happened yet in this system.
    Why: these 28 numbers summarise the whole history, a long memory that does not blow up the way
    long n-grams do. It is the most useful group: adding it to the current row improves the log loss
    by 0.188, and removing it from the full set costs 0.043, the largest removal effect.
    """
    event_code = _codes(df["event_type"], EVENTS)
    timestamp = df["timestamp"].to_numpy(float)
    out = {}
    for j, name in enumerate(EVENTS):
        is_this_event = event_code == j
        # Keep the index (and time) only on rows of this event type, then forward-fill: every row
        # then holds the index (and time) of the most recent occurrence at or before it.
        last_index = seq.ffill(np.where(is_this_event, seq.idx, np.nan))
        last_time = seq.ffill(np.where(is_this_event, timestamp, np.nan))
        out[f"recency__events_since_{name}"] = seq.idx - last_index
        out[f"recency__time_since_{name}"] = timestamp - last_time
    return out


def _time_features(df, seq):
    """Time gaps between events: the last gap, recent averages, and how busy the last 5 time units were.

    Why: the brief says that events arriving faster than usual can matter; a burst of quick events
    often means trouble.
    """
    timestamp = df["timestamp"].to_numpy(float)
    gap = timestamp - seq.shift(timestamp, 1)  # time since the previous event; NaN at the first event
    has_gap = ~np.isnan(gap)
    gap_or_zero = np.where(has_gap, gap, 0.0)
    out = {"time__gap": gap, "time__log_gap": np.log(gap)}
    for w in GAP_WINDOWS:
        n_gaps = seq.window_sum(has_gap, w)
        mean = seq.window_sum(gap_or_zero, w) / np.where(n_gaps > 0, n_gaps, np.nan)
        out[f"time__gap_mean{w}"] = mean
        # Standard deviation from  E[gap^2] - E[gap]^2  (clipped at 0 against rounding errors).
        mean_of_squares = seq.window_sum(gap_or_zero ** 2, w) / np.where(n_gaps > 1, n_gaps, np.nan)
        out[f"time__gap_std{w}"] = np.sqrt(np.maximum(mean_of_squares - mean ** 2, 0.0))
    n_all = seq.cumsum(has_gap)
    mean_all = seq.cumsum(gap_or_zero) / np.where(n_all > 0, n_all, np.nan)
    out["time__gap_mean_all"] = mean_all
    out["time__rate_ratio5"] = mean_all / out["time__gap_mean5"]  # > 1: events arriving faster than usual

    # Number of events in the last TIME_WINDOW time units (including the current one).
    # Trick: put all systems on one time axis, each shifted by 1000 time units (timestamps are below
    # 500, so systems never overlap). For every row, searchsorted finds the first row whose time is
    # >= (time - TIME_WINDOW); the count is then just the distance between the two row positions.
    system_number = pd.factorize(seq.key)[0].astype(float)
    axis = system_number * 1000.0 + timestamp
    window_start = np.searchsorted(axis, axis - TIME_WINDOW, side="left")
    out[f"time__events_last{TIME_WINDOW:g}t"] = np.arange(len(timestamp)) - window_start + 1.0
    return out


def _sensor_features(df, seq):
    """Sensor readings compared with the system's own past, recent trends, and probe disagreement.

    Why: systems differ (one runs hot, another runs cool), so a raw temperature means little.
    "Hotter than this system usually is" means more. Only strictly earlier rows of the same system
    are used for its baseline, never the whole sequence.
    On their own these help (adding them to the current row: -0.041), but little once the history
    features are there (removing them from the full set: +0.003).
    """
    out = {}
    for sensor in SIGNAL_SENSORS:
        x = df[sensor].to_numpy(float)
        observed = ~np.isnan(x)
        x_or_zero = np.where(observed, x, 0.0)

        # Baseline: mean and std of this sensor over the system's earlier rows (rows < t).
        # cumsum includes row t, so we shift it by one row to keep only the strictly earlier rows.
        n_past = seq.shift(seq.cumsum(observed), 1, fill=0.0)
        sum_past = seq.shift(seq.cumsum(x_or_zero), 1, fill=0.0)
        sum_sq_past = seq.shift(seq.cumsum(x_or_zero ** 2), 1, fill=0.0)
        enough_history = n_past >= MIN_BASELINE_ROWS
        mean_past = np.where(enough_history, sum_past / np.maximum(n_past, 1), np.nan)
        std_past = np.sqrt(np.maximum(sum_sq_past / np.maximum(n_past, 1) - mean_past ** 2, 0.0))
        out[f"sensors__{sensor}_dev"] = x - mean_past
        out[f"sensors__{sensor}_z"] = (x - mean_past) / np.where(std_past > 1e-9, std_past, np.nan)

        # Rolling means over the last 5 and 20 rows (ignoring missing readings).
        rolling_mean = {}
        for w in SENSOR_WINDOWS:
            n_observed = seq.window_sum(observed, w)
            rolling_mean[w] = seq.window_sum(x_or_zero, w) / np.where(n_observed > 0, n_observed, np.nan)
        short_window, long_window = SENSOR_WINDOWS
        out[f"sensors__{sensor}_mean{short_window}_dev"] = rolling_mean[short_window] - mean_past
        out[f"sensors__{sensor}_trend"] = rolling_mean[short_window] - rolling_mean[long_window]  # > 0: rising lately
        out[f"sensors__{sensor}_diff1"] = x - seq.shift(x, 1)  # change since the previous row

    # Two probes measure the same quantity; when they disagree, a sensor may be unreliable.
    probe_pairs = [("temperature_reading", "temp_probe_b", "temp"), ("vibration_reading", "vibration_probe_b", "vib")]
    for probe_a, probe_b, name in probe_pairs:
        diff = df[probe_a].to_numpy(float) - df[probe_b].to_numpy(float)
        out[f"sensors__{name}_probe_diff"] = diff
        abs_diff = np.abs(diff)
        observed = ~np.isnan(abs_diff)
        n_observed = seq.window_sum(observed, 5)
        abs_diff_sum = seq.window_sum(np.where(observed, abs_diff, 0.0), 5)
        out[f"sensors__{name}_probe_absdiff_mean5"] = abs_diff_sum / np.where(n_observed > 0, n_observed, np.nan)
    return out


def _missing_features(df, seq):
    """How many sensor readings are missing in the current row and in the last 10 rows.

    In the EDA, missing readings looked random, and this group made no measurable difference
    (kept so the ablation can show that).
    """
    n_missing = df[ALL_SENSORS].isna().sum(axis=1).to_numpy(float)
    return {"missing__n_missing": n_missing, "missing__n_missing_last10": seq.window_sum(n_missing, 10)}


GROUP_BUILDERS = {
    "current": _current_features,
    "position": _position_features,
    "lags": _lag_features,
    "counts": _count_features,
    "recency": _recency_features,
    "time": _time_features,
    "sensors": _sensor_features,
    "missing": _missing_features,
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
# Features that LightGBM should treat as categories (codes) rather than as ordered numbers.
CATEGORICAL_FEATURES = [f"current__{col}" for col in VOCAB] + [f"lags__event_lag{k}" for k in range(1, N_LAGS + 1)]


def build_features(df: pd.DataFrame, groups=FEATURE_GROUPS) -> pd.DataFrame:
    """Features for every row of `df` (any number of whole or cut-off sequences).

    Returns a frame in the order of df sorted by (sequence_id, event_index): the keys sequence_id
    and event_index, followed by the feature columns of the chosen groups (float32).
    """
    df = df.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)
    expected_index = df.groupby("sequence_id").cumcount().to_numpy()  # 0, 1, 2, ... per system
    if not (df["event_index"].to_numpy() == expected_index).all():
        raise ValueError("event_index must be contiguous from 0 within each sequence")
    seq = SequenceHelper(df)
    columns = {}
    for group in groups:
        columns.update(GROUP_BUILDERS[group](df, seq))
    features = pd.DataFrame(columns).astype(np.float32)
    features.insert(0, "event_index", df["event_index"].to_numpy())
    features.insert(0, "sequence_id", df["sequence_id"].to_numpy())
    return features


def group_columns(columns, groups) -> list:
    """The feature columns that belong to the given groups (by their name prefix)."""
    prefixes = tuple(f"{group}__" for group in groups)
    return [c for c in columns if c.startswith(prefixes)]


def feature_table(train: pd.DataFrame, groups=FEATURE_GROUPS) -> pd.DataFrame:
    """The features of every training row that has a next event, plus that next event as `target`."""
    targets = add_next_event_target(train)[["sequence_id", "event_index", "target"]]
    features = build_features(train, groups)
    return features.merge(targets, on=["sequence_id", "event_index"], how="inner", validate="one_to_one")
