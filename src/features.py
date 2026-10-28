"""Feature construction. Every feature for row t may only use rows <= t of the same sequence."""
import pandas as pd

CATEGORICAL_COLS = [
    "event_type", "subsystem", "shift_code", "operator_group", "device_family", "firmware_channel",
]
# Identifiers and absolute position/time, excluded from the current-row baseline as in the template.
NON_FEATURE_COLS = {"sequence_id", "event_index", "timestamp", "target"}


def template_feature_columns(df: pd.DataFrame):
    """Current-row features of the course template: (categorical_cols, numeric_cols)."""
    categorical = [c for c in CATEGORICAL_COLS if c in df.columns]
    excluded = NON_FEATURE_COLS | set(categorical)
    numeric = [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]
    return categorical, numeric
