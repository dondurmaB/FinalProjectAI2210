"""Multiclass log loss, the project metric."""
import numpy as np
from sklearn.metrics import log_loss


def multiclass_logloss(y_true, proba: np.ndarray, classes) -> float:
    """Mean of -log p(true class). `proba` columns must follow `classes`."""
    proba = np.asarray(proba, dtype=float)
    if not np.allclose(proba.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Predicted probabilities do not sum to 1.")
    return float(log_loss(y_true, proba, labels=list(classes)))
