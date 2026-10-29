"""Temperature scaling and calibration diagnostics.

Temperature scaling divides the log-probabilities by one scalar T and renormalises: T > 1 softens
overconfident predictions, T < 1 sharpens underconfident ones. It never changes the predicted class
ranking, only how confident the model is. T is fitted on the inner validation split of each
training fold, never on the scored fold.
"""
import numpy as np
from scipy.optimize import minimize_scalar


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    z = np.log(np.clip(proba, 1e-15, 1.0)) / temperature
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, y: np.ndarray, bounds=(0.25, 4.0)) -> float:
    """T minimising the log loss of apply_temperature(proba, T) against integer labels y."""
    rows = np.arange(len(y))

    def nll(log_t):
        return -np.log(apply_temperature(proba, np.exp(log_t))[rows, y]).mean()

    result = minimize_scalar(nll, bounds=np.log(bounds), method="bounded")
    return float(np.exp(result.x))


def reliability_table(proba: np.ndarray, y: np.ndarray, n_bins: int = 10):
    """Top-label reliability: per confidence bin, mean confidence vs accuracy; and the ECE."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = which == b
        if m.any():
            rows.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()),
                         "confidence": conf[m].mean(), "accuracy": correct[m].mean()})
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return rows, float(ece)
