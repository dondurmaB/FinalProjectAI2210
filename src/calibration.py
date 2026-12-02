"""Temperature scaling and calibration diagnostics.

A model is "calibrated" when its probabilities can be trusted: among the predictions made with 70%
confidence, about 70% should be right. Neural networks are often overconfident, which log loss
punishes hard.

Temperature scaling fixes this with a single number T:

    p_T(class)  is proportional to  p(class) ** (1 / T)      (= softmax(log p / T))

* T > 1 flattens the distribution (less confident),
* T < 1 sharpens it (more confident),
* T = 1 changes nothing.

The order of the classes never changes, only the confidence. T is fitted on the inner validation
split of each training fold, never on the fold that is being scored.
"""
import numpy as np
from scipy.optimize import minimize_scalar


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Rescale probabilities [n, classes] with temperature T; each row still sums to 1."""
    scaled_log_p = np.log(np.clip(proba, 1e-15, 1.0)) / temperature
    # Subtracting the row maximum before exp() avoids overflow; it does not change the result,
    # because the constant cancels when we divide by the row sum.
    scaled_log_p -= scaled_log_p.max(axis=1, keepdims=True)
    p = np.exp(scaled_log_p)
    return p / p.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, y: np.ndarray, bounds=(0.25, 4.0)) -> float:
    """The temperature T that minimises the log loss of apply_temperature(proba, T).

    y holds integer class labels (column numbers of `proba`). The search runs over log(T), between
    log(0.25) and log(4), so that T stays positive and making the model twice as confident or half
    as confident are equally far from T = 1.
    """
    rows = np.arange(len(y))

    def log_loss_at(log_t):
        p = apply_temperature(proba, np.exp(log_t))
        return -np.log(p[rows, y]).mean()

    result = minimize_scalar(log_loss_at, bounds=np.log(bounds), method="bounded")
    return float(np.exp(result.x))


def reliability_table(proba: np.ndarray, y: np.ndarray, n_bins: int = 10):
    """Calibration of the top prediction, and the expected calibration error (ECE).

    The predictions are grouped by confidence (the largest probability) into n_bins bins of equal
    width. In each bin we compare the mean confidence with the accuracy (how often the top class was
    right). ECE is the average gap between the two, weighted by the share of predictions in the bin:
    0 means perfectly calibrated.

    Returns (rows, ece), with one row per non-empty bin.
    """
    confidence = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    bin_of = np.clip(np.digitize(confidence, edges) - 1, 0, n_bins - 1)  # bin number of each prediction
    rows, ece = [], 0.0
    for b in range(n_bins):
        in_bin = bin_of == b
        if in_bin.any():
            rows.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(in_bin.sum()),
                         "confidence": confidence[in_bin].mean(), "accuracy": correct[in_bin].mean()})
            ece += in_bin.mean() * abs(confidence[in_bin].mean() - correct[in_bin].mean())
    return rows, float(ece)
