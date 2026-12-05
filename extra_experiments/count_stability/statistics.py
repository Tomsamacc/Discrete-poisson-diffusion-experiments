"""Fixed training-set moment scales. Validation and test rows do not update them."""

import numpy as np


def rms_log_scale(counts, order):
    """Per-coordinate log c_r with c_r = max(1, sqrt(mean X^{2r})).

    Zeros contribute nothing to the power sum. An all-zero coordinate has c_r = 1.
    """
    if order not in (1, 2, 3):
        raise ValueError("order must be 1, 2, or 3")
    values = np.asarray(counts, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("counts must have shape [samples, coordinates]")
    if np.any(values < 0) or not np.all(np.isfinite(values)):
        raise ValueError("counts must be finite and nonnegative")
    n_samples, n_coordinates = values.shape
    power = 2 * int(order)
    log_scale = np.full(n_coordinates, -np.inf, dtype=np.float64)
    all_zero = np.ones(n_coordinates, dtype=bool)
    for start in range(0, n_samples, 4096):
        block = values[start : start + 4096]
        positive = block > 0
        all_zero &= ~np.any(positive, axis=0)
        logs = np.full(block.shape, -np.inf, dtype=np.float64)
        logs[positive] = power * np.log(block[positive])
        log_scale = np.logaddexp(log_scale, np.logaddexp.reduce(logs, axis=0))
    log_mean = log_scale - np.log(float(n_samples))
    log_c = np.maximum(0.0, 0.5 * log_mean)
    log_c[all_zero] = 0.0
    return log_c, all_zero


def normalized_power(counts, order, log_scale):
    """T = X^r / c_r. Zero counts stay zero and are not sent through log."""
    values = np.asarray(counts, dtype=np.float64)
    scale = np.exp(np.asarray(log_scale, dtype=np.float64))
    return np.power(values, int(order)) / scale
