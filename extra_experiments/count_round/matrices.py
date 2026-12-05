"""Sparse-safe row access and train-only scale statistics."""

import numpy as np
from scipy import sparse


def take_rows(matrix, index):
    index = np.asarray(index, dtype=np.int64)
    if index.ndim == 0:
        index = index.reshape(1)
    if sparse.issparse(matrix):
        return np.asarray(matrix[index].toarray(), dtype=np.float32)
    return np.asarray(matrix[index], dtype=np.float32)


def power_means(matrix, powers=(1, 2, 4, 6), block=2048):
    """Mean of X^p. Zeros stay in the denominator. Powers use logsumexp over rows."""
    n, dim = matrix.shape
    acc = {int(power): np.full(dim, -np.inf, dtype=np.float64) for power in powers}
    minimum = np.inf
    maximum = -np.inf
    for start in range(0, int(n), int(block)):
        if start and start % (int(block) * 50) == 0:
            print({"power_rows": start, "n": int(n)}, flush=True)
        block_values = take_rows(matrix, np.arange(start, min(int(n), start + int(block)))).astype(np.float64)
        minimum = min(minimum, float(block_values.min()))
        maximum = max(maximum, float(block_values.max()))
        for power, total in acc.items():
            logged = np.full(block_values.shape, -np.inf, dtype=np.float64)
            positive = block_values > 0
            logged[positive] = float(power) * np.log(block_values[positive])
            acc[power] = np.logaddexp(total, np.logaddexp.reduce(logged, axis=0))
    means = {}
    for power, total in acc.items():
        means[power] = np.exp(total - np.log(float(n)))
        means[power][np.isneginf(total)] = 0.0
    return means, {"n": int(n), "min": minimum, "max": maximum, "method": "row_chunk_logsumexp_float64"}


def signal_scale_dense_or_sparse(matrix):
    """Same rule as bench.train_count_matrix.gene_scale."""
    if sparse.issparse(matrix):
        scale = np.ones(matrix.shape[1], dtype=np.float64)
        columns = matrix.tocsc()
        for gene in range(columns.shape[1]):
            values = columns.data[columns.indptr[gene] : columns.indptr[gene + 1]]
            if values.size:
                scale[gene] = float(max(1.0, np.quantile(np.asarray(values, dtype=np.float64), 0.99)))
        return scale
    values = np.asarray(matrix, dtype=np.float64)
    return np.maximum(np.quantile(values, 0.99, axis=0), 1.0)


def log_scales(power_mean, scale):
    """c^X = max(1, sqrt(E[X^(2r)])), c^Y = c^X / s^r."""
    log_c_y = {}
    c_x = {}
    for order, power in ((1, 2), (2, 4), (3, 6)):
        mean_power = np.asarray(power_mean[power], dtype=np.float64)
        log_c = np.zeros_like(mean_power)
        positive = mean_power >= 1.0
        log_c[positive] = 0.5 * np.log(mean_power[positive])
        c_x[order] = np.exp(log_c)
        log_c_y[order] = log_c - order * np.log(np.asarray(scale, dtype=np.float64))
    return c_x, log_c_y
