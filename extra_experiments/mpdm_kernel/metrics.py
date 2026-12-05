"""PSNR, SSIM, and subsampled exact W2. LPIPS is recorded only when the package and weights exist."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def clipped_image_metrics(raw, truth):
    raw = np.asarray(raw, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    outside = (raw < 0.0) | (raw > 1.0)
    restored = np.clip(raw, 0.0, 1.0)
    rows = []
    for index in range(raw.shape[0]):
        estimate = restored[index]
        target = truth[index]
        if estimate.ndim == 3:
            estimate = estimate[0]
            target = target[0]
        rows.append({
            "psnr": float(peak_signal_noise_ratio(target, estimate, data_range=1.0)),
            "ssim": float(structural_similarity(target, estimate, data_range=1.0)),
            "outside_fraction": float(outside[index].mean()),
        })
    return {
        "per_image": rows,
        "psnr_mean": float(np.mean([row["psnr"] for row in rows])),
        "ssim_mean": float(np.mean([row["ssim"] for row in rows])),
        "outside_fraction": float(outside.mean()),
        "data_range": 1.0,
        "ssim": "skimage.metrics.structural_similarity",
        "lpips_status": "unavailable",
    }


def wasserstein2(left, right, generator, limit=512):
    left = np.asarray(left, dtype=np.float64).reshape(len(left), -1)
    right = np.asarray(right, dtype=np.float64).reshape(len(right), -1)
    if left.shape[0] > int(limit):
        left = left[generator.choice(left.shape[0], size=int(limit), replace=False)]
    if right.shape[0] > int(limit):
        right = right[generator.choice(right.shape[0], size=int(limit), replace=False)]
    cost = np.square(left[:, None, :] - right[None, :, :]).sum(axis=-1)
    row, column = linear_sum_assignment(cost)
    return {
        "w2": float(np.sqrt(cost[row, column].mean())),
        "n": int(left.shape[0]),
        "solver": "scipy.optimize.linear_sum_assignment",
        "cost": "squared Euclidean, then square root of the mean assigned cost",
        "subsampled": True,
    }
