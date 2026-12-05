"""Count metrics that keep overflow and kernel saturation visible."""

import numpy as np
import torch
from scipy.stats import wasserstein_distance

from bench.count2d_run import median_gamma


def squared_distances(a, b, feature_chunk=32):
    """Pairwise squared distance in float64.

    Squares are accumulated from (x-y) before any cross-term of the raw values.
    Inputs are cast to float64 first, including when they arrive as float32.
    """
    left = torch.as_tensor(a, dtype=torch.float64)
    right = torch.as_tensor(b, dtype=torch.float64)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("expected arrays shaped [n, d] and [m, d]")
    width = int(left.shape[1])
    out = torch.zeros(left.shape[0], right.shape[0], dtype=torch.float64)
    for start in range(0, width, int(feature_chunk)):
        stop = min(width, start + int(feature_chunk))
        diff = left[:, start:stop].unsqueeze(1) - right[:, start:stop].unsqueeze(0)
        out = out + diff.square().sum(dim=-1)
    return out


def rbf_kernel(dist2, gamma):
    """exp(-gamma * ||x-y||^2). Finite nonnegative distances give values in (0, 1]."""
    log_kernel = -float(gamma) * dist2
    kernel = torch.exp(log_kernel)
    return kernel


def _mmd_from_kernels(kxx, kyy, kxy):
    n = int(kxx.shape[0])
    m = int(kyy.shape[0])
    kxx_off = (kxx.sum() - kxx.diag().sum()) / (n * (n - 1))
    kyy_off = (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
    return float(kxx_off + kyy_off - 2.0 * kxy.mean())


def evaluate_counts(generated, reference, subset=512, gamma_standardized=None, gamma_raw=None, freeze_reference=False):
    """Raw-count summaries plus an RBF MMD whose status is explicit.

    Bandwidth is fit on the standardized reference, which is the matrix that
    enters the kernel. A second bandwidth fit on the raw reference is recorded
    only as a diagnostic of the previous call.
    """
    gen = np.asarray(generated, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if not freeze_reference and ref.shape[0] > gen.shape[0]:
        ref = ref[: gen.shape[0]]
    finite = np.isfinite(gen)
    out = {
        "n": int(gen.shape[0]),
        "nonfinite_fraction": float((~finite).mean()) if gen.size else 1.0,
        "gene_mean_mae": None,
        "library_w1": None,
        "sliced_w1": None,
        "mmd2_rbf": None,
        "mmd_status": "empty",
        "kxy_zero_fraction": None,
        "generated_total_p50": None,
        "reference_total_p50": None,
    }
    if gen.size == 0 or ref.size == 0 or not bool(finite.all()):
        out["mmd_status"] = "nonfinite_input"
        return out
    gen_total = gen.sum(1)
    ref_total = ref.sum(1)
    out["generated_total_p50"] = float(np.median(gen_total))
    out["reference_total_p50"] = float(np.median(ref_total))
    out["gene_mean_mae"] = float(np.abs(gen.mean(0) - ref.mean(0)).mean())
    out["library_w1"] = float(wasserstein_distance(gen_total, ref_total))
    center = ref.mean(0)
    std = np.sqrt(np.maximum(ref.var(0), 1.0))
    gs = (gen - center) / std
    rs = (ref - center) / std
    rng = np.random.default_rng(20261125)
    dirs = rng.normal(size=(32, gs.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    out["sliced_w1"] = float(np.mean([wasserstein_distance(gs @ v, rs @ v) for v in dirs]))
    if gs.shape[0] < 2 or rs.shape[0] < 2:
        out["mmd_status"] = "too_few_rows"
        return out
    if gamma_standardized is None:
        gamma_std = median_gamma(rs, seed=2026)
        bandwidth_source = "refit_on_this_reference"
    else:
        gamma_std = float(gamma_standardized)
        bandwidth_source = "frozen"
    if gamma_raw is None:
        gamma_raw_value = median_gamma(ref, seed=2026)
    else:
        gamma_raw_value = float(gamma_raw)
    out["gamma_standardized"] = float(gamma_std)
    out["gamma_raw_reference"] = float(gamma_raw_value)
    out["bandwidth_source"] = bandwidth_source
    out["mmd_statistic"] = (
        "kxx and kyy are off-diagonal U-statistics; kxy is the mean of all cross pairs. "
        "The reported values are MMD^2."
    )
    take = min(int(subset), gs.shape[0], rs.shape[0])
    gi = rng.choice(gs.shape[0], size=take, replace=False)
    ri = rng.choice(rs.shape[0], size=take, replace=False)
    x = torch.as_tensor(gs[gi], dtype=torch.float64)
    y = torch.as_tensor(rs[ri], dtype=torch.float64)
    out["bandwidth_rule_standardized"] = "exp(-||x-y||^2 / median_sqdist_of_standardized_reference)"
    out["bandwidth_rule_raw_reference"] = "exp(-||x-y||^2 / median_sqdist_of_raw_reference)"
    measured = _kernel_mmd(x, y, gamma_std)
    raw_bandwidth = _kernel_mmd(x, y, gamma_raw_value)
    out.update(measured)
    out["mmd_standardized_bandwidth"] = measured["mmd2_rbf"]
    out["mmd_raw_reference_bandwidth"] = raw_bandwidth["mmd2_rbf"]
    out["raw_reference_bandwidth_status"] = raw_bandwidth["mmd_status"]
    return out


def _kernel_mmd(x, y, gamma):
    dxx = squared_distances(x, x)
    dxy = squared_distances(x, y)
    dyy = squared_distances(y, y)
    distance_finite = bool(torch.isfinite(dxx).all() and torch.isfinite(dxy).all() and torch.isfinite(dyy).all())
    if not distance_finite:
        return {
            "mmd2_rbf": None,
            "mmd_status": "gram_overflow",
            "kxy_zero_fraction": None,
            "kxx_offdiag_zero_fraction": None,
            "kernel_min": None,
            "kernel_max": None,
            "kernel_nonfinite_fraction": None,
        }
    kxx = rbf_kernel(dxx, gamma)
    kxy = rbf_kernel(dxy, gamma)
    kyy = rbf_kernel(dyy, gamma)
    kernels = torch.cat([kxx.reshape(-1), kxy.reshape(-1), kyy.reshape(-1)])
    nonfinite = ~torch.isfinite(kernels)
    if bool(nonfinite.any()) or bool((kernels < 0).any()) or bool((kernels > 1).any()):
        return {
            "mmd2_rbf": None,
            "mmd_status": "kernel_value_invalid",
            "kxy_zero_fraction": None,
            "kxx_offdiag_zero_fraction": None,
            "kernel_min": None,
            "kernel_max": None,
            "kernel_nonfinite_fraction": float(nonfinite.double().mean()),
        }
    off = ~torch.eye(kxx.shape[0], dtype=torch.bool)
    kxy_zero = float((kxy == 0).double().mean())
    kxx_zero = float((kxx[off] == 0).double().mean()) if bool(off.any()) else 1.0
    status = "reference_only_kernel" if kxy_zero >= 0.999 and kxx_zero >= 0.999 else "ok"
    return {
        "mmd2_rbf": _mmd_from_kernels(kxx, kyy, kxy),
        "mmd_status": status,
        "kxy_zero_fraction": kxy_zero,
        "kxx_offdiag_zero_fraction": kxx_zero,
        "kernel_min": float(kernels.min()),
        "kernel_max": float(kernels.max()),
        "kernel_nonfinite_fraction": 0.0,
    }
