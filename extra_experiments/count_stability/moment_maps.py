"""Log-domain feasible moment map for a positive conditional mean."""

import torch


def feasible_log_moment_map(log_mean, theta2, theta3, log_c2_model, log_c3_model):
    lm = log_mean.to(dtype=torch.float64)
    t2 = theta2.to(dtype=torch.float64)
    t3 = theta3.to(dtype=torch.float64)
    c2 = torch.as_tensor(log_c2_model, device=lm.device, dtype=torch.float64)
    c3 = torch.as_tensor(log_c3_model, device=lm.device, dtype=torch.float64)
    if not bool(torch.isfinite(lm).all() and torch.isfinite(t2).all() and torch.isfinite(t3).all()):
        raise ValueError("Nonfinite log-mean or gap head is outside this map")
    log_variance_gap = c2 + t2
    log_m2 = torch.logaddexp(2 * lm, log_variance_gap)
    log_lower3 = 2 * log_m2 - lm
    log_m3 = torch.logaddexp(log_lower3, c3 + t3)
    return {
        "log_m2": log_m2,
        "log_m3": log_m3,
        "log_variance_gap": log_variance_gap,
        "b2": log_m2 - c2,
        "b3": log_m3 - c3,
    }
