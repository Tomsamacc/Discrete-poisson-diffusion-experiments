"""Full nonnegative Poisson Bregman. CIFAR losses are not changed."""

import torch


def normalized_power(y, order, log_c):
    """u = Y^order / c, with zeros kept and logs taken only on positive labels."""
    target = torch.zeros(y.shape, dtype=torch.float64, device=y.device)
    positive = y > 0
    if bool(positive.any()):
        log_scale = log_c.to(device=y.device, dtype=torch.float64).view(*([1] * (y.ndim - 1)), -1)
        target[positive] = torch.exp(
            float(order) * y[positive].double().log() - log_scale.expand_as(y)[positive]
        )
    return target


def full_poisson_bregman(b, u):
    """L = u log(u/a) - u + a, with a = exp(b) and 0 log 0 = 0.

    Positive labels use u * (expm1(d) - d), d = log(a/u). Very small d uses
    the power series. Zero labels contribute exp(b) and never take log(0).
    """
    log_prediction = b.to(dtype=torch.float64)
    target = u.to(dtype=torch.float64)
    if log_prediction.shape != target.shape:
        raise ValueError("Bregman shapes differ")
    if bool((target < 0).any()):
        raise FloatingPointError(f"Negative target {float(target.min())}")
    if not bool(torch.isfinite(target).all()):
        raise FloatingPointError("Nonfinite target")
    if not bool(torch.isfinite(log_prediction).all()):
        raise FloatingPointError("Nonfinite log prediction")
    zero = target == 0
    loss = torch.exp(log_prediction)
    positive = ~zero
    if bool(positive.any()):
        safe_target = torch.where(positive, target, torch.ones_like(target))
        gap = log_prediction - safe_target.log()
        series = (
            gap.square() / 2
            + gap.pow(3) / 6
            + gap.pow(4) / 24
            + gap.pow(5) / 120
            + gap.pow(6) / 720
        )
        stable = torch.where(gap.abs() < 1e-3, series, torch.expm1(gap) - gap)
        loss = torch.where(zero, loss, safe_target * stable)
    if not bool(torch.isfinite(loss).all()):
        raise FloatingPointError("Nonfinite Bregman value")
    return loss


def mean_bregman(b, u):
    return full_poisson_bregman(b, u).mean()
