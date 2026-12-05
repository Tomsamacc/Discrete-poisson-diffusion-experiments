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
    """L = u log(u/a) - u + a. The stable branches live in reliability_v1.numerics."""
    from reliability_v1.numerics import poisson_bregman

    return poisson_bregman(b, u)


def mean_bregman(b, u):
    return full_poisson_bregman(b, u).mean()
