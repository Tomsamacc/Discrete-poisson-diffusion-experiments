"""Stable logs for the same parameterizations. This is not a new loss."""

import math

import torch


def log_softplus(raw):
    """log(softplus(raw)) in float64. A large negative finite raw stays finite.

    softplus(x) = log1p(exp(-abs(x))) + relu(x).
    For x < -40, log(softplus(x)) = x + log1p(-exp(x)/2 + ...), which is x
    once exp(x) underflows. That is not a structural zero.
    """
    x = raw.to(dtype=torch.float64)
    positive_input = x.clamp(min=0)
    moderate_input = x.clamp(min=-40, max=-1e-12)
    tiny_input = x.clamp(max=-40, min=-700)
    large = torch.log(positive_input + torch.log1p(torch.exp(-positive_input)))
    moderate = torch.log(torch.log1p(torch.exp(moderate_input)))
    asymptotic = x + torch.log1p(-0.5 * torch.exp(tiny_input))
    return torch.where(x >= 0, large, torch.where(x < -40, asymptotic, moderate))


def log_mean_from_raw(raw, output_form, log_c1=None):
    """log head: log(c1)+raw. softplus head: log_softplus(raw). Never log(exp(raw))."""
    raw64 = raw.to(dtype=torch.float64)
    if output_form == "softplus":
        return log_softplus(raw64)
    if output_form == "log":
        if log_c1 is None:
            raise ValueError("log output requires log_c1")
        scale = log_c1.detach().to(dtype=torch.float64, device=raw64.device).reshape(-1)
        view = [1] * (raw64.ndim - 1) + [-1]
        return raw64 + scale.view(*view)
    raise ValueError(output_form)


def poisson_bregman(log_prediction, target):
    """Full Bregman. Finite b is required. A true -inf prediction is not rewritten to 0.

    u=0 uses exp(b). Positive labels use a gap branch: a short series near 0,
    exp(b)-u-u*gap for a large positive gap, and u*(expm1(gap)-gap) for a
    negative gap. 0*log(0) is not evaluated.
    """
    log_prediction = log_prediction.to(dtype=torch.float64)
    target = target.to(dtype=torch.float64)
    if log_prediction.shape != target.shape:
        raise ValueError("Bregman shapes differ")
    if bool((target < 0).any()) or not bool(torch.isfinite(target).all()):
        raise FloatingPointError("Invalid Bregman target")
    if not bool(torch.isfinite(log_prediction).all()):
        raise FloatingPointError("Nonfinite log prediction")
    loss = torch.exp(log_prediction)
    positive = target > 0
    if bool(positive.any()):
        observed = target[positive]
        predicted = log_prediction[positive]
        gap = predicted - observed.log()
        value = torch.empty_like(gap)
        near = gap.abs() < 1e-3
        if bool(near.any()):
            small = gap[near]
            value[near] = observed[near] * (
                small.square() / 2
                + small.pow(3) / 6
                + small.pow(4) / 24
                + small.pow(5) / 120
                + small.pow(6) / 720
            )
        wide_positive = ~near & (gap > 0)
        if bool(wide_positive.any()):
            value[wide_positive] = torch.exp(predicted[wide_positive]) - observed[wide_positive] * (
                1.0 + gap[wide_positive]
            )
        wide_negative = ~near & (gap < 0)
        if bool(wide_negative.any()):
            signed = gap[wide_negative]
            value[wide_negative] = observed[wide_negative] * (torch.expm1(signed) - signed)
        loss = loss.clone()
        loss[positive] = value
    if not bool(torch.isfinite(loss).all()):
        raise FloatingPointError("Nonfinite Bregman value")
    return loss
