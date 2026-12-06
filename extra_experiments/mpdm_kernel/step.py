"""Coordinate-wise Poisson, NB, and Two-Poisson increments with one shared mean."""

import math

import torch


LIMIT_VARIANCE = 1e-12
FLOAT_DISC = 1e-10
FLOAT_WEIGHT = 1e-6


def _gamma_noise(shape, generator):
    try:
        return torch._standard_gamma(shape, generator=generator)
    except TypeError:
        return torch._standard_gamma(shape)


def _poisson(rate, generator):
    try:
        return torch.poisson(rate, generator=generator)
    except TypeError:
        return torch.poisson(rate)


def parameters(kind, m1, m2, m3):
    """Float64 moment matching. Infeasible coordinates are flagged, not clamped into a new mean."""
    mean = m1.to(dtype=torch.float64)
    out = {
        "mean": mean,
        "rate": torch.zeros_like(mean),
        "limit": torch.zeros_like(mean, dtype=torch.bool),
        "float_fix": torch.zeros_like(mean, dtype=torch.bool),
        "infeasible": ~torch.isfinite(mean) | (mean < -1e-8),
        "atom": None,
        "weight": None,
    }
    finite_positive = torch.isfinite(mean) & (mean >= -1e-8)
    mean = torch.where(finite_positive, mean.clamp_min(0.0), torch.zeros_like(mean))
    out["mean"] = mean
    scale = torch.maximum(mean.square(), torch.ones_like(mean))
    tol = 256.0 * torch.finfo(torch.float64).eps * scale
    zero = finite_positive & (mean <= 1e-12)
    if kind == "poisson":
        out["rate"] = mean
        out["limit"] = zero
        out["infeasible"] = ~finite_positive
        return out
    second = m2.to(dtype=torch.float64)
    variance = second - mean.square()
    negative = variance < -tol
    point_variance = (~negative) & (variance.abs() <= tol) & torch.isfinite(second)
    zero_consistent = zero & point_variance & (second.abs() <= tol)
    out["limit"] = torch.where(zero, zero_consistent, point_variance & finite_positive)
    if kind == "nb":
        active = finite_positive & ~zero & ~negative & ~out["limit"] & torch.isfinite(second) & (variance > 0)
        shape = torch.ones_like(mean)
        rate = torch.ones_like(mean)
        shape = torch.where(active, mean.square() / variance.clamp_min(torch.finfo(torch.float64).tiny), shape)
        rate = torch.where(active, shape / mean.clamp_min(torch.finfo(torch.float64).tiny), rate)
        mixed = torch.where(active, shape / rate, mean)
        out["rate"] = torch.where(out["limit"], mean, mixed)
        out["shape"] = shape
        out["nb_rate"] = rate
        out["infeasible"] = ~(out["limit"] | active)
        return out
    third = m3.to(dtype=torch.float64)
    tol3 = 256.0 * torch.finfo(torch.float64).eps * torch.maximum(scale, third.abs())
    third_matches_point = torch.isfinite(third) & ((third - mean.pow(3)).abs() <= tol3)
    out["limit"] = out["limit"] & third_matches_point & torch.isfinite(third)
    active = finite_positive & ~zero & ~negative & ~out["limit"] & torch.isfinite(second) & torch.isfinite(third) & (variance > 0)
    safe_variance = torch.where(active, variance, torch.ones_like(variance))
    slope = (third - mean * second) / safe_variance
    product = (mean * third - second.square()) / safe_variance
    discriminant = slope.square() - 4.0 * product
    floor = (-FLOAT_DISC * scale < discriminant) & (discriminant < 0)
    discriminant = torch.where(floor, torch.zeros_like(discriminant), discriminant)
    usable = active & (discriminant >= 0)
    root = torch.sqrt(torch.where(usable, discriminant, torch.zeros_like(discriminant)))
    larger = 0.5 * (slope + root)
    smaller = 0.5 * (slope - root)
    gap = (larger - smaller).clamp_min(torch.finfo(torch.float64).tiny)
    weight_small = (larger - mean) / gap
    weight_fix = usable & ((weight_small < 0) | (weight_small > 1)) & (weight_small > -FLOAT_WEIGHT) & (weight_small < 1.0 + FLOAT_WEIGHT)
    weight_small = torch.where(weight_fix, weight_small.clamp(0.0, 1.0), weight_small)
    negative_atom = usable & ((smaller < -1e-8) | (larger < -1e-8))
    small_negative = usable & ~negative_atom & ((smaller < 0) | (larger < 0))
    smaller = torch.where(small_negative, smaller.clamp_min(0.0), smaller)
    larger = torch.where(small_negative, larger.clamp_min(0.0), larger)
    matched = weight_small * smaller + (1.0 - weight_small) * larger
    mean_ok = (matched - mean).abs() <= (1e-6 * scale.sqrt().clamp_min(1.0))
    good = usable & ~negative_atom & (weight_small >= 0) & (weight_small <= 1) & mean_ok
    out["float_fix"] = good & (floor | weight_fix | small_negative)
    out["atom"] = torch.stack([smaller, larger], dim=-1)
    out["weight"] = weight_small
    out["rate"] = torch.where(good, matched, torch.where(out["limit"], mean, torch.zeros_like(mean)))
    out["infeasible"] = ~(good | out["limit"])
    return out


def increment(kind, m1, m2, m3, step, generator):
    prepared = parameters(kind, m1, m2, m3)
    mean = prepared["mean"]
    noise_shape = torch.ones_like(mean)
    if kind == "nb":
        noise_shape = torch.where(prepared["infeasible"] | prepared["limit"], noise_shape, prepared["shape"])
    gamma_draw = _gamma_noise(noise_shape, generator)
    uniform = torch.rand(mean.shape, dtype=torch.float64, device=mean.device, generator=generator)
    rate = mean.clone()
    if kind == "nb":
        active = ~(prepared["infeasible"] | prepared["limit"])
        rate = torch.where(active, gamma_draw / prepared["nb_rate"], rate)
    elif kind == "twopois":
        active = ~(prepared["infeasible"] | prepared["limit"])
        atoms = prepared["atom"]
        chosen = torch.where(uniform >= prepared["weight"], atoms[..., 1], atoms[..., 0])
        rate = torch.where(active, chosen, rate)
    rate64 = float(step) * rate
    bad_rate = prepared["infeasible"] | ~torch.isfinite(rate64) | (rate64 < 0)
    safe = torch.where(bad_rate, torch.zeros_like(rate64), rate64)
    draw = _poisson(safe, generator)
    draw = torch.where(bad_rate | ~torch.isfinite(draw) | (draw < 0), torch.full_like(draw, float("nan")), draw)
    error = (prepared["rate"] - mean).abs()
    feasible = ~prepared["infeasible"]
    prepared["max_abs_mean_error"] = float(error[feasible].max()) if bool(feasible.any()) else 0.0
    return draw.to(dtype=m1.dtype), prepared
