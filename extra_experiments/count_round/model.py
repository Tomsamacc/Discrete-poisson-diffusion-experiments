"""Shared trunk with three explicit heads. Parameter count matches MomentMLP."""

import numpy as np
import torch
from count_stability.moment_maps import feasible_log_moment_map


def inv_softplus(value):
    value = np.asarray(value, dtype=np.float64)
    out = np.empty_like(value)
    small = value < 1e-6
    large = value > 20
    middle = ~small & ~large
    out[small] = np.log(np.maximum(value[small], 1e-30))
    out[large] = value[large]
    out[middle] = np.log(np.expm1(value[middle]))
    return out


class ProductionMoments(torch.nn.Module):
    def __init__(self, dim, width=128):
        super().__init__()
        self.dim = int(dim)
        self.width = int(width)
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(self.dim + 1, self.width),
            torch.nn.SiLU(),
            torch.nn.Linear(self.width, self.width),
            torch.nn.SiLU(),
            torch.nn.Linear(self.width, self.width),
            torch.nn.SiLU(),
        )
        self.head1 = torch.nn.Linear(self.width, self.dim)
        self.head2 = torch.nn.Linear(self.width, self.dim)
        self.head3 = torch.nn.Linear(self.width, self.dim)
        self.output_form = "softplus"
        self.kind = "softplus_fixed_mse"
        self.register_buffer("log_c1", torch.zeros(self.dim))
        self.register_buffer("log_c2", torch.zeros(self.dim))
        self.register_buffer("log_c3", torch.zeros(self.dim))

    def features(self, z, t):
        if t.ndim == 1:
            t = t.reshape(-1, 1)
        return self.trunk(torch.cat([z, t.to(dtype=z.dtype)], dim=1))

    def stable_log_mean(self, raw):
        from reliability_v1.numerics import log_mean_from_raw

        return log_mean_from_raw(raw, self.output_form, self.log_c1)

    def decode_mean(self, raw):
        """Physical mean is exp(authoritative log mean). Overflow stays nonfinite."""
        log_mean = self.stable_log_mean(raw)
        return torch.exp(log_mean), log_mean

    def mean_from_features(self, features):
        return self.decode_mean(self.head1(features))

    def predict(self, z, t):
        return self.mean_from_features(self.features(z, t))


def configure_mean(model, kind, prior_y, train_log_c1, log_c2, log_c3):
    model.kind = kind
    model.output_form = "softplus" if kind == "softplus_fixed_mse" else "log"
    device = next(model.parameters()).device
    with torch.no_grad():
        model.log_c1.copy_(torch.as_tensor(train_log_c1, dtype=torch.float32, device=device))
        model.log_c2.copy_(torch.as_tensor(log_c2, dtype=torch.float32, device=device))
        model.log_c3.copy_(torch.as_tensor(log_c3, dtype=torch.float32, device=device))
        for head in (model.head1, model.head2, model.head3):
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
        if model.output_form == "softplus":
            bias = inv_softplus(prior_y)
        else:
            bias = np.log(np.maximum(prior_y, 1e-30)) - np.asarray(train_log_c1, dtype=np.float64)
        model.head1.bias.copy_(torch.as_tensor(bias, dtype=torch.float32, device=device))


def init_gap_head(head, log_gap, log_c):
    with torch.no_grad():
        torch.nn.init.zeros_(head.weight)
        bias = np.asarray(log_gap, dtype=np.float64) - np.asarray(log_c, dtype=np.float64)
        head.bias.copy_(torch.as_tensor(bias, dtype=head.bias.dtype, device=head.bias.device))
    return {
        "floor": 1e-12,
        "fraction_raw_gap_floored": None,
        "bias_rule": "log(max(raw_gap, 1e-12)) - log(c)",
    }


def raw_gaps(prior_y, moment_y2, moment_y3):
    m1 = np.maximum(np.asarray(prior_y, dtype=np.float64), 1e-12)
    second = np.asarray(moment_y2, dtype=np.float64)
    third = np.asarray(moment_y3, dtype=np.float64)
    gap2 = second - np.square(m1)
    gap3 = third - np.square(second) / m1
    report = {
        "floor": 1e-12,
        "fraction_gap2_floored": float(np.mean(gap2 < 1e-12)),
        "fraction_gap3_floored": float(np.mean(gap3 < 1e-12)),
        "gap2_min": float(np.min(gap2)),
        "gap3_min": float(np.min(gap3)),
    }
    return np.log(np.maximum(gap2, 1e-12)), np.log(np.maximum(gap3, 1e-12)), report


def _scale_flat(log_c, reference):
    """Repeat a per-coordinate scale across the batch before masking."""
    scale = log_c.reshape(-1).to(device=reference.device, dtype=torch.float64)
    if reference.ndim == 1:
        return scale
    view = [1] * (reference.ndim - 1) + [-1]
    return scale.view(*view).expand_as(reference).reshape(-1)


def mapped_moments(model, mean, theta2, theta3, log_mean=None, order=3):
    """Feasible Y moments up to ``order``. A lower-order call does not read higher heads."""
    order = int(order)
    shape = mean.shape
    mean_flat = mean.reshape(-1)
    theta2_flat = None if theta2 is None else theta2.reshape(-1)
    theta3_flat = None if theta3 is None else theta3.reshape(-1)
    if log_mean is None:
        log_flat = torch.full(mean_flat.shape, float("-inf"), dtype=torch.float64, device=mean.device)
        keep = torch.isfinite(mean_flat) & (mean_flat > 0)
        if bool(keep.any()):
            log_flat = log_flat.clone()
            log_flat[keep] = mean_flat[keep].double().log()
    else:
        log_flat = log_mean.reshape(-1).to(dtype=torch.float64)
    usable = torch.isfinite(log_flat)
    if order >= 2:
        usable = usable & torch.isfinite(theta2_flat)
    if order >= 3:
        usable = usable & torch.isfinite(theta3_flat)
    result_m2 = torch.zeros_like(mean_flat, dtype=torch.float64)
    result_m3 = torch.zeros_like(mean_flat, dtype=torch.float64)
    b2 = torch.full_like(mean_flat, float("-inf"), dtype=torch.float64)
    b3 = torch.full_like(mean_flat, float("-inf"), dtype=torch.float64)
    positive = usable
    if order >= 2 and bool(usable.any()):
        theta3_use = theta3_flat if order >= 3 else torch.zeros_like(theta2_flat)
        mapped = feasible_log_moment_map(
            log_flat[usable],
            theta2_flat[usable].double(),
            theta3_use[usable].double(),
            _scale_flat(model.log_c2, mean)[usable],
            _scale_flat(model.log_c3, mean)[usable],
        )
        result_m2[usable] = torch.exp(mapped["log_m2"])
        b2[usable] = mapped["b2"]
        if order >= 3:
            result_m3[usable] = torch.exp(mapped["log_m3"])
            b3[usable] = mapped["b3"]
    return {
        "m1": mean,
        "m2": result_m2.reshape(shape),
        "m3": result_m3.reshape(shape),
        "b2": b2.reshape(shape),
        "b3": b3.reshape(shape),
        "fraction_positive_mean": float(positive.detach().float().mean()),
        "fraction_map_applied": float(positive.detach().float().mean()),
    }
