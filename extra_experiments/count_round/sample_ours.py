"""Audited quadratic exposure sampler. A terminal decoder forward counts as NFE."""

import numpy as np
import torch

from bench.kernels import prepare, sample
from bench.train_count_matrix import exposure
from count_round.model import mapped_moments


def apply_increment(z, increment):
    bad = (~torch.isfinite(increment).all(dim=1)) | (increment < 0).any(dim=1)
    kept = increment.clone()
    kept[bad] = 0
    updated = z + kept.to(dtype=z.dtype)
    bad = bad | (~torch.isfinite(updated).all(dim=1)) | (updated < z).any(dim=1)
    return updated, bad


def _moments(model, z, t):
    features = model.features(z, t)
    raw = model.head1(features)
    mean, _ = model.decode_mean(raw)
    log_mean = model.stable_log_mean(raw)
    theta2 = model.head2(features)
    theta3 = model.head3(features)
    mapped = mapped_moments(model, mean, theta2, theta3, log_mean)
    mapped["log_m1"] = log_mean
    return mapped


def rollout(model, scale, steps, n_paths, seed, device):
    """V2 numeric failures: nonfinite mean, negative increment, decreasing state, nonfinite state."""
    model.eval()
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)
    z = torch.zeros(int(n_paths), int(scale.shape[0]), device=device)
    gammas = exposure(int(steps), 100.0, device)
    failed = torch.zeros(int(n_paths), dtype=torch.bool, device=device)
    negative_mean = 0
    fallback = 0
    forwards = 0
    with torch.no_grad():
        for index in range(int(steps)):
            mapped = _moments(model, z, (gammas[index].expand(int(n_paths)) / 100.0).clamp(0.0, 1.0))
            forwards += 1
            mean = mapped["m1"]
            finite = torch.isfinite(mean).all(dim=1)
            failed |= ~finite
            negative_mean += int((mean < 0).sum())
            prepared = prepare(
                "poisson",
                torch.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0),
                policy="fallback",
                max_shape=1e8,
            )
            fallback += int(prepared["flags"]["fallback"].sum())
            increment = sample(prepared, float(gammas[index + 1] - gammas[index]), generator=generator)
            increment = increment.reshape_as(z)
            increment[~finite] = 0
            z, bad = apply_increment(z, increment)
            failed |= bad
        terminal, _ = model.predict(z, torch.ones(int(n_paths), device=device))
        forwards += 1
    continuous = terminal * scale_t
    rounded = torch.round(continuous).clamp_min(0)
    return {
        "forwards_per_path": int(steps) + 1,
        "batched_forward_calls": int(forwards),
        "steps": int(steps),
        "n_paths": int(n_paths),
        "seed": int(seed),
        "validity_failure_count": int(failed.sum()),
        "validity_failure_fraction": float(failed.float().mean()),
        "negative_mean_coordinates": int(negative_mean),
        "fallback_coordinates": int(fallback),
        "continuous": continuous.detach().cpu().numpy(),
        "rounded": rounded.detach().cpu().numpy(),
        "terminal_decoder": True,
        "failed": failed.detach().cpu().numpy(),
    }


def generate(model, scale, n, nfe, kernel, seed, device, batch=32):
    if int(nfe) < 2:
        raise ValueError("NFE budget includes the terminal decoder, so it must be at least 2")
    steps = int(nfe) - 1
    model.eval()
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)
    gammas = exposure(steps, 100.0, device)
    continuous = []
    rounded = []
    failed = []
    moment_notes = []
    forwards = 0
    left = int(n)
    with torch.no_grad():
        while left > 0:
            width = min(int(batch), left)
            z = torch.zeros(width, int(scale.shape[0]), device=device)
            bad = torch.zeros(width, dtype=torch.bool, device=device)
            for index in range(steps):
                mapped = _moments(model, z, (gammas[index].expand(width) / 100.0).clamp(0.0, 1.0))
                forwards += width
                mean = mapped["m1"]
                bad |= ~torch.isfinite(mean).all(dim=1)
                second = None if kernel == "poisson" else mapped["m2"]
                third = None if kernel != "twopois" else mapped["m3"]
                prepared = prepare(
                    kernel,
                    torch.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0),
                    None if second is None else second,
                    None if third is None else third,
                    policy="fallback",
                    max_shape=1e8,
                )
                if index in (0, steps - 1):
                    moment_notes.append({
                        "step": index + 1,
                        "kernel": kernel,
                        "mean_m1": float(mean.mean()),
                        "fraction_m2_below_mean_square": float((mapped["m2"] + 1e-8 < mean.double().square()).float().mean()),
                        "fallback_fraction": float(prepared["flags"]["fallback"].float().mean()),
                    })
                increment = sample(prepared, float(gammas[index + 1] - gammas[index]), generator=generator)
                increment = increment.reshape_as(z)
                increment[~torch.isfinite(mean).all(dim=1)] = 0
                z, step_bad = apply_increment(z, increment)
                bad |= step_bad
            terminal, _ = model.predict(z, torch.ones(width, device=device))
            forwards += width
            decoded = terminal * scale_t
            continuous.append(decoded.detach().cpu())
            rounded.append(torch.round(decoded).clamp_min(0).detach().cpu())
            failed.append(bad.detach().cpu())
            left -= width
    return {
        "continuous": torch.cat(continuous, 0).numpy(),
        "rounded": torch.cat(rounded, 0).numpy(),
        "failed": torch.cat(failed, 0).numpy(),
        "forward_calls": int(forwards),
        "forwards_per_path": int(forwards / int(n)),
        "steps": steps,
        "nfe_budget": int(nfe),
        "terminal_decoder_calls_per_path": 1,
        "seed": int(seed),
        "kernel": kernel,
        "moment_notes": moment_notes,
        "exposure": "bench.train_count_matrix.exposure quadratic gamma_max=100; t=gamma/100",
    }
