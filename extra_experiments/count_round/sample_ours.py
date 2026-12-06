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


def kernel_order(kernel):
    if kernel == "poisson":
        return 1
    if kernel == "nb":
        return 2
    if kernel == "twopois":
        return 3
    raise ValueError(kernel)


def _moments(model, z, t, order):
    features = model.features(z, t)
    raw = model.head1(features)
    mean, log_mean = model.decode_mean(raw)
    theta2 = model.head2(features) if int(order) >= 2 else None
    theta3 = model.head3(features) if int(order) >= 3 else None
    mapped = mapped_moments(model, mean, theta2, theta3, log_mean, order=order)
    mapped["log_m1"] = log_mean
    mapped["raw"] = raw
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
            mapped = _moments(model, z, (gammas[index].expand(int(n_paths)) / 100.0).clamp(0.0, 1.0), 1)
            forwards += 1
            mean = mapped["m1"]
            negative_mean += int((mean < 0).sum())
            kept, row_bad, fallback_n = _increment(model, z, mean, mapped, "poisson", float(gammas[index + 1] - gammas[index]), generator)
            fallback += fallback_n
            previous = z
            z, bad = apply_increment(previous, kept)
            z = torch.where((failed | row_bad | bad).unsqueeze(1), previous, z)
            failed |= row_bad | bad
        terminal, _ = model.predict(z, torch.ones(int(n_paths), device=device))
        forwards += 1
    continuous = terminal * scale_t
    rounded, terminal_bad = physical_counts(continuous)
    failed |= terminal_bad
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


def _increment(model, z, mean, mapped, kernel, step, generator):
    bad_coord = ~torch.isfinite(mean) | (mean < 0)
    safe = torch.where(bad_coord, torch.zeros_like(mean), mean)
    second = None if kernel == "poisson" else mapped["m2"]
    third = None if kernel != "twopois" else mapped["m3"]
    prepared = prepare(kernel, safe, second, third, policy="fallback", max_shape=1e8)
    invalid = prepared["flags"]["invalid"].reshape_as(mean)
    increment = sample(prepared, step, generator=generator).reshape_as(z)
    row_bad = bad_coord.any(dim=1) | invalid.any(dim=1) | ~torch.isfinite(increment).all(dim=1) | (increment < 0).any(dim=1)
    kept = torch.zeros_like(increment)
    alive = ~row_bad
    if bool(alive.any()):
        kept[alive] = increment[alive]
    return kept, row_bad, int(prepared["flags"]["fallback"].sum())


def physical_counts(continuous):
    """Validate before any integer cast. Oversized finite values stay failures."""
    values = continuous.detach().to(dtype=torch.float64)
    upper = torch.tensor(float(2**63), dtype=torch.float64, device=values.device)
    finite = torch.isfinite(values).all(dim=1) & (values >= 0).all(dim=1) & (values < upper).all(dim=1)
    rounded_float = torch.round(values)
    finite = finite & torch.isfinite(rounded_float).all(dim=1) & (rounded_float >= 0).all(dim=1) & (rounded_float < upper).all(dim=1)
    rounded = torch.full(values.shape, -1, dtype=torch.int64, device="cpu")
    if bool(finite.any()):
        chosen = rounded_float[finite].to(dtype=torch.int64).detach().cpu()
        restored = chosen.to(dtype=torch.float64)
        agree = restored == rounded_float[finite].detach().cpu()
        if agree.ndim > 1:
            agree = agree.all(dim=1)
        finite_cpu = finite.detach().cpu().clone()
        finite_cpu[finite.detach().cpu()] = agree
        rounded[finite_cpu] = chosen[agree]
        finite = finite_cpu.to(device=values.device)
    return rounded, ~finite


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
            order = kernel_order(kernel)
            for index in range(steps):
                mapped = _moments(model, z, (gammas[index].expand(width) / 100.0).clamp(0.0, 1.0), order)
                forwards += width
                mean = mapped["m1"]
                kept, row_bad, _fallback_n = _increment(
                    model, z, mean, mapped, kernel, float(gammas[index + 1] - gammas[index]), generator
                )
                if index in (0, steps - 1):
                    moment_notes.append({
                        "step": index + 1,
                        "kernel": kernel,
                        "mean_m1": float(torch.where(torch.isfinite(mean), mean, torch.zeros_like(mean)).mean()),
                        "failed_rows": int(row_bad.sum()),
                    })
                previous = z
                z, step_bad = apply_increment(previous, kept)
                row_bad = row_bad | step_bad
                z = torch.where((bad | row_bad).unsqueeze(1), previous, z)
                bad |= row_bad
            terminal, _ = model.predict(z, torch.ones(width, device=device))
            forwards += width
            decoded = terminal * scale_t
            counts, terminal_bad = physical_counts(decoded)
            bad = bad | terminal_bad.to(device=bad.device)
            continuous.append(decoded.detach().cpu())
            rounded.append(counts)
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
