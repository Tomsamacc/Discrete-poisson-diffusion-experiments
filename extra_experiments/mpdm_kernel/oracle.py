"""Analytic Gamma bridge and the five-component oracle sampler."""

import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammaln
from scipy.stats import nbinom

from mpdm_kernel.analytic import (
    exact_vector_increment,
    gamma_posterior_moments,
    mixture_moments,
    nb_log_pmf,
    sample_mixture,
)
from mpdm_kernel.grids import grid_by_name
from mpdm_kernel.io import write_json
from mpdm_kernel.metrics import wasserstein2
from mpdm_kernel.spec import RUN
from mpdm_kernel.step import parameters


def _pmf_from_parameters(kind, prepared, step, k_max):
    count = torch.arange(int(k_max) + 1, dtype=torch.float64)
    rate = float(step) * prepared["rate"].double()
    poisson = count.view(1, -1) * rate.clamp_min(1e-30).log().view(-1, 1) - rate.view(-1, 1) - torch.lgamma(count + 1.0).view(1, -1)
    poisson = torch.where(rate.view(-1, 1) == 0, torch.where(count.view(1, -1) == 0, torch.zeros_like(poisson), torch.full_like(poisson, -1e30)), poisson)
    if kind == "poisson":
        log_probability = poisson
    elif kind == "nb":
        successes = prepared["shape"].double()
        probability = prepared["nb_rate"] / (prepared["nb_rate"] + float(step))
        nb = (
            torch.lgamma(count.view(1, -1) + successes.view(-1, 1))
            - torch.lgamma(successes).view(-1, 1)
            - torch.lgamma(count + 1.0).view(1, -1)
            + successes.view(-1, 1) * probability.clamp_min(1e-30).log().view(-1, 1)
            + count.view(1, -1) * torch.log1p(-probability).view(-1, 1)
        )
        log_probability = torch.where(prepared["limit"].view(-1, 1), poisson, nb)
    else:
        atoms = prepared["atom"].double()
        rates = float(step) * atoms.clamp_min(0)
        base = count.view(1, 1, -1)
        component = base * rates.clamp_min(1e-30).log().unsqueeze(-1) - rates.unsqueeze(-1) - torch.lgamma(count + 1.0).view(1, 1, -1)
        weight = torch.stack([prepared["weight"], 1.0 - prepared["weight"]], dim=1).clamp_min(1e-30).log()
        mixed = torch.logsumexp(weight.unsqueeze(-1) + component, dim=1)
        log_probability = torch.where(prepared["limit"].view(-1, 1), poisson, mixed)
    log_probability = torch.where(prepared["infeasible"].view(-1, 1), torch.full_like(log_probability, -1e30), log_probability)
    probability = torch.exp(log_probability - torch.logsumexp(log_probability, dim=1, keepdim=True))
    return probability.cpu().numpy()


def transition_endpoint(kind, steps, grid_name, terminal=100.0, support=600):
    grid = grid_by_name(grid_name, steps, terminal)
    probability = np.zeros(int(support) + 1, dtype=np.float64)
    probability[0] = 1.0
    escaped = 0.0
    for index in range(int(steps)):
        step = float(grid[index + 1] - grid[index])
        active = np.flatnonzero(probability > 1e-15)
        if active.size == 0:
            break
        moments = gamma_posterior_moments(active, float(grid[index]))
        prepared = parameters(
            kind,
            torch.as_tensor(moments[1]),
            torch.as_tensor(moments[2]),
            torch.as_tensor(moments[3]),
        )
        width = int(max(20, min(support, math.ceil(25.0 * max(step, 0.05)))))
        local = _pmf_from_parameters(kind, prepared, step, width)
        updated = np.zeros_like(probability)
        for offset in range(width + 1):
            destination = active + offset
            keep = destination <= support
            np.add.at(updated, destination[keep], probability[active[keep]] * local[keep, offset])
            if np.any(~keep):
                escaped += float(np.sum(probability[active[~keep]] * local[~keep, offset]))
        probability = updated
    exact = np.exp(nb_log_pmf(np.arange(support + 1), 3.0, 5.0 / (5.0 + float(terminal))))
    exact_tail = float(1.0 - nbinom.cdf(support, 3.0, 5.0 / (5.0 + float(terminal))))
    mass = float(probability.sum())
    probability = probability / max(mass, 1e-30)
    cdf_gap = np.abs(np.cumsum(probability) - np.cumsum(exact / max(exact.sum(), 1e-30)))
    total_variation = 0.5 * float(np.abs(probability - exact / max(exact.sum(), 1e-30)).sum())
    return {
        "w1": float(cdf_gap.sum()),
        "tv": total_variation,
        "escaped_mass": escaped,
        "exact_tail_beyond_support": exact_tail,
        "grid": grid_name,
        "steps": int(steps),
        "terminal": float(terminal),
        "support": int(support),
    }


def run_m1(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for grid_name in ("constant", "paper_log_offset5"):
        for steps in (8, 16, 32, 64, 128, 256, 512):
            for kind in ("poisson", "nb", "twopois"):
                destination = root / f"{grid_name}_N{steps}_{kind}.json"
                if destination.is_file():
                    rows.append({"path": str(destination), "status": "existing"})
                    continue
                payload = transition_endpoint(kind, steps, grid_name)
                payload["status"] = "completed"
                payload["metric_note"] = "W1 is the count-endpoint CDF L1. TV is an extra column, not Figure 3's metric."
                write_json(destination, payload)
                rows.append(payload)
                print({"m1": grid_name, "N": steps, "kernel": kind, "w1": payload["w1"], "tv": payload["tv"]}, flush=True)
    for terminal in (0.2, 0.5, 1.0, 2.0):
        for steps in (16, 64):
            for kind in ("poisson", "nb", "twopois"):
                destination = root / f"figure_terminal{terminal}_N{steps}_{kind}.json"
                if destination.is_file():
                    continue
                payload = transition_endpoint(kind, steps, "constant", terminal=terminal, support=80)
                payload["panel"] = "figure3_left_connection"
                write_json(destination, payload)
    write_json(root / "completed.json", {"status": "completed", "rows": len(rows)})


def _posterior_x(generator, count, exposure, number):
    _increment, intensity, _component = exact_vector_increment(generator, count, exposure, 0.0, int(number))
    return intensity


def _advance(kind, count, gamma, step, generator):
    if kind == "exact":
        draw, _intensity, _component = exact_vector_increment(generator, count, gamma, step, count.shape[0])
        return draw
    moments = mixture_moments(count, gamma)
    prepared_draw, _prepared = __import__("mpdm_kernel.step", fromlist=["increment"]).increment(
        kind,
        torch.as_tensor(moments[1]),
        torch.as_tensor(moments[2]),
        torch.as_tensor(moments[3]),
        step,
        torch.Generator().manual_seed(int(generator.integers(1, 2**31 - 1))),
    )
    return prepared_draw.cpu().numpy().astype(np.int64)


def _roll(kind, grid, observation, added, number, seed):
    generator = np.random.default_rng(int(seed))
    state = np.zeros((int(number), 2), dtype=np.float64)
    observation = np.zeros((int(number), 2)) if observation is None else np.broadcast_to(observation, (int(number), 2)).copy()
    for index in range(len(grid) - 1):
        step = float(grid[index + 1] - grid[index])
        state += _advance(kind, state + observation, float(grid[index]) + float(added), step, generator)
    terminal = float(grid[-1])
    return {
        "state": state / terminal,
        "augmented": (state + observation) / (terminal + float(added)),
    }


def run_m2(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    bank = root / "observation_bank.npz"
    if not bank.is_file():
        generator = np.random.default_rng(20261204)
        clean, component = sample_mixture(generator, 10)
        payload = {"clean": clean, "component": component}
        for exposure in (0.6, 3.0):
            payload[f"y_a{exposure}"] = generator.poisson(exposure * clean).astype(np.int64)
        np.savez_compressed(bank, **payload)
    stored = np.load(bank)
    reference = np.random.default_rng(11)
    prior, _component = sample_mixture(reference, 2048)
    finite = reference.poisson(100.0 * prior) / 100.0
    tasks = [("shifted_log_100_v1", steps) for steps in (16, 32, 64, 128, 256, 512, 1024)]
    tasks += [("constant", 64), ("constant", 1024)]
    for grid_name, steps in tasks:
        grid = grid_by_name(grid_name, steps)
        for kind in ("exact", "poisson", "nb", "twopois"):
            for repeat in range(3):
                destination = root / "unconditional" / grid_name / f"N{steps}" / kind / f"seed{repeat}.json"
                if destination.is_file():
                    continue
                samples = _roll(kind, grid, None, 0.0, 2048, 1000 + steps + 17 * repeat)
                score = wasserstein2(samples["state"], prior, np.random.default_rng(50 + repeat), limit=512)
                finite_score = wasserstein2(samples["state"], finite, np.random.default_rng(80 + repeat), limit=512)
                write_json(destination, {"w2_posterior_x": score, "w2_finite_exposure": finite_score, "n": 2048})
                print({"m2": "unconditional", "grid": grid_name, "N": steps, "kernel": kind, "w2": score["w2"]}, flush=True)
    baseline = wasserstein2(prior, sample_mixture(np.random.default_rng(99), 2048)[0], np.random.default_rng(3), limit=512)
    write_json(root / "exact_vs_exact_w2.json", baseline)
    for exposure in (0.6, 3.0):
        observations = stored[f"y_a{exposure}"]
        for index in range(observations.shape[0]):
            for steps in (32, 64, 128, 256, 512, 1024):
                grid = grid_by_name("shifted_log_100_v1", steps)
                truth = _posterior_x(np.random.default_rng(200 + index), observations[index], exposure, 512)
                for kind in ("exact", "poisson", "nb", "twopois"):
                    destination = root / "posterior" / f"a{exposure}" / f"obs{index}" / f"N{steps}" / f"{kind}.json"
                    if destination.is_file():
                        continue
                    samples = _roll(kind, grid, observations[index], exposure, 512, 3000 + index + steps)
                    score = wasserstein2(samples["augmented"], truth, np.random.default_rng(9), limit=256)
                    write_json(destination, {"w2_posterior_x": score, "n": 512, "readout": "state_augmented"})
    write_json(root / "completed.json", {"status": "completed", "pilot_n": 2048, "posterior_n": 512, "w2_limit": 512, "paper_repeats": 3})
