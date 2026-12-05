import argparse
import math
from pathlib import Path

import torch

from bench.common import ROOT, atomic_json, config_hash, git_identity
from bench.kernels import diagnostics, log_prob, prepare
from bench.oracle_scalar import (
    KERNELS,
    PRIORS,
    endpoint_cap,
    exact_endpoint,
    exact_marginal,
    exact_transition_distribution,
    exposure_grid,
    posterior_moments,
    run_cell,
    tensors,
    tv_interval,
)


def distort(m1, m2, m3, eta, b):
    eta = float(eta)
    b = float(b)
    a1 = m1 + b
    a2 = a1.square() + (1.0 - eta) ** 2 * (m2 - m1.square())
    mix = eta * m1 + b
    a3 = (
        (1.0 - eta) ** 3 * m3
        + 3.0 * (1.0 - eta) ** 2 * mix * m2
        + 3.0 * (1.0 - eta) * mix.square() * m1
        + mix.pow(3)
    )
    return a1, a2, a3


def error_scale(spec, h, big_m):
    if spec["family"] == "fixed":
        return float(spec["b_over_m"]) * float(big_m), float(spec["eta"])
    ratio = float(h) / float(spec["gamma"])
    return float(spec["c1"]) * float(big_m) * ratio * ratio, float(spec["c2"]) * ratio


def prepared_moments(kind, z, gamma, h, support, probability, spec):
    moments = posterior_moments([z], gamma, support, probability, 3)
    big_m = float(support.max())
    b, eta = error_scale(spec, h, big_m)
    a1, a2, a3 = distort(moments[0][0], moments[1][0], moments[2][0], eta, b)
    return (a1, a2, a3), b, eta


def transition_q(kind, z, gamma, h, support, probability, cap, spec):
    moments, b, eta = prepared_moments(kind, z, gamma, h, support, probability, spec)
    ks = torch.arange(int(cap) + 1, dtype=torch.float64)
    packed = (
        moments[0].reshape(1),
        None if kind == "poisson" else moments[1].reshape(1),
        None if kind != "twopois" else moments[2].reshape(1),
    )
    prepared = prepare(kind, packed[0].expand(ks.numel()), None if packed[1] is None else packed[1].expand(ks.numel()), None if packed[2] is None else packed[2].expand(ks.numel()), policy="strict")
    pmf = log_prob(prepared, ks, h).exp()
    tail = max(0.0, 1.0 - float(pmf.sum()))
    diag = diagnostics(prepare(kind, packed[0], packed[1], packed[2], policy="strict"))
    return pmf, tail, diag, b, eta


def local_at(kind, z, gamma, h, support, probability, spec):
    moments, _, _ = prepared_moments(kind, z, gamma, h, support, probability, spec)
    mean = float(h) * float(moments[0])
    cap = max(20, int(math.ceil(mean + 15.0 * math.sqrt(max(mean, 1.0)) + 30.0)))
    best = None
    prev = None
    while cap <= 100000:
        exact, exact_tail = exact_transition_distribution(z, gamma, h, support, probability, cap)
        approx, approx_tail, diag, b, eta = transition_q(kind, z, gamma, h, support, probability, cap, spec)
        lower, upper = tv_interval(exact, exact_tail, approx, approx_tail)
        best = {
            "lower": lower,
            "upper": upper,
            "exact_tail": exact_tail,
            "approx_tail": approx_tail,
            "cap": cap,
            "b": b,
            "eta": eta,
            "fallback_fraction": float(diag.get("fallback_fraction", diag.get("fallback", 0.0)) or 0.0),
        }
        total_tail = float(exact_tail) + float(approx_tail)
        if total_tail <= 1e-8:
            return best
        if prev is not None and abs(prev - total_tail) <= 1e-15:
            return best
        prev = total_tail
        cap = int(cap * 1.5) + 8
    return best


def expected_local(kind, grid, support, probability, cap, spec):
    total_lower = 0.0
    total_upper = 0.0
    for i in range(grid.numel() - 1):
        gamma = float(grid[i])
        h = float(grid[i + 1] - grid[i])
        marginal, marginal_tail = exact_marginal(gamma, support, probability, cap)
        lower = 0.0
        upper = 0.0
        for z in torch.nonzero(marginal > 1e-12, as_tuple=False).reshape(-1).tolist():
            got = local_at(kind, z, gamma, h, support, probability, spec)
            mass = float(marginal[z])
            lower += mass * got["lower"]
            upper += mass * got["upper"]
        total_lower += lower
        total_upper += upper
        del marginal_tail
    return {"sum_expected_lower": total_lower, "sum_expected_upper": total_upper}


def endpoint_error(kind, grid, support, probability, cap, spec):
    state = torch.zeros(int(cap) + 1, dtype=torch.float64)
    state[0] = 1.0
    lost = 0.0
    for i in range(grid.numel() - 1):
        gamma = float(grid[i])
        h = float(grid[i + 1] - grid[i])
        nxt = torch.zeros_like(state)
        for z in torch.nonzero(state > 1e-15, as_tuple=False).reshape(-1).tolist():
            room = int(cap) - int(z)
            pmf, tail, _diag, _b, _eta = transition_q(kind, z, gamma, h, support, probability, room, spec)
            mass = float(state[z])
            nxt[z : z + pmf.numel()] += mass * pmf
            lost += mass * tail
        state = nxt
    exact, exact_tail = exact_endpoint(support, probability, float(grid[-1]), cap)
    lower, upper = tv_interval(exact, exact_tail, state, lost)
    return {"lower": lower, "upper": upper, "exact_tail": exact_tail, "approx_tail": lost}


def cell_specs():
    fixed = [
        {"family": "fixed", "name": "clean", "b_over_m": 0.0, "eta": 0.0},
        {"family": "fixed", "name": "eta_only", "b_over_m": 0.0, "eta": 0.1},
        {"family": "fixed", "name": "mean_bias", "b_over_m": 1e-2, "eta": 0.0},
        {"family": "fixed", "name": "mixed", "b_over_m": 1e-3, "eta": 0.02},
    ]
    shrinking = []
    for c1 in (0.01, 0.05):
        for c2 in (0.0, 0.1, 0.5):
            shrinking.append({"family": "shrinking", "name": f"c1_{c1}_c2_{c2}", "c1": c1, "c2": c2, "gamma": 1.0})
    for c2 in (0.1, 0.5):
        shrinking.append({"family": "shrinking", "name": f"c1_0_c2_{c2}", "c1": 0.0, "c2": c2, "gamma": 1.0})
    return fixed, shrinking


def run_error_cell(prior_name, steps, kind, spec, output):
    prior = PRIORS[prior_name]
    support, probability = tensors(prior)
    grid = exposure_grid("linear", steps, 1.0)
    cap = endpoint_cap(support, probability, 1.0)
    config = {
        "schema_version": 1,
        "implementation_id": "audited_v1",
        "prior": prior_name,
        "schedule": "linear",
        "T": int(steps),
        "gamma_max": 1.0,
        "kernel": kind,
        "error": spec,
    }
    dest = Path(output) / prior_name / spec["name"] / f"T{int(steps)}" / kind / config_hash(config)[:12]
    if (dest / "completed.json").is_file():
        return
    local = expected_local(kind, grid, support, probability, cap, spec)
    endpoint = endpoint_error(kind, grid, support, probability, cap, spec)
    atomic_json(dest / "config.json", config)
    atomic_json(
        dest / "metrics.json",
        {"config": config, "git": git_identity(), "local": local, "endpoint": endpoint},
    )
    atomic_json(dest / "completed.json", {"status": "completed"})
    print(
        {
            "prior": prior_name,
            "error": spec["name"],
            "T": int(steps),
            "kernel": kind,
            "endpoint_upper": endpoint["upper"],
            "local_upper": local["sum_expected_upper"],
        },
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(ROOT / "runs/audited_v1/a2_oracle_errors"))
    p.add_argument("--rare-output", default=str(ROOT / "runs/audited_v1/b2_oracle_confirm"))
    args = p.parse_args()
    fixed, shrinking = cell_specs()
    for prior_name in ("two_point", "three_point"):
        for steps in (10, 20, 50, 100, 200):
            for kind in KERNELS:
                for spec in fixed:
                    print(f"fixed {prior_name} T={steps} {kind} {spec['name']}", flush=True)
                    run_error_cell(prior_name, steps, kind, spec, args.output)
        for steps in (20, 100):
            for kind in KERNELS:
                for spec in shrinking:
                    print(f"shrink {prior_name} T={steps} {kind} {spec['name']}", flush=True)
                    run_error_cell(prior_name, steps, kind, spec, args.output)
    for steps in (10, 20, 50, 100, 200, 500):
        for kind in KERNELS:
            print(f"rare_atom linear T={steps} {kind}", flush=True)
            run_cell("rare_atom", "linear", steps, kind, 0, 10000, args.rare_output)
    for steps in (20, 100):
        for kind in KERNELS:
            print(f"rare_atom quadratic T={steps} {kind}", flush=True)
            run_cell("rare_atom", "quadratic", steps, kind, 0, 10000, args.rare_output)


if __name__ == "__main__":
    main()
