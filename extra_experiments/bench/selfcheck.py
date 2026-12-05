import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from bench.common import ROOT, atomic_json, environment_identity, git_identity, seed_all
from bench.kernels import diagnostics, log_prob, prepare, sample
from bench.oracle_scalar import (
    PRIORS,
    endpoint_dp,
    exact_endpoint,
    exact_log_prob,
    exact_transition_distribution,
    exposure_grid,
    posterior,
    posterior_moments,
    tensors,
    trajectory_tv,
    transition_distribution,
    tv_interval,
)


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def max_error(diag, key):
    return float(diag[key]["max"])


def check_nb():
    rows = []
    cases = [
        (0.0, 0.0, None),
        (0.5, 0.0, None),
        (0.5, 1e-8, None),
        (0.2, 0.05, None),
        (0.5, 1e-8, 1e6),
    ]
    for mean, variance, cap in cases:
        m1 = torch.tensor([mean], dtype=torch.float64)
        m2 = torch.tensor([mean * mean + variance], dtype=torch.float64)
        got = prepare("nb", m1, m2, policy="strict", max_shape=cap)
        diag = diagnostics(got)
        require(max_error(diag, "m1_abs_error") <= 1e-12, f"NB mean drift {diag}")
        require(torch.isfinite(got["effective"][1]).all(), "NB second nonfinite")
        if cap is not None:
            require(diag["shape_cap"] == 1, "NB cap did not trigger")
            require(abs(float(got["effective"][0][0]) - mean) <= 1e-12, "NB cap changed mean")
        rows.append({"mean": mean, "variance": variance, "cap": cap, "diagnostics": diag})
    bad_m1 = torch.tensor([0.2], dtype=torch.float64)
    bad_m2 = torch.tensor([0.03], dtype=torch.float64)
    raised = False
    try:
        prepare("nb", bad_m1, bad_m2, policy="strict")
    except ValueError:
        raised = True
    require(raised, "negative variance accepted")
    robust = diagnostics(prepare("nb", bad_m1, bad_m2, policy="fallback"))
    require(robust["fallback"] == 1, "negative variance fallback missing")
    return rows


def finite_moments(support, weights):
    return [(weights * support.pow(j)).sum() for j in (1, 2, 3)]


def check_twopois():
    support = torch.tensor([0.0, 1.0], dtype=torch.float64)
    rare = torch.tensor([0.99999, 0.00001], dtype=torch.float64)
    moments = finite_moments(support, rare)
    prepared = prepare("twopois", moments[0:1], moments[1:2], moments[2:3], policy="strict")
    diag = diagnostics(prepared)
    require(diag["fallback"] == 0, "rare atom fallback")
    require(diag["mode"]["twopois"] == 1, "rare atom not twopois")
    for j in range(3):
        require(float((prepared["effective"][j] - moments[j]).abs().max()) <= 1e-10, "rare atom moment drift")
    seed_all(123)
    n = 1000
    atoms = torch.rand(n, 4, dtype=torch.float64)
    weights = torch.rand(n, 4, dtype=torch.float64)
    weights = weights / weights.sum(1, keepdim=True)
    moms = [(weights * atoms.pow(j)).sum(1) for j in (1, 2, 3)]
    got = prepare("twopois", moms[0], moms[1], moms[2], policy="strict")
    diag_random = diagnostics(got)
    require(max_error(diag_random, "m1_abs_error") <= 1e-10, "random m1 reconstruction")
    require(max_error(diag_random, "m2_abs_error") <= 1e-10, "random m2 reconstruction")
    require(max_error(diag_random, "m3_abs_error") <= 1e-10, "random m3 reconstruction")
    raised = False
    try:
        prepare(
            "twopois",
            torch.tensor([0.5], dtype=torch.float64),
            torch.tensor([0.3], dtype=torch.float64),
            torch.tensor([0.1], dtype=torch.float64),
            policy="strict",
        )
    except ValueError:
        raised = True
    require(raised, "invalid third moment accepted")
    return {"rare": diag, "random": diag_random}


def repeated(kind, m1, m2, m3, n):
    return prepare(
        kind,
        torch.full((n,), float(m1), dtype=torch.float64),
        None if m2 is None else torch.full((n,), float(m2), dtype=torch.float64),
        None if m3 is None else torch.full((n,), float(m3), dtype=torch.float64),
        policy="strict",
    )


def pmf_mass(kind, m1, m2, m3, h, cap=1000):
    ks = torch.arange(cap + 1, dtype=torch.float64)
    prepared = repeated(kind, m1, m2, m3, ks.numel())
    mass = float(log_prob(prepared, ks, h).exp().sum())
    require(1.0 - mass <= 1e-12, f"PMF tail too large {kind} {mass}")
    return mass


def empirical_tv(kind, m1, m2, m3, h, n=100000):
    seed_all(20261125)
    prepared = repeated(kind, m1, m2, m3, n)
    draws = sample(prepared, h).long().reshape(-1)
    cap = int(draws.max())
    empirical = torch.bincount(draws, minlength=cap + 1).double() / float(n)
    ks = torch.arange(cap + 1, dtype=torch.float64)
    exact = log_prob(repeated(kind, m1, m2, m3, cap + 1), ks, h).exp()
    tail = max(0.0, 1.0 - float(exact.sum()))
    tv = 0.5 * (float((empirical - exact).abs().sum()) + tail)
    require(tv < 0.02, f"sample/log_prob mismatch {kind} {tv}")
    return tv


def check_sample_log_prob():
    rows = []
    specs = [
        ("poisson", 0.4, None, None),
        ("nb", 0.4, 0.24, None),
        ("twopois", 0.4, 0.4, 0.4),
    ]
    for kind, m1, m2, m3 in specs:
        mass = pmf_mass(kind, m1, m2, m3, 0.3)
        tv = empirical_tv(kind, m1, m2, m3, 0.3)
        rows.append({"kernel": kind, "pmf_mass": mass, "empirical_tv": tv})
    zero = repeated("poisson", 0.4, None, None, 2)
    lp = log_prob(zero, torch.tensor([0.0, 1.0]), 0.0)
    require(float(lp[0]) == 0.0 and torch.isneginf(lp[1]), "h zero boundary")
    return rows


def check_posterior():
    support, probability = tensors(PRIORS["two_point"])
    got = posterior([0.0], 0.0, support, probability)
    require(float((got[0] - probability).abs().max()) == 0.0, "gamma zero prior")
    got = posterior([1.0], 0.5, support, probability)
    require(float(got[0, 0]) == 0.0, "zero atom retained at positive count")
    moms = posterior_moments([0.0, 1.0, 2.0], 0.5, support, probability, 4)
    require(all(torch.isfinite(x).all() for x in moms), "posterior moments nonfinite")
    return {"gamma_zero": probability.tolist(), "positive_z_zero_atom": float(got[0, 0])}


def check_composition():
    support, probability = tensors(PRIORS["three_point"])
    h = 0.2
    cap = 40
    first, first_tail = exact_transition_distribution(0, 0.0, h, support, probability, cap)
    require(first_tail <= 1e-12, "composition first tail")
    composed = torch.zeros(cap + 1, dtype=torch.float64)
    lost = 0.0
    for z in torch.nonzero(first > 1e-18, as_tuple=False).reshape(-1).tolist():
        room = cap - z
        q, tail = exact_transition_distribution(z, h, h, support, probability, room)
        composed[z : z + q.numel()] += float(first[z]) * q
        lost += float(first[z]) * tail
    direct, direct_tail = exact_endpoint(support, probability, 2.0 * h, cap)
    lower, upper = tv_interval(direct, direct_tail, composed, lost)
    require(upper <= 1e-10, f"composition drift {upper}")
    return {"lower": lower, "upper": upper}


def direct_path_tv(prior, kind, grid, cap=12):
    support, probability = tensors(prior)
    p_paths = {}
    q_paths = {}
    for k0 in range(cap + 1):
        z0 = torch.tensor([0.0], dtype=torch.float64)
        lp0 = float(exact_log_prob(z0, float(grid[0]), [k0], float(grid[1] - grid[0]), support, probability)[0])
        moms0 = posterior_moments(z0, float(grid[0]), support, probability, 3)
        prep0 = prepare(
            kind,
            moms0[0],
            None if kind == "poisson" else moms0[1],
            None if kind != "twopois" else moms0[2],
            policy="strict",
        )
        lq0 = float(log_prob(prep0, [k0], float(grid[1] - grid[0]))[0])
        z1 = float(k0)
        for k1 in range(cap + 1):
            lp1 = float(exact_log_prob([z1], float(grid[1]), [k1], float(grid[2] - grid[1]), support, probability)[0])
            moms1 = posterior_moments([z1], float(grid[1]), support, probability, 3)
            prep1 = prepare(
                kind,
                moms1[0],
                None if kind == "poisson" else moms1[1],
                None if kind != "twopois" else moms1[2],
                policy="strict",
            )
            lq1 = float(log_prob(prep1, [k1], float(grid[2] - grid[1]))[0])
            p_paths[(k0, k1)] = math.exp(lp0 + lp1)
            q_paths[(k0, k1)] = math.exp(lq0 + lq1)
    mass_p = sum(p_paths.values())
    mass_q = sum(q_paths.values())
    gap = sum(abs(p_paths[key] - q_paths[key]) for key in p_paths)
    lower = 0.5 * (gap + abs((1.0 - mass_p) - (1.0 - mass_q)))
    upper = 0.5 * (gap + max(0.0, 1.0 - mass_p) + max(0.0, 1.0 - mass_q))
    return {"lower": lower, "upper": upper, "mass_p": mass_p, "mass_q": mass_q}


def check_trajectory():
    prior = PRIORS["three_point"]
    grid = exposure_grid("linear", 2, 1.0)
    direct = direct_path_tv(prior, "poisson", grid)
    mc = trajectory_tv(prior, "poisson", grid, 20000, 13001)
    require(direct["lower"] - 3.0 * mc["se"] - 1e-3 <= mc["estimate"] <= direct["upper"] + 3.0 * mc["se"] + 1e-3, "trajectory MC mismatch")
    support, probability = tensors(prior)
    endpoint = endpoint_dp("poisson", grid, support, probability, 40)
    require(endpoint["lower"] <= mc["estimate"] + 3.0 * mc["se"] + 1e-3, "endpoint exceeds trajectory")
    exact_prior = PRIORS["two_point"]
    exact = trajectory_tv(exact_prior, "twopois", grid, 4000, 13002)
    require(exact["estimate"] <= 1e-10, "two point exact trajectory")
    return {"direct": direct, "mc": mc, "endpoint": endpoint, "twopois_exact": exact}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(ROOT / "runs/audited_v1/b0_preflight/selfcheck.json"))
    args = p.parse_args()
    report = {
        "schema_version": 1,
        "implementation_id": "audited_v1",
        "git": git_identity(),
        "environment": environment_identity(),
        "checks": {},
    }
    checks = (
        ("T01_nb", check_nb),
        ("T02_twopois", check_twopois),
        ("T03_sample_log_prob", check_sample_log_prob),
        ("T04_exact_posterior", check_posterior),
        ("T05_composition", check_composition),
        ("T06_endpoint_trajectory", check_trajectory),
    )
    for name, fn in checks:
        print(name, flush=True)
        report["checks"][name] = fn()
    report["passed"] = True
    atomic_json(args.output, report)
    print(json.dumps({"output": args.output, "passed": True}, sort_keys=True))


if __name__ == "__main__":
    main()
