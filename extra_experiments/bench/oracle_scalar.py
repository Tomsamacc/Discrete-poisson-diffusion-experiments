import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from bench.common import ROOT, atomic_json, config_hash, git_identity, seed_all
from bench.kernels import diagnostics, log_prob, prepare, sample


PRIORS = {
    "two_point": {
        "support": [0.0, 1.0],
        "probability": [0.6, 0.4],
    },
    "three_point": {
        "support": [0.25, 1.0, 2.5],
        "probability": [0.25, 0.5, 0.25],
    },
    "rare_atom": {
        "support": [0.0, 1.0],
        "probability": [0.99999, 0.00001],
    },
}
KERNELS = ("poisson", "nb", "twopois")


def tensors(prior, device="cpu"):
    support = torch.tensor(prior["support"], dtype=torch.float64, device=device)
    probability = torch.tensor(prior["probability"], dtype=torch.float64, device=device)
    probability = probability / probability.sum()
    return support, probability


def exposure_grid(schedule, steps, gamma_max):
    u = torch.arange(int(steps) + 1, dtype=torch.float64) / float(steps)
    if schedule == "linear":
        grid = float(gamma_max) * u
    elif schedule == "quadratic":
        grid = float(gamma_max) * u.square()
    else:
        raise ValueError(schedule)
    grid[0] = 0.0
    grid[-1] = float(gamma_max)
    return grid


def poisson_log_prob(k, rate):
    k = torch.as_tensor(k, dtype=torch.float64, device=rate.device)
    rate = torch.as_tensor(rate, dtype=torch.float64, device=rate.device)
    out = torch.xlogy(k, rate) - rate - torch.lgamma(k + 1.0)
    return torch.where(rate == 0.0, torch.where(k == 0.0, torch.zeros_like(out), torch.full_like(out, -torch.inf)), out)


def posterior(z, gamma, support, probability):
    z = torch.as_tensor(z, dtype=torch.float64, device=support.device).reshape(-1, 1)
    gamma = float(gamma)
    if gamma == 0.0:
        if bool((z != 0.0).any()):
            raise ValueError("unreachable state at gamma zero")
        return probability.reshape(1, -1).expand(z.shape[0], -1)
    rate = gamma * support.reshape(1, -1)
    loglike = poisson_log_prob(z, rate)
    logpost = probability.log().reshape(1, -1) + loglike
    return torch.softmax(logpost, dim=1)


def posterior_moments(z, gamma, support, probability, order=4):
    post = posterior(z, gamma, support, probability)
    return [(post * support.reshape(1, -1).pow(j)).sum(1) for j in range(1, int(order) + 1)]


def exact_log_prob(z, gamma, increment, h, support, probability):
    post = posterior(z, gamma, support, probability)
    k = torch.as_tensor(increment, dtype=torch.float64, device=support.device).reshape(-1, 1)
    rate = float(h) * support.reshape(1, -1)
    return torch.logsumexp(post.log() + poisson_log_prob(k, rate), dim=1)


def exact_endpoint(support, probability, gamma_max, cap):
    ks = torch.arange(int(cap) + 1, dtype=torch.float64, device=support.device).reshape(-1, 1)
    rate = float(gamma_max) * support.reshape(1, -1)
    pmf = (poisson_log_prob(ks, rate).exp() * probability.reshape(1, -1)).sum(1)
    return pmf, max(0.0, 1.0 - float(pmf.sum()))


def endpoint_cap(support, probability, gamma_max, tolerance=1e-14):
    cap = 16
    while cap < 10000:
        _pmf, tail = exact_endpoint(support, probability, gamma_max, cap)
        if tail <= tolerance:
            return cap
        cap = int(cap * 1.5) + 8
    raise RuntimeError("endpoint cap limit")


def repeated_prepared(kind, moments, n):
    m1 = moments[0].expand(int(n))
    m2 = None if kind == "poisson" else moments[1].expand(int(n))
    m3 = None if kind != "twopois" else moments[2].expand(int(n))
    return prepare(kind, m1, m2, m3, policy="strict")


def transition_distribution(kind, z, gamma, h, support, probability, cap):
    moments = posterior_moments([z], gamma, support, probability, 3)
    ks = torch.arange(int(cap) + 1, dtype=torch.float64, device=support.device)
    prepared = repeated_prepared(kind, moments, ks.numel())
    pmf = log_prob(prepared, ks, h).exp()
    tail = max(0.0, 1.0 - float(pmf.sum()))
    return pmf, tail, diagnostics(repeated_prepared(kind, moments, 1))


def exact_transition_distribution(z, gamma, h, support, probability, cap):
    ks = torch.arange(int(cap) + 1, dtype=torch.float64, device=support.device)
    lp = exact_log_prob(
        torch.full_like(ks, float(z)),
        gamma,
        ks,
        h,
        support,
        probability,
    )
    pmf = lp.exp()
    tail = max(0.0, 1.0 - float(pmf.sum()))
    return pmf, tail


def tv_interval(p, p_tail, q, q_tail):
    n = max(p.numel(), q.numel())
    pp = torch.zeros(n, dtype=torch.float64)
    qq = torch.zeros(n, dtype=torch.float64)
    pp[: p.numel()] = p.detach().cpu()
    qq[: q.numel()] = q.detach().cpu()
    gap = float((pp - qq).abs().sum())
    lower = 0.5 * (gap + abs(float(p_tail) - float(q_tail)))
    upper = 0.5 * (gap + float(p_tail) + float(q_tail))
    return lower, upper


def local_tv(kind, z, gamma, h, support, probability):
    moments = posterior_moments([z], gamma, support, probability, 3)
    mean = float(h) * float(moments[0][0])
    cap = max(20, int(math.ceil(mean + 15.0 * math.sqrt(max(mean, 1.0)) + 30.0)))
    prev = None
    best = None
    while cap <= 100000:
        exact, exact_tail = exact_transition_distribution(z, gamma, h, support, probability, cap)
        approx, approx_tail, diag = transition_distribution(kind, z, gamma, h, support, probability, cap)
        total_tail = float(exact_tail) + float(approx_tail)
        lower, upper = tv_interval(exact, exact_tail, approx, approx_tail)
        best = {
            "lower": lower,
            "upper": upper,
            "exact_tail": exact_tail,
            "approx_tail": approx_tail,
            "cap": cap,
            "kernel_diagnostics": diag,
        }
        if total_tail <= 1e-12:
            return best
        if prev is not None and abs(prev - total_tail) <= 1e-15 and total_tail <= 1e-8:
            return best
        prev = total_tail
        cap = int(cap * 1.5) + 8
    if best is not None and float(best["exact_tail"]) + float(best["approx_tail"]) <= 1e-8:
        return best
    raise RuntimeError("local cap limit")


def exact_marginal(gamma, support, probability, cap):
    ks = torch.arange(int(cap) + 1, dtype=torch.float64, device=support.device).reshape(-1, 1)
    rate = float(gamma) * support.reshape(1, -1)
    pmf = (poisson_log_prob(ks, rate).exp() * probability.reshape(1, -1)).sum(1)
    return pmf, max(0.0, 1.0 - float(pmf.sum()))


def expected_local_path(kind, grid, support, probability, cap):
    rows = []
    total_lower = 0.0
    total_upper = 0.0
    for i in range(grid.numel() - 1):
        gamma = float(grid[i])
        h = float(grid[i + 1] - grid[i])
        marginal, marginal_tail = exact_marginal(gamma, support, probability, cap)
        lower = 0.0
        upper = 0.0
        max_upper = 0.0
        states = 0
        for z in torch.nonzero(marginal > 1e-15, as_tuple=False).reshape(-1).tolist():
            got = local_tv(kind, z, gamma, h, support, probability)
            mass = float(marginal[z])
            lower += mass * got["lower"]
            upper += mass * got["upper"]
            max_upper = max(max_upper, got["upper"])
            states += 1
        row = {
            "step": i,
            "gamma": gamma,
            "h": h,
            "expected_lower": lower,
            "expected_upper": upper,
            "max_upper": max_upper,
            "states": states,
            "marginal_tail": marginal_tail,
        }
        rows.append(row)
        total_lower += lower
        total_upper += upper
    return {
        "sum_expected_lower": total_lower,
        "sum_expected_upper": total_upper,
        "steps": rows,
    }


def endpoint_dp(kind, grid, support, probability, cap):
    state = torch.zeros(int(cap) + 1, dtype=torch.float64)
    state[0] = 1.0
    lost = 0.0
    for i in range(grid.numel() - 1):
        gamma = float(grid[i])
        h = float(grid[i + 1] - grid[i])
        nxt = torch.zeros_like(state)
        for z in torch.nonzero(state > 1e-18, as_tuple=False).reshape(-1).tolist():
            room = int(cap) - int(z)
            pmf, tail, _diag = transition_distribution(kind, z, gamma, h, support, probability, room)
            mass = float(state[z])
            nxt[z : z + pmf.numel()] += mass * pmf.cpu()
            lost += mass * tail
        state = nxt
    exact, exact_tail = exact_endpoint(support, probability, float(grid[-1]), cap)
    lower, upper = tv_interval(exact, exact_tail, state, lost)
    return {
        "lower": lower,
        "upper": upper,
        "exact_tail": exact_tail,
        "approx_tail": lost,
        "approx_mass": float(state.sum()),
        "cap": int(cap),
    }


def sample_exact_x(probability, n):
    return torch.multinomial(probability, int(n), replacement=True)


def path_integrands(prior, kind, grid, source, n, seed, chunk=1024):
    support, probability = tensors(prior)
    total = 0.0
    total2 = 0.0
    seen = 0
    seed_all(seed)
    while seen < int(n):
        b = min(int(chunk), int(n) - seen)
        z = torch.zeros(b, dtype=torch.float64)
        logp = torch.zeros(b, dtype=torch.float64)
        logq = torch.zeros(b, dtype=torch.float64)
        xidx = sample_exact_x(probability, b) if source == "exact" else None
        for i in range(grid.numel() - 1):
            gamma = float(grid[i])
            h = float(grid[i + 1] - grid[i])
            moments = posterior_moments(z, gamma, support, probability, 3)
            prepared = prepare(
                kind,
                moments[0],
                None if kind == "poisson" else moments[1],
                None if kind != "twopois" else moments[2],
                policy="strict",
            )
            if source == "exact":
                rate = h * support[xidx]
                increment = torch.poisson(rate)
            elif source == "approx":
                increment = sample(prepared, h).reshape(-1)
            else:
                raise ValueError(source)
            logp += exact_log_prob(z, gamma, increment, h, support, probability)
            logq += log_prob(prepared, increment, h).reshape(-1)
            z += increment
        values = torch.tanh(0.5 * (logp - logq)).abs()
        total += float(values.sum())
        total2 += float(values.square().sum())
        seen += b
    mean = total / max(seen, 1)
    var = max(0.0, total2 / max(seen, 1) - mean * mean)
    return {"n": seen, "mean": mean, "variance": var}


def trajectory_tv(prior, kind, grid, n, seed):
    n_exact = int(n) // 2
    n_approx = int(n) - n_exact
    a = path_integrands(prior, kind, grid, "exact", n_exact, int(seed))
    b = path_integrands(prior, kind, grid, "approx", n_approx, int(seed) + 500003)
    estimate = 0.5 * (a["mean"] + b["mean"])
    variance = 0.25 * (a["variance"] / max(a["n"], 1) + b["variance"] / max(b["n"], 1))
    return {
        "estimate": estimate,
        "se": math.sqrt(max(variance, 0.0)),
        "n": int(n),
        "exact_source": a,
        "approx_source": b,
    }


def run_cell(prior_name, schedule, steps, kind, paths, seed, output):
    prior = PRIORS[prior_name]
    support, probability = tensors(prior)
    grid = exposure_grid(schedule, steps, 1.0)
    cap = endpoint_cap(support, probability, 1.0)
    config = {
        "schema_version": 1,
        "implementation_id": "audited_v1",
        "prior": prior_name,
        "prior_spec": prior,
        "schedule": schedule,
        "T": int(steps),
        "gamma_max": 1.0,
        "kernel": kind,
        "trajectory_paths": int(paths),
        "sample_seed": int(seed),
    }
    run_id = config_hash(config)
    dest = Path(output) / prior_name / schedule / f"T{int(steps)}" / kind / run_id[:12]
    completed = dest / "completed.json"
    if completed.is_file():
        return json.loads((dest / "metrics.json").read_text())
    t0 = time.perf_counter()
    local = expected_local_path(kind, grid, support, probability, cap)
    endpoint = endpoint_dp(kind, grid, support, probability, cap)
    trajectory = None
    if int(paths) > 0:
        trajectory = trajectory_tv(prior, kind, grid, int(paths), int(seed))
    payload = {
        "config": config,
        "run_id": run_id,
        "git": git_identity(),
        "local_path": local,
        "endpoint": endpoint,
        "trajectory": trajectory,
        "runtime_seconds": time.perf_counter() - t0,
    }
    atomic_json(dest / "config.json", config)
    atomic_json(dest / "metrics.json", payload)
    atomic_json(completed, {"run_id": run_id, "status": "completed"})
    return payload


def parse_steps(value):
    if not value:
        return []
    return [int(x) for x in value.split(",") if x]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prior", choices=tuple(PRIORS), required=True)
    p.add_argument("--linear-steps", default="10,20,50,100,200")
    p.add_argument("--quadratic-steps", default="20,100")
    p.add_argument("--paths", type=int, default=20000)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--output", default=str(ROOT / "runs/audited_v1/b1_oracle"))
    args = p.parse_args()
    paths = 0 if args.prior == "rare_atom" else int(args.paths)
    rows = []
    for schedule, values in (
        ("linear", parse_steps(args.linear_steps)),
        ("quadratic", parse_steps(args.quadratic_steps)),
    ):
        for steps in values:
            for kind in KERNELS:
                print(f"{args.prior} {schedule} T={steps} {kind}", flush=True)
                got = run_cell(args.prior, schedule, steps, kind, paths, args.seed, args.output)
                rows.append(
                    {
                        "schedule": schedule,
                        "T": steps,
                        "kernel": kind,
                        "endpoint_upper": got["endpoint"]["upper"],
                        "trajectory": None if got["trajectory"] is None else got["trajectory"]["estimate"],
                        "trajectory_se": None if got["trajectory"] is None else got["trajectory"]["se"],
                    }
                )
                print(json.dumps(rows[-1], sort_keys=True), flush=True)
    atomic_json(Path(args.output) / args.prior / "summary.json", {"prior": args.prior, "rows": rows})


if __name__ == "__main__":
    main()
