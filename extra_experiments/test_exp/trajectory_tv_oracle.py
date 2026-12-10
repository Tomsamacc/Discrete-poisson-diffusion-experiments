"""Joint trajectory TV for the existing 1D and 2D oracle priors.

TV(P_path, Q_path) = E_P[(1 - Q(path)/P(path))_+].
This is the total variation of the whole increment path, not the sum of
one-step local TVs.

Unbiased rows use the exact posterior moments. Biased rows add an absolute
error of order h^2 on the mean and order h on the second moment, then project
onto the legal moment set. K1 and K2 are fixed before the grid runs.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp, xlogy
from scipy.stats import nbinom

ROOT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments")
OUT = ROOT / "runs/audited_v1/trajectory_tv_dynamic_h_20261210"
K1 = 0.02
K2 = 0.05
SEED = 20261209
N_1D = 40000
N_2D = 12000
T_1D = (4, 8, 16, 32, 64, 128, 256, 512)
T_2D = (8, 16, 32, 64, 128, 256)
MODES = ("unbiased", "mean_plus", "mean_minus", "second_plus", "second_minus", "both_plus")


def one_d_targets():
    return [
        dict(name="three_low", dim=1, terminal=16.0, upper=1.0,
             atoms=np.array([[0.01], [0.5], [1.0]]), weights=np.full(3, 1.0 / 3.0),
             mean_level=0.5033333333333333),
        dict(name="two_atom_mean0.5", dim=1, terminal=16.0, upper=0.8,
             atoms=np.array([[0.2], [0.8]]), weights=np.array([0.5, 0.5]),
             mean_level=0.5),
        dict(name="uniform20", dim=1, terminal=16.0, upper=1.95,
             atoms=np.linspace(0.05, 1.95, 20).reshape(-1, 1), weights=np.full(20, 0.05),
             mean_level=1.0),
        dict(name="two_atom_mean2", dim=1, terminal=16.0, upper=3.2,
             atoms=np.array([[0.8], [3.2]]), weights=np.array([0.5, 0.5]),
             mean_level=2.0),
        dict(name="two_atom_mean8", dim=1, terminal=16.0, upper=12.8,
             atoms=np.array([[3.2], [12.8]]), weights=np.array([0.5, 0.5]),
             mean_level=8.0),
    ]


def nb_pmf(mean, shape, support):
    probability = shape / (shape + mean)
    return nbinom.pmf(np.arange(support), shape, probability)


def two_d_targets():
    """Count2d priors: equal mixture of two independent NB pairs.

    The coordinates are Gamma-Poisson with shape 10. Positive coupling shares
    the low or high component; negative coupling swaps them. This is the
    untruncated version of make_pmf. The NB tail beyond 127 is recorded.
    """
    low = (10.0, 10.0 / 12.0)
    high = (10.0, 10.0 / 48.0)
    tail = float(nbinom.sf(127, 10.0, 10.0 / (10.0 + 48.0)))
    specs = [
        ("count2d_positive", (
            dict(weight=0.5, alpha=(low[0], low[0]), beta=(low[1], low[1])),
            dict(weight=0.5, alpha=(high[0], high[0]), beta=(high[1], high[1])),
        )),
        ("count2d_negative", (
            dict(weight=0.5, alpha=(low[0], high[0]), beta=(low[1], high[1])),
            dict(weight=0.5, alpha=(high[0], low[0]), beta=(high[1], low[1])),
        )),
    ]
    targets = []
    for name, components in specs:
        mean = sum(item["weight"] * item["alpha"][0] / item["beta"][0] for item in components)
        targets.append(dict(
            name=name, dim=2, terminal=100.0, upper=127.0, mean_level=float(mean),
            components=components, nb_tail_beyond_127=tail,
        ))
    return targets


def sample_latent(rng, spec, samples):
    if "atoms" in spec:
        weights = np.asarray(spec["weights"], dtype=np.float64)
        weights = weights / weights.sum()
        choice = rng.choice(len(weights), size=samples, p=weights)
        return np.asarray(spec["atoms"], dtype=np.float64)[choice]
    latent = np.zeros((samples, spec["dim"]))
    weights = np.array([item["weight"] for item in spec["components"]])
    choice = rng.choice(len(weights), size=samples, p=weights / weights.sum())
    for index, item in enumerate(spec["components"]):
        mask = choice == index
        count = int(mask.sum())
        if count == 0:
            continue
        for coord in range(spec["dim"]):
            latent[mask, coord] = rng.gamma(item["alpha"][coord], 1.0 / item["beta"][coord], size=count)
    return latent


def gamma_poisson_logpmf(count, exposure, alpha, beta):
    count = np.asarray(count, dtype=np.float64)
    exposure = float(exposure)
    if exposure == 0.0:
        out = np.zeros(count.shape, dtype=np.float64)
        out[count > 0] = -np.inf
        return out
    return (
        gammaln(alpha + count) - gammaln(alpha) + alpha * math.log(beta)
        - (alpha + count) * np.log(beta + exposure) + xlogy(count, exposure) - gammaln(count + 1.0)
    )


def mixture_log_path(totals, increments, gaps, components):
    terminal = float(np.sum(gaps))
    columns = []
    allocation = xlogy(increments, gaps[None, :, None]).sum(axis=1) - gammaln(increments + 1).sum(axis=1)
    for item in components:
        logp = np.full(totals.shape[0], math.log(item["weight"]))
        for coord in range(totals.shape[1]):
            logp += gamma_poisson_logpmf(totals[:, coord], terminal, item["alpha"][coord], item["beta"][coord])
            logp += -xlogy(totals[:, coord], terminal) + allocation[:, coord]
        columns.append(logp)
    return logsumexp(np.column_stack(columns), axis=1)


def mixture_moments(state, gamma, components):
    columns = []
    for item in components:
        logp = np.full(state.shape[0], math.log(item["weight"]))
        for coord in range(state.shape[1]):
            logp += gamma_poisson_logpmf(state[:, coord], gamma, item["alpha"][coord], item["beta"][coord])
        columns.append(logp)
    logp = np.column_stack(columns)
    logp -= logsumexp(logp, axis=1, keepdims=True)
    weight = np.exp(logp)
    mean = np.zeros_like(state, dtype=np.float64)
    second = np.zeros_like(state, dtype=np.float64)
    third = np.zeros_like(state, dtype=np.float64)
    for index, item in enumerate(components):
        for coord in range(state.shape[1]):
            shape = item["alpha"][coord] + state[:, coord]
            rate = item["beta"][coord] + float(gamma)
            comp_mean = shape / rate
            mean[:, coord] += weight[:, index] * comp_mean
            second[:, coord] += weight[:, index] * (comp_mean ** 2 + shape / rate ** 2)
            third[:, coord] += weight[:, index] * (shape * (shape + 1.0) * (shape + 2.0) / rate ** 3)
    return mean, second, third


def exposure_grid(steps, terminal, schedule):
    """Local gaps from Focused_Experiments_and_Step_Selection_CN_20261209.

    constant: gamma_i = Gamma * i/T, so h_i = Gamma/T.
    quadratic: gamma_i = Gamma * (i/T)^2, so h_i = Gamma * (2i+1)/T^2.
    Gamma/T is only a reference step size on the quadratic grid.
    """
    unit = np.arange(steps + 1, dtype=np.float64) / steps
    if schedule == "constant":
        gamma = terminal * unit
    elif schedule == "quadratic":
        gamma = terminal * unit ** 2
    else:
        raise ValueError(schedule)
    return gamma[:-1], np.diff(gamma)


def poisson_logpmf(count, rate):
    count = np.asarray(count, dtype=np.int64)
    rate = np.asarray(rate, dtype=np.float64)
    out = -rate + xlogy(count, np.maximum(rate, 0.0)) - gammaln(count + 1)
    zero = rate <= 0.0
    out = np.where(zero & (count == 0), 0.0, out)
    out = np.where(zero & (count > 0), -np.inf, out)
    return out


def nb_logpmf(count, gap, mean, variance):
    count = np.asarray(count, dtype=np.int64)
    mean = np.asarray(mean, dtype=np.float64)
    variance = np.maximum(np.asarray(variance, dtype=np.float64), 0.0)
    poisson = poisson_logpmf(count, gap * mean)
    active = variance > 0.0
    if not np.any(active):
        return poisson
    inv_shape = np.zeros_like(variance)
    inv_shape[active] = variance[active] / np.maximum(mean[active], 1e-30) ** 2
    scale = gap * variance / np.maximum(mean, 1e-30)
    ratio = np.ones_like(scale)
    np.divide(np.log1p(scale), scale, out=ratio, where=scale > 0.0)
    result = -gap * mean * ratio + xlogy(count, gap * np.maximum(mean, 0.0))
    result -= count * np.log1p(scale) + gammaln(count + 1)
    kmax = int(np.max(count, initial=0))
    if kmax > 1:
        width = kmax - 1
        chunk = max(1, min(count.size, 2_000_000 // width))
        flat_count = count.ravel()
        flat_inv = inv_shape.ravel()
        flat_result = result.ravel()
        for start in range(0, flat_count.size, chunk):
            stop = start + chunk
            local = flat_count[start:stop]
            local_max = int(local.max())
            if local_max <= 1:
                continue
            ell = np.arange(1, local_max, dtype=np.float64)
            terms = np.log1p(ell[:, None] * flat_inv[start:stop][None, :])
            terms *= ell[:, None] < local[None, :]
            flat_result[start:stop] += terms.sum(axis=0)
        result = flat_result.reshape(count.shape)
    return np.where(active, result, poisson)


def exact_log_path(totals, increments, gaps, atoms, log_weights):
    terminal = float(np.sum(gaps))
    atom_total = atoms.sum(axis=1)
    score = log_weights[None, :] - terminal * atom_total[None, :]
    for coord in range(atoms.shape[1]):
        score = score + xlogy(totals[:, coord:coord + 1], atoms[None, :, coord])
    base = xlogy(increments, gaps[None, :, None]).sum(axis=(1, 2))
    base -= gammaln(increments + 1).sum(axis=(1, 2))
    return logsumexp(score, axis=1) + base


def posterior_moments(state, gamma, atoms, log_weights):
    score = log_weights[None, :] - float(gamma) * atoms.sum(axis=1)[None, :]
    for coord in range(atoms.shape[1]):
        score = score + xlogy(state[:, coord:coord + 1], atoms[None, :, coord])
    score -= logsumexp(score, axis=1, keepdims=True)
    weight = np.exp(score)
    mean = weight @ atoms
    second = weight @ (atoms ** 2)
    third = weight @ (atoms ** 3)
    return mean, second, third


def project_moments(mean, second, gap, upper, mode):
    bias_mean = K1 * upper * gap ** 2
    bias_second = K2 * (upper ** 2) * gap
    sign_mean = 0.0
    sign_second = 0.0
    if mode in ("mean_plus", "both_plus"):
        sign_mean = 1.0
    elif mode == "mean_minus":
        sign_mean = -1.0
    if mode == "second_plus":
        sign_second = 1.0
    elif mode == "second_minus":
        sign_second = -1.0
    elif mode == "both_plus":
        sign_second = 1.0
    predicted_mean = np.clip(mean + sign_mean * bias_mean, 0.0, upper)
    lower = predicted_mean ** 2
    upper_m2 = upper * predicted_mean
    predicted_second = np.clip(second + sign_second * bias_second, lower, upper_m2)
    return predicted_mean, predicted_second, bias_mean, bias_second


def positive_part(log_ratio):
    out = np.zeros_like(log_ratio)
    negative = log_ratio < 0.0
    out[negative] = -np.expm1(log_ratio[negative])
    return out


def one_row(spec, steps, schedule, mode, samples, seed):
    rng = np.random.default_rng(seed)
    latent = sample_latent(rng, spec, samples)
    gammas, gaps = exposure_grid(steps, spec["terminal"], schedule)
    increments = rng.poisson(latent[:, None, :] * gaps[None, :, None])
    totals = increments.sum(axis=1)
    if "atoms" in spec:
        atoms = np.asarray(spec["atoms"], dtype=np.float64)
        weights = np.asarray(spec["weights"], dtype=np.float64)
        weights = weights / weights.sum()
        log_p = exact_log_path(totals, increments, gaps, atoms, np.log(weights))
    else:
        atoms = None
        log_p = mixture_log_path(totals, increments, gaps, spec["components"])
    if not np.all(np.isfinite(log_p)):
        raise FloatingPointError("exact path likelihood underflow")
    log_q = {name: np.zeros(samples) for name in ("poisson", "nb")}
    state = np.zeros((samples, spec["dim"]), dtype=np.int64)
    upper = float(spec["upper"])
    mean_error_avg = 0.0
    second_error_avg = 0.0
    weighted_m1 = 0.0
    weighted_m2 = 0.0
    kernel_remainder = 0.0
    for gamma, gap, step in zip(gammas, gaps, range(steps)):
        count = increments[:, step, :]
        if atoms is not None:
            mean, second, third = posterior_moments(state, gamma, atoms, np.log(weights))
        else:
            mean, second, third = mixture_moments(state, gamma, spec["components"])
        predicted_mean, predicted_second, _, _ = project_moments(mean, second, gap, upper, mode)
        abs_m1 = np.mean(np.abs(predicted_mean - mean))
        abs_m2 = np.mean(np.abs(predicted_second - second))
        mean_error_avg += float(abs_m1)
        second_error_avg += float(abs_m2)
        # Appendix A.4 / Focused txt: weight each step by its own h_i.
        weighted_m1 += float((gap + 4.0 * upper * gap ** 2) * abs_m1)
        weighted_m2 += float(2.0 * gap ** 2 * abs_m2)
        kernel_remainder += float((2.0 / 3.0) * gap ** 3 * np.mean(np.maximum(third - mean * second, 0.0)))
        variance = np.maximum(predicted_second - predicted_mean ** 2, 0.0)
        for coord in range(spec["dim"]):
            log_q["poisson"] += poisson_logpmf(count[:, coord], gap * predicted_mean[:, coord])
            log_q["nb"] += nb_logpmf(count[:, coord], gap, predicted_mean[:, coord], variance[:, coord])
        state += count
    rows = []
    statistics = {}
    h_ref = float(spec["terminal"] / steps)
    for kernel, log_likelihood in log_q.items():
        statistic = positive_part(log_likelihood - log_p)
        statistics[kernel] = statistic
        rows.append(dict(
            dim=int(spec["dim"]),
            target=spec["name"],
            mean_level=float(spec["mean_level"]),
            gamma_max=float(spec["terminal"]),
            terminal_exposure=float(spec["terminal"]),
            upper=float(upper),
            schedule=schedule,
            steps=int(steps),
            h_reference=h_ref,
            h_min=float(gaps.min()),
            h_max=float(gaps.max()),
            h_sum=float(gaps.sum()),
            h_formula="Gamma/T" if schedule == "constant" else "Gamma*(2i+1)/T^2",
            mode=mode,
            kernel=kernel,
            path_tv=float(statistic.mean()),
            mc_se=float(statistic.std(ddof=1) / np.sqrt(samples)),
            n=int(samples),
            K1=K1,
            K2=K2,
            epsilon1_scale="K1 * upper * h_i^2",
            epsilon2_scale="K2 * upper^2 * h_i",
            mean_abs_m1_error=mean_error_avg / steps,
            mean_abs_m2_error=second_error_avg / steps,
            weighted_m1_term=weighted_m1,
            weighted_m2_term=weighted_m2,
            kernel_remainder_term=kernel_remainder,
            nb_tv_upper_bound=weighted_m1 + weighted_m2 + kernel_remainder,
            quantity="joint_increment_path_tv",
        ))
    gain = statistics["poisson"] - statistics["nb"]
    for row in rows:
        row["paired_poisson_minus_nb"] = float(gain.mean())
        row["paired_mc_se"] = float(gain.std(ddof=1) / np.sqrt(samples))
    return rows


def enumerate_one_step(spec):
    atoms = np.asarray(spec["atoms"], dtype=np.float64)
    weights = np.asarray(spec["weights"], dtype=np.float64)
    weights = weights / weights.sum()
    gap = float(spec["terminal"])
    cap = int(math.ceil(gap * atoms.max() + 12.0 * math.sqrt(gap * atoms.max()) + 20.0))
    count = np.arange(cap + 1)
    exact = np.zeros(cap + 1)
    for weight, atom in zip(weights, atoms[:, 0]):
        exact += weight * np.exp(poisson_logpmf(count, gap * atom[0] if False else gap * float(atom)))
    mean = float(weights @ atoms[:, 0])
    second = float(weights @ atoms[:, 0] ** 2)
    poisson = np.exp(poisson_logpmf(count, gap * mean))
    variance = max(second - mean ** 2, 0.0)
    nb = np.exp(nb_logpmf(count, gap, np.full(cap + 1, mean), np.full(cap + 1, variance)))
    tail = 1.0 - exact.sum()
    return dict(
        poisson=0.5 * float(np.abs(exact - poisson).sum()),
        nb=0.5 * float(np.abs(exact - nb).sum()),
        tail=float(tail),
        cap=cap,
    )


def self_check():
    pure = dict(name="pure", dim=1, terminal=4.0, upper=0.7,
                atoms=np.array([[0.7]]), weights=np.array([1.0]), mean_level=0.7)
    ks = np.arange(30)
    gamma_pmf = np.exp(gamma_poisson_logpmf(ks, 2.0, 10.0, 10.0 / 12.0))
    reference = nbinom.pmf(ks, 10.0, 10.0 / (10.0 + 2.0 * 12.0))
    if float(np.max(np.abs(gamma_pmf - reference))) > 1e-10:
        raise AssertionError("gamma-poisson marginal does not match NB")
    pure_row = one_row(pure, 8, "constant", "unbiased", 2000, 11)
    for row in pure_row:
        if row["path_tv"] > 1e-8:
            raise AssertionError("single-atom trajectory TV is not zero")
    gaps = exposure_grid(16, 16.0, "quadratic")[1]
    if abs(float(gaps.min()) - 16.0 / 16.0 ** 2) > 1e-12 or abs(float(gaps.max()) - 16.0 * 31 / 16.0 ** 2) > 1e-12:
        raise AssertionError("quadratic local gaps do not match Gamma*(2i+1)/T^2")
    if abs(float(gaps.sum()) - 16.0) > 1e-12:
        raise AssertionError("quadratic gaps do not sum to gamma_max")
    spec = one_d_targets()[1]
    spec = dict(spec, terminal=4.0)
    enumerated = enumerate_one_step(spec)
    monte = one_row(spec, 1, "constant", "unbiased", 200000, 12)
    report = {"pure_max_tv": max(row["path_tv"] for row in pure_row), "enumerated": enumerated}
    for row in monte:
        reference = enumerated[row["kernel"]]
        if abs(row["path_tv"] - reference) > 6.0 * row["mc_se"] + 1e-6:
            raise AssertionError(f"T=1 enumeration mismatch {row['kernel']}")
        report[row["kernel"]] = row["path_tv"]
    report["status"] = "passed"
    return report


def declared_jobs():
    jobs = []
    for spec in one_d_targets():
        for schedule in ("constant", "quadratic"):
            for steps in T_1D:
                for mode in MODES:
                    jobs.append((spec, steps, schedule, mode, N_1D))
    for spec in two_d_targets():
        for schedule in ("constant", "quadratic"):
            for steps in T_2D:
                for mode in MODES:
                    jobs.append((spec, steps, schedule, mode, N_2D))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--time-one-2d", action="store_true")
    args = parser.parse_args()
    if args.self_check_only:
        print(json.dumps(self_check()))
        return
    if args.time_one_2d:
        spec = two_d_targets()[0]
        started = time.perf_counter()
        one_row(spec, 32, "constant", "unbiased", 2000, 3)
        print(json.dumps(dict(seconds=time.perf_counter() - started, mean=spec["mean_level"],
                              tail=spec.get("nb_tail_beyond_127"))))
        return
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    jobs = declared_jobs()
    plan = dict(
        quantity="joint increment-path TV, exact-path likelihood ratio",
        gamma_max_1d=16.0,
        gamma_max_2d=100.0,
        schedules=["constant", "quadratic"],
        h_constant="Gamma/T",
        h_quadratic="Gamma*(2i+1)/T^2",
        K1=K1, K2=K2,
        epsilon1="K1 * coordinate_upper * h_i^2",
        epsilon2="K2 * coordinate_upper^2 * h_i",
        weighted_terms="sum_i (h_i+4L h_i^2) E|m1 err| + 2 sum_i h_i^2 E|m2 err| + (2/3) sum_i h_i^3 E[m3-m1 m2]_+",
        modes=list(MODES),
        T_1d=list(T_1D), T_2d=list(T_2D),
        n_1d=N_1D, n_2d=N_2D, seed=SEED,
        rows=len(jobs),
        note="Focused txt dynamic-h: constant uses one h=Gamma/T; quadratic uses local h_i=Gamma*(2i+1)/T^2 in bias and weighted bound terms. K1/K2 fixed before any row.",
    )
    (OUT / "plan_before_run.json").write_text(json.dumps(plan, indent=2) + "\n")
    checks = self_check()
    (OUT / "selfcheck.json").write_text(json.dumps(checks, indent=2) + "\n")
    path = OUT / "rows.csv"
    started = time.perf_counter()
    with path.open("w", newline="") as stream:
        writer = None
        for index, (spec, steps, schedule, mode, samples) in enumerate(jobs):
            rows = one_row(spec, steps, schedule, mode, samples, SEED + index)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            print(json.dumps(dict(index=index, target=spec["name"], steps=steps, schedule=schedule, mode=mode,
                                  poisson=rows[0]["path_tv"], nb=rows[1]["path_tv"])), flush=True)
    (OUT / "completed.json").write_text(json.dumps(dict(
        rows=len(jobs), elapsed_seconds=time.perf_counter() - started, status="completed"
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
