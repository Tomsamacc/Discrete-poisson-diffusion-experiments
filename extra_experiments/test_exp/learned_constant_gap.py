import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent if HERE.parent.name == "extra_experiments" else HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sample import make_gammas, posterior_moments, reverse_step
from sample_tests import load_model
import oracle_kernels as ok


GMAX = 100.0
RUNS = (
    ("gamma_ltj", "m23", "experiments/focus1d/gamma_ltj/p0_root_mkl_m23/best.pt", ("poisson", "nb", "twopois")),
    ("poissmix3", "m23", "experiments/focus1d/poissmix3/p0_root_mkl_m23/best.pt", ("poisson", "nb", "twopois")),
    ("gamma_ltj", "m2", "experiments/focus1d/gamma_ltj/p0_root_mkl_m2/best.pt", ("poisson", "nb")),
    ("poissmix3", "m2", "experiments/focus1d/poissmix3/p0_root_mkl_m2/best.pt", ("poisson", "nb")),
)


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def poissmix_atoms():
    ks = np.arange(0, 180)
    p = (stats.poisson.pmf(ks, 1) + stats.poisson.pmf(ks, 50) + stats.poisson.pmf(ks, 100)) / 3.0
    p = np.clip(p, 0.0, None)
    keep = p > 1e-16
    atoms = ks[keep].astype(np.float64)
    w = p[keep]
    w = w / w.sum()
    return atoms, np.log(w)


def oracle_moments(dataset, z, gamma, atoms, log_w):
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    if dataset == "gamma_ltj":
        raw = ok.gamma_posterior_moments(z, gamma, rate0=0.1, order=3)
        return [np.asarray(v, dtype=np.float64) for v in raw]
    post = ok.finite_posterior(z, gamma, atoms, log_w)
    return ok.raw_moments_from_posterior(post, atoms, order=3)


def draw_exact(dataset, gamma, n, rng, atoms, log_w):
    if dataset == "gamma_ltj":
        x = rng.exponential(10.0, size=n)
    else:
        w = np.exp(log_w)
        x = rng.choice(atoms, size=n, p=w)
    if float(gamma) <= 0.0:
        z = np.zeros(n, dtype=np.int64)
    else:
        z = rng.poisson(float(gamma) * x)
    return x, z


def sample_law(model, args, kernel, gammas, n, batch, seed, dataset, atoms, log_w):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device = torch.device("cpu")
    hs = gammas[1:] - gammas[:-1]
    g_last = float(gammas[-1].item())
    counts = []
    scaled = []
    nfe = 0
    diagnostic_forwards = 0
    sample_seconds = 0.0
    diagnostic_seconds = 0.0
    fb = 0
    fb_n = 0
    on = {"h_abs_m": np.zeros(3), "weight": 0.0}
    t0 = time.perf_counter()
    left = int(n)
    while left > 0:
        b = min(int(batch), left)
        z = torch.zeros(b, 1, device=device)
        for i in range(hs.numel()):
            g = float(gammas[i].item())
            h = float(hs[i].item())
            stats = {} if kernel == "twopois" else None
            order = max(1, int(getattr(args, "k_max", 1)))
            diag_started = time.perf_counter()
            moms = posterior_moments(model, z, g, args, order=order)
            hat = [m.detach().cpu().numpy().reshape(-1) for m in moms]
            star = oracle_moments(dataset, z.detach().cpu().numpy().reshape(-1), g, atoms, log_w)
            diagnostic_seconds += time.perf_counter() - diag_started
            diagnostic_forwards += b
            for k in range(min(order, len(hat), len(star))):
                on["h_abs_m"][k] += float(h) * float(np.sum(np.abs(hat[k] - star[k])))
            on["weight"] += float(h) * b
            sample_started = time.perf_counter()
            z = reverse_step(model, z, g, h, kernel, args, stats=stats)
            sample_seconds += time.perf_counter() - sample_started
            nfe += b
            if stats is not None:
                fb += int(stats.get("fallback", 0))
                fb_n += int(stats.get("n", 0))
        raw = z.detach().cpu().numpy().reshape(-1)
        counts.append(np.rint(raw).astype(np.int64))
        scaled.append(raw / max(g_last, 1e-12))
        left -= b
    return {
        "counts": np.concatenate(counts),
        "scaled": np.concatenate(scaled),
        "nfe": nfe,
        "diagnostic_forwards": int(diagnostic_forwards),
        "sample_seconds": float(sample_seconds),
        "diagnostic_seconds": float(diagnostic_seconds),
        "runtime_sec": time.perf_counter() - t0,
        "fallback_frac": None if fb_n == 0 else fb / fb_n,
        "on_policy_sum_h_abs": (on["h_abs_m"] / max(int(n), 1)).tolist(),
        "on_policy_sum_h": float(on["weight"]) / max(int(n), 1),
        "gamma_last": g_last,
    }


def exact_forward_summary(model, args, dataset, steps, n, seed, atoms, log_w):
    rng = np.random.default_rng(int(seed) + 17)
    device = torch.device("cpu")
    h = GMAX / float(steps)
    acc = np.zeros(3)
    acc_w = 0.0
    rows = []
    keep_detail = steps in (100, 500, 2000, 10000)
    for i in range(int(steps)):
        gamma = i * h
        _x, z = draw_exact(dataset, gamma, n, rng, atoms, log_w)
        zt = torch.tensor(z, dtype=torch.float32, device=device).view(-1, 1)
        moms = posterior_moments(model, zt, float(gamma), args, order=3)
        hat = [m.detach().cpu().numpy().reshape(-1) for m in moms]
        star = oracle_moments(dataset, z, gamma, atoms, log_w)
        means = []
        for k in range(3):
            err = np.abs(hat[k] - star[k])
            means.append(float(np.mean(err)))
            acc[k] += h * means[-1]
        acc_w += h
        if keep_detail:
            rows.append(
                {
                    "gamma": gamma,
                    "mean_abs_m1": means[0],
                    "mean_abs_m2": means[1],
                    "mean_abs_m3": means[2],
                    "p90_abs_m1": float(np.quantile(np.abs(hat[0] - star[0]), 0.9)),
                    "p99_abs_m1": float(np.quantile(np.abs(hat[0] - star[0]), 0.99)),
                }
            )
    return {"sum_h_mean_abs": (acc / max(acc_w, 1e-12) * acc_w).tolist(), "sum_h": acc.tolist(), "rows": rows, "n_mc": int(n)}


def count_metrics(dataset, counts):
    counts = np.asarray(counts)
    if dataset == "gamma_ltj":
        p = 0.1 / (0.1 + GMAX)
        cap = int(stats.nbinom.ppf(0.999, 1.0, p))
        ks = np.arange(0, cap + 1)
        exact = stats.nbinom.pmf(ks, 1.0, p)
        exact_tail = float(stats.nbinom.sf(cap, 1.0, p))
        inside = (counts >= 0) & (counts <= cap)
        emp = np.bincount(counts[inside], minlength=cap + 1).astype(np.float64) / max(counts.size, 1)
        ref = stats.nbinom.rvs(1.0, p, size=max(counts.size, 1) * 5, random_state=0)
    else:
        atoms, log_w = poissmix_atoms()
        cap = int(GMAX * np.max(atoms) + 12.0 * np.sqrt(GMAX * np.max(atoms)) + 20)
        exact = np.zeros(cap + 1, dtype=np.float64)
        w = np.exp(log_w)
        for atom, weight in zip(atoms, w):
            mu = GMAX * float(atom)
            if mu <= 0.0:
                exact[0] += float(weight)
                continue
            half = int(12.0 * np.sqrt(mu) + 30.0)
            lo = max(0, int(mu) - half)
            hi = min(cap, int(mu) + half)
            ks = np.arange(lo, hi + 1)
            exact[lo : hi + 1] += float(weight) * stats.poisson.pmf(ks, mu)
        exact_tail = float(max(0.0, 1.0 - exact.sum()))
        inside = (counts >= 0) & (counts <= cap)
        emp = np.bincount(counts[inside], minlength=cap + 1).astype(np.float64) / max(counts.size, 1)
        rng = np.random.default_rng(0)
        x = rng.choice(atoms, size=counts.size * 5, p=w)
        ref = rng.poisson(GMAX * x)
    window = 0.5 * float(np.abs(emp - exact[: emp.size] if exact.size >= emp.size else np.pad(exact, (0, emp.size - exact.size))).sum())
    gen_over = float(np.mean(~inside))
    wd = float(stats.wasserstein_distance(np.asarray(counts, dtype=np.float64), np.asarray(ref, dtype=np.float64))) if counts.size and np.size(ref) else None
    return {
        "count_tv_window": window,
        "count_overflow_gen": gen_over,
        "count_overflow_exact": exact_tail,
        "count_wd_mc": wd,
        "count_cap": int(cap),
    }


def data_metrics(dataset, scaled):
    scaled = np.asarray(scaled, dtype=np.float64).reshape(-1)
    val = np.load(ROOT / "data" / dataset / "val.npy").astype(np.float64).reshape(-1)
    if scaled.size == 0 or val.size == 0 or not np.isfinite(scaled).all() or not np.isfinite(val).all():
        wd = None
    else:
        wd = float(stats.wasserstein_distance(scaled, val))
    if dataset == "gamma_ltj":
        edges = np.linspace(0.0, 100.0, 201)
        hist, _ = np.histogram(scaled, bins=edges)
        emp = hist / max(scaled.size, 1)
        exact = stats.gamma.cdf(edges[1:], a=1.0, scale=10.0) - stats.gamma.cdf(edges[:-1], a=1.0, scale=10.0)
        gen_over = float(np.mean((scaled < 0.0) | (scaled > 100.0)))
        exact_over = float(1.0 - stats.gamma.cdf(100.0, a=1.0, scale=10.0))
        window = 0.5 * float(np.abs(emp - exact).sum())
    else:
        rounded = np.rint(scaled).astype(np.int64)
        cap = 200
        inside = (rounded >= 0) & (rounded <= cap)
        emp = np.bincount(rounded[inside], minlength=cap + 1).astype(np.float64) / max(rounded.size, 1)
        ks = np.arange(0, cap + 1)
        exact = (stats.poisson.pmf(ks, 1) + stats.poisson.pmf(ks, 50) + stats.poisson.pmf(ks, 100)) / 3.0
        exact = exact / max(float(exact.sum() + stats.poisson.sf(cap, 100)), 1e-12)
        gen_over = float(np.mean(~inside))
        exact_over = float(stats.poisson.sf(cap, 100) / 3.0)
        window = 0.5 * float(np.abs(emp - exact).sum())
    return {
        "data_wd_val": wd,
        "data_binned_tv_window": window,
        "data_overflow_gen": gen_over,
        "data_overflow_ref": exact_over,
    }


def main():
    t0 = time.perf_counter()
    dest = ROOT / "test_exp" / "results" / "e3_learned_gap"
    dest.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    atoms, log_w = poissmix_atoms()
    commit = git_commit()
    summary = []
    for dataset, tag, rel, kernels in RUNS:
        ckpt = ROOT / rel
        model, args = load_model(ckpt, device)
        model.eval()
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        train_seed = int((blob.get("args") or {}).get("seed", 0))
        epoch = blob.get("epoch")
        schedules = ("constant", "quadratic") if tag == "m23" else ("constant",)
        for steps in ok.T_FULL:
            for schedule in schedules:
                power = 1.0 if schedule == "constant" else 2.0
                seeds = (0, 1, 2) if tag == "m23" and schedule == "constant" and steps in (100, 500, 2000) else (0,)
                for seed in seeds:
                    for kernel in kernels:
                        key = f"{dataset}_{tag}_{schedule}_T{steps}_{kernel}_s{seed}"
                        out_json = dest / f"{key}.json"
                        if out_json.is_file():
                            print("skip", key, flush=True)
                            continue
                        print("run", key, flush=True)
                        gammas = make_gammas("uniform" if power == 1.0 else "quad", int(steps), 0.0, GMAX, device, power=power)
                        sampled = sample_law(
                            model, args, kernel, gammas, 10000, 4096, seed, dataset, atoms, log_w
                        )
                        metrics = {
                            "experiment_id": "e3_learned_constant_gap",
                            "git_commit": commit,
                            "dataset": dataset,
                            "tag": tag,
                            "ckpt": str(ckpt),
                            "epoch": epoch,
                            "training_seed": train_seed,
                            "sampling_seed": int(seed),
                            "ema": False,
                            "gamma_max": GMAX,
                            "T": int(steps),
                            "schedule": schedule,
                            "power": power,
                            "kernel": kernel,
                            "n_samples": 10000,
                            "nb_variance": "one model forward is counted per reverse step; NB is not charged as two forwards",
                            "twopois": "posterior_moments heads through two_pois_gap",
                            "state_source_on_policy": "approx_onpolicy",
                            **{k: sampled[k] for k in ("nfe", "diagnostic_forwards", "sample_seconds", "diagnostic_seconds", "runtime_sec", "fallback_frac", "on_policy_sum_h_abs", "on_policy_sum_h", "gamma_last")},
                        }
                        metrics.update(count_metrics(dataset, sampled["counts"]))
                        metrics.update(data_metrics(dataset, sampled["scaled"]))
                        if tag == "m23" and kernel == "twopois" and seed == 0 and schedule == "constant":
                            diag = exact_forward_summary(model, args, dataset, steps, 1024, seed, atoms, log_w)
                            metrics["exact_forward_sum_h_abs"] = diag["sum_h"]
                            metrics["exact_forward_n_mc"] = diag["n_mc"]
                            (dest / f"{key}_gamma_errors.json").write_text(json.dumps(diag["rows"]) + "\n")
                        np.savez_compressed(dest / f"{key}.npz", counts=sampled["counts"], scaled=sampled["scaled"])
                        out_json.write_text(json.dumps(metrics, indent=2) + "\n")
                        summary.append({"key": key, "count_tv_window": metrics["count_tv_window"], "count_wd_mc": metrics["count_wd_mc"], "runtime_sec": metrics["runtime_sec"]})
                        print(json.dumps(summary[-1]), flush=True)
        del model
    (dest / "summary.json").write_text(
        json.dumps({"git_commit": commit, "rows": summary, "runtime_sec": time.perf_counter() - t0}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
