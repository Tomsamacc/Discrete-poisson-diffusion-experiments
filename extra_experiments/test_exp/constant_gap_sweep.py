import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import oracle_kernels as ok


GMAX = 100.0
KERNELS = ("exact", "poisson", "nb", "twopois")


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def truncated_count_prior(name):
    if name == "nb":
        ks = np.arange(0, 250)
        p = stats.nbinom.pmf(ks, 5, 0.2)
    elif name == "poismix2":
        ks = np.arange(0, 140)
        p = 0.5 * stats.poisson.pmf(ks, 5) + 0.5 * stats.poisson.pmf(ks, 50)
    elif name == "poissmix3":
        ks = np.arange(0, 180)
        p = (
            stats.poisson.pmf(ks, 1)
            + stats.poisson.pmf(ks, 50)
            + stats.poisson.pmf(ks, 100)
        ) / 3.0
    else:
        raise ValueError(name)
    p = np.clip(p, 0.0, None)
    keep = p > 1e-16
    atoms = ks[keep].astype(np.float64)
    w = p[keep]
    w = w / w.sum()
    return atoms, w


def binned_data_tv(pmf, gmax, atoms, weights, lo, hi, n_bins):
    ks = np.arange(pmf.size, dtype=np.float64) / float(gmax)
    edges = np.linspace(lo, hi, int(n_bins) + 1)
    idx = np.clip(np.digitize(ks, edges) - 1, 0, n_bins - 1)
    inside = (ks >= lo) & (ks <= hi)
    emp = np.zeros(n_bins, dtype=np.float64)
    np.add.at(emp, idx[inside], pmf[inside])
    emp_over = float(pmf[~inside].sum() + max(0.0, 1.0 - float(pmf.sum())))
    exact = np.zeros(n_bins, dtype=np.float64)
    over = 0.0
    for atom, weight in zip(atoms, weights):
        if lo <= float(atom) <= hi:
            bin_id = int(np.clip(np.digitize([atom], edges)[0] - 1, 0, n_bins - 1))
            exact[bin_id] += float(weight)
        else:
            over += float(weight)
    window = 0.5 * float(np.abs(emp - exact).sum())
    coarsened = 0.5 * float(np.abs(emp - exact).sum() + abs(emp_over - over))
    return window, coarsened, emp_over, over


def dp_gamma(t_steps, gmax, rate0, kernel, version):
    h = float(gmax) / float(t_steps)
    rate0 = float(rate0)
    p_end = rate0 / (rate0 + float(gmax))
    one_minus = max(1.0 - p_end, 1e-15)
    cap = int(np.log(1e-8) / np.log(one_minus)) + 8
    p = np.zeros(cap + 1, dtype=np.float64)
    p[0] = 1.0
    lost = 0.0
    fb_mass = 0.0
    seen = 0.0
    invalid_ideal = 0.0
    aborted = False
    for step in range(int(t_steps)):
        gamma = step * h
        idx = np.flatnonzero(p > 1e-18)
        if idx.size == 0:
            break
        lo = int(idx[0])
        hi = int(idx[-1])
        z = np.arange(lo, hi + 1, dtype=np.float64)
        p_slice = p[lo : hi + 1]
        nxt = np.zeros_like(p)
        rate = gamma + rate0
        shape = z + 1.0
        if kernel == "exact":
            mean_k = h * shape / rate
            var_k = mean_k + (h * h) * shape / rate ** 2
            kmax = ok.kmax_of(float(np.max(mean_k)), float(np.max(var_k)), limit=2500)
            q, tail = ok.nbinom_batch(shape, rate / (rate + h), kmax)
            fb = np.zeros(z.shape[0], dtype=bool)
        else:
            moms = ok.gamma_posterior_moments(z, gamma, rate0=rate0, order=3)
            if kernel == "poisson":
                q, tail, fb = ok.kernel_q_batch("poisson", version, moms[0], moms[1], moms[2], h, ok.kmax_of(float(np.max(h * moms[0])), float(np.max(h * moms[0])), limit=2500))
            elif kernel == "nb":
                v = np.maximum(moms[1] - moms[0] * moms[0], 0.0)
                mean_k = h * np.maximum(moms[0], 0.0)
                var_k = mean_k + (h * h) * v
                kmax = ok.kmax_of(float(np.max(mean_k)), float(np.max(var_k)), limit=2500)
                q, tail, fb = ok.kernel_q_batch("nb", version, moms[0], moms[1], moms[2], h, kmax)
            else:
                tp = ok.two_point(moms[0], moms[1], moms[2], clamp=(version == "stabilized"))
                x2 = np.nan_to_num(np.asarray(tp["x2"], dtype=np.float64), nan=0.0)
                mean_k = h * np.maximum(np.maximum(moms[0], 0.0), np.maximum(x2, 0.0))
                kmax = ok.kmax_of(float(np.nanmax(mean_k)), float(np.nanmax(mean_k)), limit=2500)
                q, tail, fb = ok.kernel_q_batch("twopois", version, moms[0], moms[1], moms[2], h, kmax)
                bad = float(np.dot(p_slice, fb.astype(np.float64)))
                if version == "ideal" and bad > 1e-8:
                    invalid_ideal += bad
                    aborted = True
                    break
        seen += float(p_slice.sum())
        fb_mass += float(np.dot(p_slice, fb.astype(np.float64)))
        lost += ok.transport_slice(nxt, p_slice, q, tail, lo)
        p = nxt
    return {
        "p": p,
        "lost": lost,
        "cap": cap,
        "h": h,
        "invalid_ideal_mass": invalid_ideal,
        "fallback_mass": fb_mass,
        "seen_mass": seen,
        "aborted": aborted,
    }


def gamma_check():
    out = dp_gamma(4, GMAX, 0.1, "exact", "ideal")
    p_end = 0.1 / (0.1 + GMAX)
    ks = np.arange(out["cap"] + 1)
    exact = stats.nbinom.pmf(ks, 1.0, p_end)
    tail = float(stats.nbinom.sf(out["cap"], 1.0, p_end))
    window, _, upper = ok.tv_parts(exact, tail, out["p"], out["lost"])
    lost = float(out["lost"])
    mass_gap = abs(float(exact.sum()) - float(out["p"].sum()))
    shape = window - 0.5 * mass_gap
    if out["aborted"] or shape > 1e-6 or lost > 1e-3:
        raise SystemExit(
            f"gamma DP control failed shape={shape} window={window} upper={upper} lost={lost}"
        )
    print(f"gamma control shape={shape} window={window} upper={upper} lost={lost}", flush=True)
    return shape


def finite_reference(atoms, weights, cap):
    pmf, tail = ok.finite_endpoint_pmf(atoms, weights, GMAX, cap)
    return pmf, float(tail)


def mc_finite(name, atoms, weights, t_steps, kernel, version, n=20000, seed=0):
    rng = np.random.default_rng(int(seed) + 10007 * int(t_steps) + (0 if version == "ideal" else 17))
    h = float(GMAX) / float(t_steps)
    atoms = np.asarray(atoms, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    log_w = np.log(weights)
    z = np.zeros(int(n), dtype=np.float64)
    fb_count = 0
    seen = 0
    t0 = time.perf_counter()
    for step in range(int(t_steps)):
        gamma = step * h
        post = ok.finite_posterior(z, gamma, atoms, log_w)
        moms = ok.raw_moments_from_posterior(post, atoms, order=3)
        if kernel == "exact":
            cdf = np.cumsum(post, axis=1)
            comp = np.sum(rng.random(z.size).reshape(-1, 1) > cdf, axis=1)
            comp = np.clip(comp, 0, atoms.size - 1)
            rate = h * atoms[comp]
            fb = np.zeros(z.size, dtype=bool)
        elif kernel == "poisson":
            rate = h * np.maximum(moms[0], 0.0)
            fb = np.zeros(z.size, dtype=bool)
        elif kernel == "nb":
            nb = ok.nb_params(moms[0], moms[1], clamp=(version == "stabilized"))
            fb = np.asarray(nb["fallback"], dtype=bool)
            rate = h * np.maximum(moms[0], 0.0)
            ok_row = ~fb
            if np.any(ok_row):
                scale = 1.0 / np.maximum(nb["rate"][ok_row], 1e-12)
                x = rng.gamma(np.maximum(nb["r"][ok_row], 1e-8), scale)
                rate = rate.copy()
                rate[ok_row] = h * np.maximum(x, 0.0)
        else:
            tp = ok.two_point(moms[0], moms[1], moms[2], clamp=(version == "stabilized"))
            thin = np.asarray(tp["thin"], dtype=bool)
            fb = np.asarray(tp["fallback"], dtype=bool) | thin
            w = np.asarray(tp["w"], dtype=np.float64)
            x1 = np.maximum(np.nan_to_num(np.asarray(tp["x1"], dtype=np.float64), nan=0.0), 0.0)
            x2 = np.maximum(np.nan_to_num(np.asarray(tp["x2"], dtype=np.float64), nan=0.0), 0.0)
            pick = rng.random(z.size) < np.clip(w, 0.0, 1.0)
            rate = np.where(pick, h * x1, h * x2)
            rate = np.where(fb, h * np.maximum(moms[0], 0.0), rate)
        z = z + rng.poisson(np.maximum(rate, 0.0))
        fb_count += int(np.sum(fb))
        seen += int(z.size)
    cap = int(max(np.max(z), GMAX * np.max(atoms)) + 8)
    cap = min(cap, int(GMAX * np.max(atoms) + 20.0 * np.sqrt(GMAX * np.max(atoms)) + 50))
    exact, exact_tail = ok.finite_endpoint_pmf(atoms, weights, GMAX, cap)
    inside = (z >= 0) & (z <= cap)
    emp = np.bincount(z[inside].astype(np.int64), minlength=cap + 1).astype(np.float64) / z.size
    window, coarsened, upper = ok.tv_parts(exact, exact_tail, emp, float(np.mean(~inside)))
    ref_x = rng.choice(atoms, size=z.size, p=weights)
    ref = rng.poisson(GMAX * ref_x)
    wd = float(np.mean(np.abs(np.sort(z) - np.sort(ref.astype(np.float64)))))
    return {
        "prior": name,
        "T": int(t_steps),
        "h": h,
        "gamma_max": GMAX,
        "schedule": "constant",
        "kernel": kernel,
        "version": version,
        "output": "count",
        "state_source": "monte_carlo",
        "n_samples": int(n),
        "sampling_seed": int(seed),
        "cap": int(cap),
        "tv_window": window,
        "tv_coarsened": coarsened,
        "tv_upper": upper,
        "exact_tail": exact_tail,
        "lost_mass": float(np.mean(~inside)),
        "approx_mass": float(np.mean(inside)),
        "wd_window": wd,
        "fallback_mass": fb_count / max(seen, 1),
        "invalid_ideal_mass": 0.0,
        "aborted": False,
        "binned_tv_data_window": None,
        "binned_tv_data_coarsened": None,
        "data_overflow_gen": None,
        "data_overflow_prior": None,
        "runtime_sec": time.perf_counter() - t0,
        "bound_source": "not_computed_compound_prior",
    }


def one_finite(name, atoms, weights, t_steps, kernel, version, bounds):
    t0 = time.perf_counter()
    out = ok.dp_finite(atoms, weights, t_steps, GMAX, kernel, version)
    exact, exact_tail = finite_reference(atoms, weights, out["cap"])
    window, coarsened, upper = ok.tv_parts(exact, exact_tail, out["p"], out["lost"])
    data_window, data_coarse, emp_over, prior_over = binned_data_tv(
        out["p"], GMAX, atoms, weights, 0.0, float(np.max(atoms)) * 1.25 + 1.0, 200
    )
    row = {
        "prior": name,
        "T": int(t_steps),
        "h": out["h"],
        "gamma_max": GMAX,
        "schedule": "constant",
        "kernel": kernel,
        "version": version,
        "output": "count",
        "state_source": "dp_from_zero",
        "cap": int(out["cap"]),
        "tv_window": window,
        "tv_coarsened": coarsened,
        "tv_upper": upper,
        "exact_tail": exact_tail,
        "lost_mass": out["lost"],
        "approx_mass": float(out["p"].sum()),
        "wd_window": ok.wd_window(out["p"], exact),
        "fallback_mass": out["fallback_mass"],
        "invalid_ideal_mass": out["invalid_ideal_mass"],
        "aborted": out["aborted"],
        "binned_tv_data_window": data_window,
        "binned_tv_data_coarsened": data_coarse,
        "data_overflow_gen": emp_over,
        "data_overflow_prior": prior_over,
        "runtime_sec": time.perf_counter() - t0,
    }
    if bounds is not None:
        row.update(bounds)
    return row


def mc_gamma(t_steps, kernel, version, n=20000, seed=0):
    rng = np.random.default_rng(int(seed) + 17 * int(t_steps) + (0 if version == "ideal" else 3))
    h = float(GMAX) / float(t_steps)
    z = np.zeros(int(n), dtype=np.float64)
    fb_count = 0
    t0 = time.perf_counter()
    for step in range(int(t_steps)):
        gamma = step * h
        moms = ok.gamma_posterior_moments(z, gamma, rate0=0.1, order=3)
        if kernel == "exact":
            shape = z + 1.0
            rate = gamma + 0.1
            x = rng.gamma(np.maximum(shape, 1e-8), 1.0 / rate)
            draw = h * np.maximum(x, 0.0)
            fb = np.zeros(z.size, dtype=bool)
        elif kernel == "poisson":
            draw = h * np.maximum(moms[0], 0.0)
            fb = np.zeros(z.size, dtype=bool)
        elif kernel == "nb":
            nb = ok.nb_params(moms[0], moms[1], clamp=(version == "stabilized"))
            fb = np.asarray(nb["fallback"], dtype=bool)
            draw = h * np.maximum(moms[0], 0.0)
            ok_row = ~fb
            if np.any(ok_row):
                x = rng.gamma(np.maximum(nb["r"][ok_row], 1e-8), 1.0 / np.maximum(nb["rate"][ok_row], 1e-12))
                draw = draw.copy()
                draw[ok_row] = h * np.maximum(x, 0.0)
        else:
            tp = ok.two_point(moms[0], moms[1], moms[2], clamp=(version == "stabilized"))
            thin = np.asarray(tp["thin"], dtype=bool)
            fb = np.asarray(tp["fallback"], dtype=bool) | thin
            w = np.clip(np.nan_to_num(np.asarray(tp["w"], dtype=np.float64), nan=0.5), 0.0, 1.0)
            x1 = np.maximum(np.nan_to_num(np.asarray(tp["x1"], dtype=np.float64), nan=0.0), 0.0)
            x2 = np.maximum(np.nan_to_num(np.asarray(tp["x2"], dtype=np.float64), nan=0.0), 0.0)
            pick = rng.random(z.size) < w
            draw = np.where(pick, h * x1, h * x2)
            draw = np.where(fb, h * np.maximum(moms[0], 0.0), draw)
        z = z + rng.poisson(np.maximum(draw, 0.0))
        fb_count += int(np.sum(fb))
    p_end = 0.1 / (0.1 + GMAX)
    cap = int(np.log(1e-6) / np.log(max(1.0 - p_end, 1e-15))) + 8
    ks = np.arange(0, cap + 1)
    exact = stats.nbinom.pmf(ks, 1.0, p_end)
    exact_tail = float(stats.nbinom.sf(cap, 1.0, p_end))
    inside = (z >= 0) & (z <= cap)
    emp = np.bincount(z[inside].astype(np.int64), minlength=cap + 1).astype(np.float64) / z.size
    window, coarsened, upper = ok.tv_parts(exact, exact_tail, emp, float(np.mean(~inside)))
    ref = stats.nbinom.rvs(1.0, p_end, size=z.size, random_state=int(seed) + 9)
    wd = float(np.mean(np.abs(np.sort(z) - np.sort(ref.astype(np.float64)))))
    return {
        "prior": "exp10",
        "T": int(t_steps),
        "h": h,
        "gamma_max": GMAX,
        "schedule": "constant",
        "kernel": kernel,
        "version": version,
        "output": "count",
        "state_source": "monte_carlo",
        "n_samples": int(n),
        "sampling_seed": int(seed),
        "cap": int(cap),
        "tv_window": window,
        "tv_coarsened": coarsened,
        "tv_upper": upper,
        "exact_tail": exact_tail,
        "lost_mass": float(np.mean(~inside)),
        "approx_mass": float(np.mean(inside)),
        "wd_window": wd,
        "fallback_mass": fb_count / max(int(n) * int(t_steps), 1),
        "invalid_ideal_mass": 0.0,
        "aborted": False,
        "binned_tv_data_window": None,
        "binned_tv_data_coarsened": None,
        "data_overflow_gen": None,
        "data_overflow_prior": None,
        "runtime_sec": time.perf_counter() - t0,
        "bound_source": "analytic_endpoint_mc_samples",
    }


def one_gamma(t_steps, kernel, version, bounds):
    t0 = time.perf_counter()
    out = dp_gamma(t_steps, GMAX, 0.1, kernel, version)
    p_end = 0.1 / (0.1 + GMAX)
    ks = np.arange(out["cap"] + 1)
    exact = stats.nbinom.pmf(ks, 1.0, p_end)
    exact_tail = float(stats.nbinom.sf(out["cap"], 1.0, p_end))
    window, coarsened, upper = ok.tv_parts(exact, exact_tail, out["p"], out["lost"])
    return {
        "prior": "exp10",
        "T": int(t_steps),
        "h": out["h"],
        "gamma_max": GMAX,
        "schedule": "constant",
        "kernel": kernel,
        "version": version,
        "output": "count",
        "state_source": "dp_from_zero",
        "cap": int(out["cap"]),
        "tv_window": window,
        "tv_coarsened": coarsened,
        "tv_upper": upper,
        "exact_tail": exact_tail,
        "lost_mass": out["lost"],
        "approx_mass": float(out["p"].sum()),
        "wd_window": ok.wd_window(out["p"], exact),
        "fallback_mass": out["fallback_mass"],
        "invalid_ideal_mass": out["invalid_ideal_mass"],
        "aborted": out["aborted"],
        "binned_tv_data_window": None,
        "binned_tv_data_coarsened": None,
        "data_overflow_gen": None,
        "data_overflow_prior": None,
        "runtime_sec": time.perf_counter() - t0,
        **(bounds or {}),
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_plot(rows, path):
    priors = []
    for row in rows:
        if row["prior"] not in priors:
            priors.append(row["prior"])
    n = len(priors)
    cols = 3
    rows_n = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.4 * rows_n), squeeze=False)
    colors = {"poisson": "#ff7f0e", "nb": "#2ca02c", "twopois": "#d62728", "exact": "black"}
    for ax, prior in zip(axes.ravel(), priors):
        for version, ls in (("ideal", "-"), ("stabilized", "--")):
            for kernel in ("poisson", "nb", "twopois", "exact"):
                pts = [
                    row
                    for row in rows
                    if row["prior"] == prior and row["kernel"] == kernel and row["version"] == version and row["tv_upper"] is not None and not row["aborted"]
                ]
                pts = sorted(pts, key=lambda r: r["T"])
                if not pts:
                    continue
                ax.loglog([r["T"] for r in pts], [max(r["tv_upper"], 1e-16) for r in pts], ls=ls, color=colors[kernel], label=f"{kernel} {version}")
        ax.set_title(prior)
        ax.set_xlabel("T")
        ax.set_ylabel("count TV upper")
        ax.grid(True, which="both", alpha=0.3)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def versions_for(kernel):
    if kernel == "exact":
        return ("ideal",)
    return ("ideal", "stabilized")


def main():
    t0 = time.perf_counter()
    ok.self_check()
    g_tv = gamma_check()
    print(f"gamma control tv {g_tv}", flush=True)
    dest = ROOT / "test_exp" / "results" / "e2_constant_gap"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    finite = [
        ("three_low", np.array([0.01, 0.5, 1.0]), np.ones(3) / 3.0),
        ("three_wide", np.array([1.0, 50.0, 100.0]), np.ones(3) / 3.0),
    ]
    for name in ("nb", "poismix2", "poissmix3"):
        atoms, weights = truncated_count_prior(name)
        finite.append((name, atoms, weights))
    for name, atoms, weights in finite:
        for t_steps in ok.T_FULL:
            bounds = None
            if atoms.size <= 3:
                bounds = ok.exact_marginal_bounds(atoms, weights, t_steps, GMAX)
                bounds["bound_source"] = "exact_marginal"
            for kernel in KERNELS:
                for version in versions_for(kernel):
                    print(f"{name} T={t_steps} {kernel} {version}", flush=True)
                    if atoms.size > 3:
                        row = mc_finite(name, atoms, weights, t_steps, kernel, version)
                    else:
                        row = one_finite(name, atoms, weights, t_steps, kernel, version, bounds)
                    rows.append(row)
                    write_csv(dest / "rows.csv", rows)
                    print(
                        f"  tv_upper={row['tv_upper']} wd={row['wd_window']} abort={row['aborted']} sec={row['runtime_sec']:.2f}",
                        flush=True,
                    )
    for t_steps in ok.T_FULL:
        for kernel in KERNELS:
            for version in versions_for(kernel):
                print(f"exp10 T={t_steps} {kernel} {version}", flush=True)
                row = mc_gamma(t_steps, kernel, version)
                rows.append(row)
                write_csv(dest / "rows.csv", rows)
                print(
                    f"  tv_upper={row['tv_upper']} wd={row['wd_window']} abort={row['aborted']} sec={row['runtime_sec']:.2f}",
                    flush=True,
                )
    save_plot(rows, dest / "tv_vs_T.png")
    payload = {
        "experiment_id": "e2_constant_gap",
        "git_commit": git_commit(),
        "gamma_max": GMAX,
        "schedule": "gamma_i=i*Gamma/T",
        "T": list(ok.T_FULL),
        "moment_definitions": {
            "v": "m2-m1^2",
            "delta3": "third central moment",
            "delta4": "fourth central moment",
        },
        "bound_note": "Path-TV upper bounds under the exact marginal. They are not the endpoint TV slope. Compound priors with more than three atoms do not store those sums.",
        "n_rows": len(rows),
        "runtime_sec": time.perf_counter() - t0,
    }
    (dest / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "out": str(dest)}), flush=True)


if __name__ == "__main__":
    main()
