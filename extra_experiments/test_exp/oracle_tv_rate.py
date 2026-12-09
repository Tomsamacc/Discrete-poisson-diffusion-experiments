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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import oracle_kernels as ok


GMAX = 100.0
T_GRID = (100, 200, 400, 800, 1600, 3200)
KERNELS = ("poisson", "nb", "twopois")
ORDER = {"poisson": 1, "nb": 2, "twopois": 3}
DATASETS = ("gamma_ltj", "nb", "poismix_mod", "poissmix3", "three_low", "three_wide")


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def schedule_gaps(name, steps, gmax):
    i = np.arange(int(steps) + 1, dtype=np.float64)
    u = i / float(steps)
    if name == "constant":
        g = float(gmax) * u
    elif name == "quadratic":
        g = float(gmax) * np.square(u)
    else:
        raise ValueError(name)
    g[0] = 0.0
    g[-1] = float(gmax)
    return np.diff(g), g[:-1]


def check_schedules():
    for name, target in (("constant", 1.0), ("quadratic", 4.0 / 3.0)):
        h, _g = schedule_gaps(name, 800, GMAX)
        got = float(np.sum(np.square(h)) * 800.0) / (GMAX ** 2)
        if abs(got - target) > 0.01:
            raise SystemExit(f"schedule {name} sum h^2 * T / Gamma^2 = {got}, expected {target}")


def discrete_prior(name):
    if name == "nb":
        ks = np.arange(0, 250)
        p = ok.stats.nbinom.pmf(ks, 5, 0.2)
    elif name == "poismix_mod":
        ks = np.arange(0, 140)
        p = 0.5 * ok.stats.poisson.pmf(ks, 5) + 0.5 * ok.stats.poisson.pmf(ks, 50)
    elif name == "poissmix3":
        ks = np.arange(0, 180)
        p = (ok.stats.poisson.pmf(ks, 1) + ok.stats.poisson.pmf(ks, 50) + ok.stats.poisson.pmf(ks, 100)) / 3.0
    else:
        raise ValueError(name)
    p = np.clip(p, 0.0, None)
    keep = p > 1e-16
    atoms = ks[keep].astype(np.float64)
    w = p[keep]
    w = w / w.sum()
    return {"name": name, "kind": "finite", "atoms": atoms, "weights": w}


def priors():
    rows = [
        {"name": "gamma_ltj", "kind": "gamma", "rate0": 0.1},
        discrete_prior("nb"),
        discrete_prior("poismix_mod"),
        discrete_prior("poissmix3"),
        {
            "name": "three_low",
            "kind": "finite",
            "atoms": np.array([0.01, 0.5, 1.0]),
            "weights": np.ones(3) / 3.0,
        },
        {
            "name": "three_wide",
            "kind": "finite",
            "atoms": np.array([1.0, 50.0, 100.0]),
            "weights": np.ones(3) / 3.0,
        },
    ]
    return rows


def finite_states(atoms, weights, gamma, n=512):
    atoms = np.asarray(atoms, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if float(gamma) <= 1e-15:
        return np.array([0.0]), np.array([1.0]), 0.0
    rates = float(gamma) * np.maximum(atoms, 0.0)
    hi = 1
    for rate in rates:
        if rate > 0.0:
            hi = max(hi, int(rate + 10.0 * np.sqrt(rate) + 20.0))
    grid_n = hi + 1 if hi <= 2000 else 2000
    grid = np.unique(np.linspace(0, hi, grid_n).astype(np.int64))
    cdf = np.zeros(grid.size, dtype=np.float64)
    for weight, rate in zip(weights, rates):
        if weight <= 0.0:
            continue
        if rate <= 0.0:
            cdf += float(weight)
        else:
            cdf += float(weight) * ok.stats.poisson.cdf(grid, float(rate))
    cdf = np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))
    total = float(cdf[-1])
    if total <= 0.0:
        return np.array([0.0]), np.array([1.0]), 0.0
    qs = (np.arange(int(n)) + 0.5) / float(n) * total
    pick = np.clip(np.searchsorted(cdf, qs, side="left"), 0, grid.size - 1)
    uniq, counts = np.unique(grid[pick], return_counts=True)
    mass = counts.astype(np.float64) / float(n) * total
    return uniq.astype(np.float64), mass, max(0.0, 1.0 - total)


def gamma_states(gamma, rate0, n=2048):
    if float(gamma) <= 1e-15:
        return np.array([0.0]), np.array([1.0]), 0.0
    p = float(rate0) / (float(rate0) + float(gamma))
    qs = (np.arange(int(n)) + 0.5) / float(n)
    z = ok.stats.nbinom.ppf(qs, 1.0, p)
    z = np.asarray(z, dtype=np.float64)
    z = z[np.isfinite(z)]
    uniq, counts = np.unique(z.astype(np.int64), return_counts=True)
    mass = counts.astype(np.float64) / float(n)
    return uniq.astype(np.float64), mass, 0.0


def row_tv(q1, t1, q2, t2):
    n1 = q1.shape[1]
    n2 = q2.shape[1]
    if n1 == n2:
        gap = np.abs(q1 - q2).sum(axis=1)
    else:
        n = max(n1, n2)
        a = np.zeros((q1.shape[0], n), dtype=np.float64)
        b = np.zeros((q2.shape[0], n), dtype=np.float64)
        a[:, :n1] = q1
        b[:, :n2] = q2
        gap = np.abs(a - b).sum(axis=1)
    window = 0.5 * gap
    upper = window + 0.5 * (np.asarray(t1, dtype=np.float64) + np.asarray(t2, dtype=np.float64))
    return upper


def covered_kmax(mean, var):
    mean = float(max(mean, 0.0))
    std = float(np.sqrt(max(var, 0.0)))
    return int(min(1600, max(40, np.ceil(mean + 10.0 * std + 30.0))))


def jump_kmax(kind, atoms, moms, h, kernel):
    h = float(h)
    m1 = np.maximum(np.asarray(moms[0], dtype=np.float64), 0.0)
    v = np.maximum(moms[1] - np.square(moms[0]), 0.0)
    mean_k = h * m1
    var_k = mean_k + (h * h) * v
    kmax = covered_kmax(float(np.max(mean_k)), float(np.max(var_k)))
    if kind == "finite":
        rates = h * np.maximum(np.asarray(atoms, dtype=np.float64), 0.0)
        kmax = max(kmax, covered_kmax(float(np.max(rates)), float(np.max(rates))))
    if kernel == "twopois":
        tp = ok.two_point(moms[0], moms[1], moms[2], clamp=False)
        x2 = np.nan_to_num(np.asarray(tp["x2"], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        rate = h * np.maximum(x2, 0.0)
        kmax = max(kmax, covered_kmax(float(np.nanmax(rate)), float(np.nanmax(rate))))
    return int(kmax)


def exact_jump(kind, post, atoms, z, gamma, h, rate0, kmax):
    h = float(h)
    if kind == "finite":
        base, btail = ok.pois_batch(h * np.maximum(np.asarray(atoms, dtype=np.float64), 0.0), kmax)
        q = post @ base
        tail = post @ btail
        return q, np.clip(tail, 0.0, None)
    shape = np.asarray(z, dtype=np.float64) + 1.0
    rate = float(gamma) + float(rate0)
    p = rate / (rate + h)
    q, tail = ok.nbinom_batch(shape, np.full(shape.shape, p), kmax)
    return q, tail


def moments_of(kind, z, gamma, atoms, weights, rate0):
    if kind == "finite":
        post = ok.finite_posterior(z, gamma, atoms, np.log(np.asarray(weights, dtype=np.float64)))
        moms = ok.raw_moments_from_posterior(post, atoms, order=4)
        return post, moms
    moms = ok.gamma_posterior_moments(z, gamma, rate0=rate0, order=4)
    return None, moms


def step_states(prior, gamma):
    if prior["kind"] == "finite":
        n = 1024 if np.asarray(prior["atoms"]).size <= 3 else 512
        z, mass, miss = finite_states(prior["atoms"], prior["weights"], gamma, n)
        return z, mass, miss, np.asarray(prior["atoms"], dtype=np.float64), prior["weights"], 0.1
    z, mass, miss = gamma_states(gamma, prior["rate0"])
    return z, mass, miss, None, None, prior["rate0"]


def step_stats(prior, gamma, h):
    z, mass, miss, atoms, weights, rate0 = step_states(prior, gamma)
    post, moms = moments_of(prior["kind"], z, gamma, atoms, weights, rate0)
    v, _central3, _central4 = ok.central_moments(moms[0], moms[1], moms[2], moms[3])
    delta3, delta4 = ok.kernel_residuals(moms[0], moms[1], moms[2], moms[3])
    h = float(h)
    kmax = 20
    for kernel in KERNELS:
        kmax = max(kmax, jump_kmax(prior["kind"], atoms, moms, h, kernel))
    qe, te = exact_jump(prior["kind"], post, atoms, z, gamma, h, rate0, kmax)
    factor = {
        "poisson": (h ** 2) * v,
        "nb": (h ** 3) * np.abs(delta3),
        "twopois": (h ** 4) * np.abs(delta4),
    }
    out = {}
    for kernel in KERNELS:
        qk, tk, fb = ok.kernel_q_batch(kernel, "ideal", moms[0], moms[1], moms[2], h, kmax)
        valid = np.ones(z.shape[0], dtype=bool)
        if kernel == "twopois":
            valid = ~np.asarray(fb, dtype=bool)
        upper = row_tv(qe, te, qk, tk)
        invalid_row = ~valid
        # An undefined ideal atom is not a zero-error transition. TV of one
        # state is at most 1, so the missing rows contribute their probability.
        filled = np.where(valid, upper, 1.0)
        out[kernel] = {
            "tv": float(np.dot(mass, np.where(valid, upper, 0.0))),
            "tv_bound": float(np.dot(mass, filled)),
            "invalid": float(np.dot(mass, invalid_row.astype(np.float64))),
            "budget": float(np.dot(mass, factor[kernel])),
        }
    out["miss"] = miss
    return out


def path_row(prior, steps, schedule):
    hs, gammas = schedule_gaps(schedule, steps, GMAX)
    acc = {k: {"tv": 0.0, "tv_bound": 0.0, "invalid": 0.0, "budget": 0.0} for k in KERNELS}
    miss = 0.0
    t0 = time.perf_counter()
    for h, gamma in zip(hs, gammas):
        got = step_stats(prior, float(gamma), float(h))
        miss += float(got["miss"])
        for kernel in KERNELS:
            for key in ("tv", "tv_bound", "invalid", "budget"):
                acc[kernel][key] += got[kernel][key]
    sec = time.perf_counter() - t0
    rows = []
    for kernel in KERNELS:
        rows.append(
            {
                "dataset": prior["name"],
                "schedule": schedule,
                "T": int(steps),
                "kernel": kernel,
                "order": ORDER[kernel],
                "quantity": "sum_of_one_step_local_tv_bounds",
                "path_tv": acc[kernel]["tv"],
                "sum_one_step_local_tv_valid_only": acc[kernel]["tv"],
                "sum_one_step_tv_bound": acc[kernel]["tv_bound"],
                "bound_capped_at_1": min(1.0, acc[kernel]["tv_bound"]),
                "informative": acc[kernel]["invalid"] == 0.0,
                "budget": acc[kernel]["budget"],
                "scaled": acc[kernel]["tv"] * float(steps) ** ORDER[kernel],
                "invalid_mass": acc[kernel]["invalid"],
                "marginal_miss": miss,
                "runtime_sec": sec,
            }
        )
    return rows


def fit_slope(ts, ys):
    ts = np.asarray(ts, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(ys) & (ys > 1e-14) & (ts >= 400)
    if int(mask.sum()) < 3:
        mask = np.isfinite(ys) & (ys > 1e-14)
    if int(mask.sum()) < 3:
        return None
    x = np.log(ts[mask])
    y = np.log(ys[mask])
    slope, _intercept = np.polyfit(x, y, 1)
    pred = slope * x + y.mean() - slope * x.mean()
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 if ss_tot <= 1e-30 else 1.0 - ss_res / ss_tot
    return {"slope": float(slope), "r2": r2, "n": int(mask.sum()), "t_min": float(ts[mask].min())}


def verdict(slope, invalid, tvs, ts):
    tvs = np.asarray(tvs, dtype=np.float64)
    frac = [float(inv) / float(t) for inv, t in zip(invalid, ts)]
    if frac and max(frac) > 0.05:
        return "uninformative_invalid_mass"
    if np.nanmax(tvs) < 1e-6:
        return "exact"
    if slope is None:
        return "no_fit"
    target = slope["target"]
    if slope["r2"] < 0.9:
        return "curved"
    delta = slope["slope"] - target
    if abs(delta) <= 0.4:
        return "matches"
    if delta < -0.4:
        return "faster"
    return "slower"


def write_csv(path, rows):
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
    datasets = []
    for row in rows:
        if row["dataset"] not in datasets:
            datasets.append(row["dataset"])
    n = len(datasets)
    cols = 3
    nrows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(11.5, 3.4 * nrows), squeeze=False)
    colors = {"poisson": "#ff7f0e", "nb": "#2ca02c", "twopois": "#d62728"}
    for ax, dataset in zip(axes.ravel(), datasets):
        for schedule, ls in (("constant", "-"), ("quadratic", "--")):
            for kernel in KERNELS:
                pts = [
                    row
                    for row in rows
                    if row["dataset"] == dataset and row["schedule"] == schedule and row["kernel"] == kernel
                ]
                pts = sorted(pts, key=lambda r: r["T"])
                pts = [row for row in pts if row.get("informative", True)]
                if not pts:
                    continue
                xs = [r["T"] for r in pts]
                ys = [max(r["sum_one_step_local_tv_valid_only"], 1e-16) for r in pts]
                ax.loglog(xs, ys, ls=ls, color=colors[kernel], marker="o", ms=3.5, label=f"{kernel} {schedule}")
        ax.set_title(dataset)
        ax.set_xlabel("T")
        ax.set_ylabel("sum of one-step local TV bounds")
        ax.grid(True, which="both", alpha=0.3)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def summarize(rows):
    out = []
    datasets = []
    schedules = []
    for row in rows:
        if row["dataset"] not in datasets:
            datasets.append(row["dataset"])
        if row["schedule"] not in schedules:
            schedules.append(row["schedule"])
    for dataset in datasets:
        for schedule in schedules:
            for kernel in KERNELS:
                pts = [
                    row
                    for row in rows
                    if row["dataset"] == dataset and row["schedule"] == schedule and row["kernel"] == kernel
                ]
                pts = sorted(pts, key=lambda r: r["T"])
                if not pts:
                    continue
                usable = [r for r in pts if r.get("informative", r.get("invalid_mass", 0.0) == 0.0)]
                fit = None if len(usable) < 3 else fit_slope([r["T"] for r in usable], [r["sum_one_step_local_tv_valid_only"] for r in usable])
                if fit is not None:
                    fit = dict(fit)
                    fit["target"] = -float(ORDER[kernel])
                label = verdict(
                    fit,
                    [r["invalid_mass"] for r in pts],
                    [r["path_tv"] for r in pts],
                    [r["T"] for r in pts],
                )
                out.append(
                    {
                        "dataset": dataset,
                        "schedule": schedule,
                        "kernel": kernel,
                        "target_slope": -ORDER[kernel],
                        "slope": None if fit is None else fit["slope"],
                        "r2": None if fit is None else fit["r2"],
                        "fit_n": None if fit is None else fit["n"],
                        "verdict": label,
                        "path_tv": {str(r["T"]): r["path_tv"] for r in pts},
                        "scaled": {str(r["T"]): r["scaled"] for r in pts},
                        "budget": {str(r["T"]): r["budget"] for r in pts},
                        "invalid_mass": {str(r["T"]): r["invalid_mass"] for r in pts},
                    }
                )
    return out


def main():
    t0 = time.perf_counter()
    ok.self_check()
    check_schedules()
    names = DATASETS
    tgrid = T_GRID
    if len(sys.argv) > 1:
        names = tuple(sys.argv[1].split(","))
    if len(sys.argv) > 2:
        tgrid = tuple(int(x) for x in sys.argv[2].split(","))
    chosen = [p for p in priors() if p["name"] in names]
    if len(chosen) != len(names):
        raise SystemExit(f"unknown dataset in {names}")
    dest = ROOT / "test_exp" / "results" / "oracle_tv_rate"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for prior in chosen:
        for schedule in ("constant", "quadratic"):
            for steps in tgrid:
                print(f"{prior['name']} {schedule} T={steps}", flush=True)
                got = path_row(prior, steps, schedule)
                rows.extend(got)
                write_csv(dest / "rows.csv", rows)
                for row in got:
                    print(
                        f"  {row['kernel']} path_tv={row['path_tv']:.6g} scaled={row['scaled']:.6g} "
                        f"budget={row['budget']:.6g} invalid={row['invalid_mass']:.3g} sec={row['runtime_sec']:.2f}",
                        flush=True,
                    )
    save_plot(rows, dest / "tv_vs_T.png")
    fitted = summarize(rows)
    payload = {
        "experiment_id": "oracle_tv_rate",
        "git_commit": git_commit(),
        "gamma_max": GMAX,
        "T": list(tgrid),
        "datasets": list(names),
        "quantity": "sum over steps of E[one-step local TV] under the exact forward marginal. This is not the TV of the joint trajectory. path_tv keeps the valid-row sum; invalid ideal two-Poisson rows are excluded from that sum and counted in invalid_mass. sum_one_step_tv_bound charges those rows TV=1. A positive invalid_mass makes the row uninformative as a certificate.",
        "orders": {"poisson": "valid-row local-TV sum ~ 1/T", "nb": "valid-row local-TV sum ~ 1/T^2", "twopois": "valid-row local-TV sum ~ 1/T^3"},
        "budget": "poisson sums h^2 E[v]. nb sums h^3 E[|delta3|]. twopois sums h^4 E[|delta4|]. delta3/delta4 are kernel residuals, not central moments. These are local one-step factors, not a joint-trajectory TV for correlated vectors.",
        "exact_cases": "gamma_ltj with the NB kernel is the exact transition, so its path TV should sit on the numerical floor.",
        "verdicts": fitted,
        "n_rows": len(rows),
        "runtime_sec": time.perf_counter() - t0,
    }
    (dest / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    counts = {}
    for item in fitted:
        counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1
    print(json.dumps({"rows": len(rows), "verdicts": counts, "out": str(dest)}), flush=True)


if __name__ == "__main__":
    main()
