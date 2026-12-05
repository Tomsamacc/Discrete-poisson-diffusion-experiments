import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import constant_gap_sweep as gap
import oracle_kernels as ok

GMAX = 100.0
N = 20000
SEEDS = (0, 1, 2)


def tv_bounds(exact, exact_tail, emp, emp_tail):
    window, lower, upper = ok.tv_parts(exact, exact_tail, emp, emp_tail)
    return window, lower, upper


def one_prior(name, atoms, weights, seed):
    rng = np.random.default_rng(int(seed))
    atoms = np.asarray(atoms, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    x = rng.choice(atoms, size=N, p=weights)
    z = rng.poisson(GMAX * x).astype(np.int64)
    cap = int(GMAX * np.max(atoms) + 20.0 * np.sqrt(GMAX * np.max(atoms)) + 50)
    exact, exact_tail = ok.finite_endpoint_pmf(atoms, weights, GMAX, cap)
    inside = (z >= 0) & (z <= cap)
    emp = np.bincount(z[inside], minlength=cap + 1).astype(np.float64) / z.size
    emp_tail = float(np.mean(~inside))
    window, lower, upper = tv_bounds(exact, exact_tail, emp, emp_tail)
    return {
        "prior": name,
        "source": "exact_endpoint_mc",
        "N": N,
        "seed": int(seed),
        "cap": cap,
        "tv_window": window,
        "tv_lower": lower,
        "tv_upper": upper,
        "exact_tail": exact_tail,
        "sample_tail": emp_tail,
    }


def one_exp(seed):
    rng = np.random.default_rng(1000 + int(seed))
    p_end = 0.1 / (0.1 + GMAX)
    z = stats.nbinom.rvs(1.0, p_end, size=N, random_state=rng)
    cap = int(np.log(1e-6) / np.log(max(1.0 - p_end, 1e-15))) + 8
    ks = np.arange(0, cap + 1)
    exact = stats.nbinom.pmf(ks, 1.0, p_end)
    exact_tail = float(stats.nbinom.sf(cap, 1.0, p_end))
    inside = (z >= 0) & (z <= cap)
    emp = np.bincount(z[inside], minlength=cap + 1).astype(np.float64) / N
    emp_tail = float(np.mean(~inside))
    window, lower, upper = tv_bounds(exact, exact_tail, emp, emp_tail)
    return {
        "prior": "exp10",
        "source": "exact_endpoint_mc",
        "N": N,
        "seed": int(seed),
        "cap": cap,
        "tv_window": window,
        "tv_lower": lower,
        "tv_upper": upper,
        "exact_tail": exact_tail,
        "sample_tail": emp_tail,
    }


def manifest(rows):
    versions = {
        "exact": ("ideal",),
        "poisson": ("ideal", "stabilized"),
        "nb": ("ideal", "stabilized"),
        "twopois": ("ideal", "stabilized"),
    }
    done = {(r["prior"], int(float(r["T"])), r["kernel"], r["version"]) for r in rows}
    missing = []
    for prior in gap.E2_PRIORS if hasattr(gap, "E2_PRIORS") else (
        "three_low",
        "three_wide",
        "nb",
        "poismix2",
        "poissmix3",
        "exp10",
    ):
        for t in ok.T_FULL:
            for kernel, vers in versions.items():
                for version in vers:
                    if (prior, t, kernel, version) not in done:
                        missing.append(
                            {"prior": prior, "T": t, "kernel": kernel, "version": version, "status": "missing"}
                        )
    return missing


def main():
    out = ROOT / "test_exp" / "results" / "e2_noise_baseline"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    finite = [
        ("three_low", np.array([0.01, 0.5, 1.0]), np.ones(3) / 3.0),
        ("three_wide", np.array([1.0, 50.0, 100.0]), np.ones(3) / 3.0),
    ]
    for name in ("nb", "poismix2", "poissmix3"):
        atoms, weights = gap.truncated_count_prior(name)
        finite.append((name, atoms, weights))
    for name, atoms, weights in finite:
        for seed in SEEDS:
            row = one_prior(name, atoms, weights, seed)
            rows.append(row)
            print(name, seed, row["tv_lower"], row["tv_upper"], flush=True)
    for seed in SEEDS:
        row = one_exp(seed)
        rows.append(row)
        print("exp10", seed, row["tv_lower"], row["tv_upper"], flush=True)
    with (out / "exact_endpoint_noise.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    e2_path = ROOT / "test_exp" / "results" / "e2_constant_gap" / "rows.csv"
    e2_rows = list(csv.DictReader(e2_path.open())) if e2_path.is_file() else []
    missing = manifest(e2_rows)
    (out / "e2_missing.json").write_text(
        json.dumps({"n_rows_seen": len(e2_rows), "n_missing": len(missing), "missing": missing}, indent=2) + "\n"
    )
    print(json.dumps({"noise_rows": len(rows), "e2_rows": len(e2_rows), "missing": len(missing)}), flush=True)


if __name__ == "__main__":
    main()
