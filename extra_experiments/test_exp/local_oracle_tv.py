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


PRIORS = (
    {
        "name": "exp10",
        "kind": "gamma",
        "rate0": 0.1,
        "scale": 10.0,
        "note": "Exp(scale=10). Posterior Gamma(z+1, rate=gamma+0.1). Ideal NB is the exact kernel.",
    },
    {
        "name": "two_atom",
        "kind": "finite",
        "atoms": (0.2, 0.8),
        "weights": (0.5, 0.5),
        "note": "Equal two-atom prior. Ideal TwoPois is the exact kernel.",
    },
    {
        "name": "three_low",
        "kind": "finite",
        "atoms": (0.01, 0.5, 1.0),
        "weights": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        "note": "Bounded three-atom prior used by the endpoint DP.",
    },
    {
        "name": "three_wide",
        "kind": "finite",
        "atoms": (1.0, 50.0, 100.0),
        "weights": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        "note": "Wide three-atom pressure test. Not the poissmix3 dataset.",
    },
)
KERNELS = ("poisson", "nb", "twopois")
VERSIONS = ("ideal", "stabilized")


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def expected_zero(prior, kernel, version):
    if version != "ideal":
        return False
    if prior == "exp10" and kernel == "nb":
        return True
    if prior == "two_atom" and kernel == "twopois":
        return True
    return False


def num(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return int(bool(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return ""
        return float(v)
    return v


def one_row(prior, z, gamma, h, kernel, version):
    post, atoms, moms = ok.moments_at(prior, z, gamma)
    got, flags, kmax = ok.local_compare(
        prior["kind"],
        post,
        atoms,
        z,
        gamma,
        h,
        prior.get("rate0", 0.1),
        moms,
        kernel,
        version,
    )
    meff = None if flags.get("moments") is None else [float(v) for v in flags["moments"]]
    row = {
        "prior": prior["name"],
        "z": int(z),
        "gamma": float(gamma),
        "h": float(h),
        "kernel": kernel,
        "version": version,
        "expected_structural_zero": expected_zero(prior["name"], kernel, version),
        "kmax": int(kmax),
        "m1": moms[0],
        "m2": moms[1],
        "m3": moms[2],
        "m4": moms[3],
        "fallback": bool(flags.get("fallback")),
        "weight_clamped": bool(flags.get("weight_clamped")),
        "negative_atom": bool(flags.get("negative_atom")),
        "negative_variance": bool(flags.get("negative_variance")),
        "w_raw": flags.get("w_raw"),
        "w": flags.get("w"),
        "x1": flags.get("x1"),
        "x2": flags.get("x2"),
        "invalid_ideal": got is None,
    }
    if meff is not None:
        for j in range(4):
            row[f"m{j+1}_eff"] = meff[j]
            if j < 3:
                row[f"delta_m{j+1}"] = meff[j] - moms[j]
    else:
        for j in range(4):
            row[f"m{j+1}_eff"] = None
            if j < 3:
                row[f"delta_m{j+1}"] = None
    if got is None:
        row.update(
            {
                "tv_window": None,
                "tv_coarsened": None,
                "tv_upper": None,
                "exact_tail": None,
                "approx_tail": None,
            }
        )
    else:
        row.update(got)
    return row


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
            writer.writerow({k: num(row.get(k)) for k in keys})


def save_plots(rows, dest):
    priors = []
    for row in rows:
        if row["prior"] not in priors:
            priors.append(row["prior"])
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), sharex=True)
    colors = {"poisson": "#ff7f0e", "nb": "#2ca02c", "twopois": "#d62728"}
    for ax, prior in zip(axes.ravel(), priors):
        for version, ls in (("ideal", "-"), ("stabilized", "--")):
            for kernel in KERNELS:
                xs = []
                ys = []
                for h in ok.H_GRID:
                    vals = [
                        row["tv_upper"]
                        for row in rows
                        if row["prior"] == prior
                        and row["kernel"] == kernel
                        and row["version"] == version
                        and row["h"] == h
                        and row["tv_upper"] is not None
                    ]
                    if not vals:
                        continue
                    xs.append(h)
                    ys.append(max(float(np.median(vals)), 1e-16))
                if xs:
                    ax.loglog(xs, ys, ls=ls, color=colors[kernel], label=f"{kernel} {version}")
        ax.set_title(prior)
        ax.set_xlabel("h")
        ax.set_ylabel("median local TV upper")
        ax.grid(True, which="both", alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(dest, dpi=140)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    ok.self_check()
    rows = []
    failures = []
    for prior in PRIORS:
        states = ok.states_for_prior(prior)
        print(f"prior {prior['name']} states {len(states)}", flush=True)
        for z, gamma in states:
            for h in ok.H_GRID:
                for kernel in KERNELS:
                    for version in VERSIONS:
                        row = one_row(prior, z, gamma, h, kernel, version)
                        rows.append(row)
                        if row["expected_structural_zero"] and (
                            row["tv_upper"] is None or row["tv_upper"] > 1e-6
                        ):
                            failures.append(row)
        print(f"  done {prior['name']} rows {len(rows)}", flush=True)
    dest = ROOT / "test_exp" / "results" / "e1_local_tv"
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "rows.csv", rows)
    save_plots(rows, dest / "tv_vs_h.png")
    payload = {
        "experiment_id": "e1_local_oracle_tv",
        "git_commit": git_commit(),
        "gamma_max_reference": 100.0,
        "h_grid": list(ok.H_GRID),
        "quantiles": list(ok.QUANTILES),
        "state_source": "exact_marginal_quantiles_plus_origin",
        "tv_definition": "tv_window is 0.5*L1 on 0..kmax without renormalizing. tv_upper adds 0.5*(exact_tail+approx_tail). tv_coarsened puts the two tails in one overflow bin.",
        "stabilized": "sample.py clamps: TwoPois w in [1e-4,1-1e-4] and fallback to Pois(h m1) if thin or x1<0. NB r in [1e-4,1e6], scale in [1e-6,1e3], rate in [1e-6,1e6].",
        "priors": [{k: v for k, v in prior.items() if k != "weights" or True} for prior in PRIORS],
        "n_rows": len(rows),
        "n_control_failures": len(failures),
        "runtime_sec": time.perf_counter() - t0,
    }
    (dest / "summary.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(json.dumps({"rows": len(rows), "control_failures": len(failures), "out": str(dest)}), flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} structural-zero controls failed")


if __name__ == "__main__":
    main()
