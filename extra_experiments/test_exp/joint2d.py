import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import oracle_kernels as ok


PRIORS = (
    ("correlated", np.array([[0.2, 0.2], [0.8, 0.8]], dtype=np.float64), np.array([0.5, 0.5])),
    ("anticorrelated", np.array([[0.2, 0.8], [0.8, 0.2]], dtype=np.float64), np.array([0.5, 0.5])),
)
HS = (1.0, 0.1, 0.01)


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def posterior(za, zb, gamma, atoms, weights):
    logw = np.log(weights)
    if float(gamma) <= 0.0:
        loglik = np.zeros(atoms.shape[0]) if za == 0 and zb == 0 else np.full(atoms.shape[0], -np.inf)
    else:
        loglik = (
            -float(gamma) * atoms[:, 0]
            + za * np.log(float(gamma) * atoms[:, 0])
            - ok.gammaln(za + 1.0)
            - float(gamma) * atoms[:, 1]
            + zb * np.log(float(gamma) * atoms[:, 1])
            - ok.gammaln(zb + 1.0)
        )
    return ok.softmax_rows((loglik + logw).reshape(1, -1)).reshape(-1)


def pois_pmf(rate, kmax):
    pmf, _ = ok.pois_batch(np.array([rate]), kmax)
    return pmf.reshape(-1)


def joint_from_atoms(post, atoms, h, kmax):
    k = int(kmax) + 1
    law = np.zeros((k, k), dtype=np.float64)
    for weight, atom in zip(post, atoms):
        a = pois_pmf(float(h) * float(atom[0]), kmax)
        b = pois_pmf(float(h) * float(atom[1]), kmax)
        law += float(weight) * np.outer(a, b)
    return law


def marginal_moments(post, atoms):
    out = []
    for coord in (0, 1):
        x = atoms[:, coord]
        moms = [(post * x ** j).sum() for j in (1, 2, 3)]
        out.append(moms)
    return out


def product_law(post, atoms, h, kmax, version):
    moms = marginal_moments(post, atoms)
    mats = []
    flags = []
    for m in moms:
        pmf, tail, flag = ok.kernel_pmf_scalar("twopois", version, m[0], m[1], m[2], h, kmax)
        if pmf is None:
            return None, flag
        if pmf.size < kmax + 1:
            padded = np.zeros(kmax + 1)
            padded[: pmf.size] = pmf
            pmf = padded
        mats.append(pmf[: kmax + 1])
        flags.append(flag)
    return np.outer(mats[0], mats[1]), flags


def states_for(gamma):
    if gamma <= 0.0:
        return [(0, 0)]
    mid = int(round(gamma * 0.5))
    return [(0, 0), (mid, mid), (0, mid), (mid, 0)]


def tv_joint(p, q):
    gap = np.abs(p - q).sum()
    return 0.5 * float(gap)


def main():
    t0 = time.perf_counter()
    rows = []
    for name, atoms, weights in PRIORS:
        for gamma in (0.0, 0.1, 1.0, 10.0):
            for za, zb in states_for(gamma):
                post = posterior(za, zb, gamma, atoms, weights)
                cov_x = float(
                    np.sum(post * atoms[:, 0] * atoms[:, 1])
                    - np.sum(post * atoms[:, 0]) * np.sum(post * atoms[:, 1])
                )
                for h in HS:
                    mean_k = h * float(np.max(atoms))
                    kmax = ok.kmax_of(mean_k, mean_k)
                    exact = joint_from_atoms(post, atoms, h, kmax)
                    shared = exact
                    indep, flags = product_law(post, atoms, h, kmax, "ideal")
                    indep_s, flags_s = product_law(post, atoms, h, kmax, "stabilized")
                    ka = np.arange(kmax + 1)
                    ex_a = exact.sum(axis=1)
                    ex_b = exact.sum(axis=0)
                    cov_k = float(np.sum(exact * np.outer(ka, ka)) - np.sum(ex_a * ka) * np.sum(ex_b * ka))
                    row = {
                        "prior": name,
                        "za": za,
                        "zb": zb,
                        "gamma": gamma,
                        "h": h,
                        "kmax": kmax,
                        "cov_x": cov_x,
                        "cov_k": cov_k,
                        "cov_k_formula": (h ** 2) * cov_x,
                        "tv_joint_vs_shared": 0.0,
                        "tv_independent_ideal": None if indep is None else tv_joint(exact, indep),
                        "tv_independent_stabilized": None if indep_s is None else tv_joint(exact, indep_s),
                        "ideal_invalid": indep is None,
                        "mass_exact": float(exact.sum()),
                        "mass_shared": float(shared.sum()),
                    }
                    rows.append(row)
                    print(name, gamma, za, zb, h, "tv_ind", row["tv_independent_ideal"], flush=True)
    dest = ROOT / "test_exp" / "results" / "e7_joint2d"
    dest.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with (dest / "rows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "experiment_id": "e7_joint2d",
        "git_commit": git_commit(),
        "note": "Shared two-atom kernel is the exact joint. Independent TwoPois uses each coordinate's marginal moments. cov_k_formula is h^2 Cov(Xa,Xb|Z).",
        "n_rows": len(rows),
        "runtime_sec": time.perf_counter() - t0,
    }
    (dest / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "out": str(dest)}), flush=True)


if __name__ == "__main__":
    main()
