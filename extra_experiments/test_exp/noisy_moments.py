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
    {"name": "exp10", "kind": "gamma", "rate0": 0.1},
    {"name": "two_atom", "kind": "finite", "atoms": (0.2, 0.8), "weights": (0.5, 0.5)},
    {"name": "three_low", "kind": "finite", "atoms": (0.01, 0.5, 1.0), "weights": (1.0 / 3.0,) * 3},
)


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def project_positive(m1, m2, m3):
    m1 = max(float(m1), 0.0)
    m2 = max(float(m2), m1 * m1)
    if m1 > 1e-12:
        m3 = max(float(m3), (m2 * m2) / m1)
    else:
        m3 = 0.0
    return m1, m2, m3


def project_unit(m1, m2, m3):
    m1 = min(max(float(m1), 0.0), 1.0)
    if m1 <= 1e-12:
        return 0.0, 0.0, 0.0
    if m1 >= 1.0 - 1e-12:
        return 1.0, 1.0, 1.0
    lo2 = m1 * m1
    m2 = min(max(float(m2), lo2), m1)
    lower = (m2 * m2) / m1
    upper = m2 - (m1 - m2) ** 2 / (1.0 - m1)
    if upper < lower:
        upper = lower
    m3 = min(max(float(m3), lower), upper)
    return m1, m2, m3


def tv_of(prior, z, gamma, h, m1, m2, m3, kernel, version):
    post, atoms, _moms = ok.moments_at(prior, z, gamma)
    mean_k = h * m1
    var_k = mean_k + (h ** 2) * max(m2 - m1 * m1, 0.0)
    kmax = ok.kmax_of(mean_k, var_k)

    def exact_b(k):
        return ok.scalar_exact_pmf(prior["kind"], post, atoms, z, gamma, h, prior.get("rate0", 0.1), k)

    exact, exact_tail = exact_b(kmax)
    approx, approx_tail, flags = ok.kernel_pmf_scalar(kernel, version, m1, m2, m3, h, kmax)
    if approx is None:
        return None, flags, kmax
    window, _c, upper = ok.tv_parts(exact, float(exact_tail), approx, float(np.max(approx_tail)))
    return upper, flags, kmax


def shrink_choice(m1, m2, m3):
    tp = ok.two_point(m1, m2, m3, clamp=False)
    if not bool(np.asarray(tp["fallback"]).reshape(-1)[0]) and not bool(np.asarray(tp["thin"]).reshape(-1)[0]):
        return "twopois", m1, m2, m3
    nb = ok.nb_params(m1, m2, clamp=False)
    if not bool(np.asarray(nb["fallback"]).reshape(-1)[0]):
        return "nb", m1, m2, m3
    return "poisson", m1, m2, m3


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    rows = []
    levels = (0.0, 0.01, 0.05, 0.10)
    for prior in PRIORS:
        states = ok.states_for_prior(prior)
        if len(states) > 8:
            states = states[:8]
        for z, gamma in states:
            _p, _a, moms = ok.moments_at(prior, z, gamma)
            m1, m2, m3 = moms[:3]
            for level in levels:
                shock = 0.0 if level == 0.0 else float(rng.normal())
                bias = 0.0 if level == 0.0 else float(rng.normal())
                variants = {
                    "clean" if level == 0.0 else f"corr_{level}": (
                        m1 * (1.0 + level * shock),
                        m2 * (1.0 + level * shock),
                        m3 * (1.0 + level * shock),
                    ),
                }
                if level > 0.0:
                    variants[f"bias_m3_{level}"] = (m1, m2, m3 * (1.0 + level * bias))
                for noise_name, (a, b, c) in variants.items():
                    constructions = {
                        "raw_stabilized": (a, b, c, "stabilized"),
                        "project_positive": (*project_positive(a, b, c), "ideal"),
                        "project_unit": (*project_unit(a, b, c), "ideal"),
                    }
                    family, s1, s2, s3 = shrink_choice(*project_positive(a, b, c))
                    constructions["shrink"] = (s1, s2, s3, "ideal" if family != "poisson" else "ideal")
                    for name, (u1, u2, u3, version) in constructions.items():
                        kernel = family if name == "shrink" else "twopois"
                        if name == "shrink" and family == "poisson":
                            kernel = "poisson"
                        elif name == "shrink" and family == "nb":
                            kernel = "nb"
                        dist = abs(u1 - a) + abs(u2 - b) + abs(u3 - c)
                        for h in (1.0, 0.1, 0.01, 0.001):
                            upper, flags, kmax = tv_of(prior, z, gamma, h, u1, u2, u3, kernel, version)
                            rows.append(
                                {
                                    "prior": prior["name"],
                                    "z": int(z),
                                    "gamma": float(gamma),
                                    "h": h,
                                    "noise": noise_name,
                                    "construction": name,
                                    "kernel": kernel,
                                    "version": version,
                                    "projection_l1": dist,
                                    "tv_upper": upper,
                                    "fallback": None if flags is None else bool(flags.get("fallback")),
                                    "negative_atom": None if flags is None else bool(flags.get("negative_atom")),
                                    "invalid": upper is None,
                                    "kmax": kmax,
                                    "x1": None if flags is None else flags.get("x1"),
                                    "x2": None if flags is None else flags.get("x2"),
                                }
                            )
        print(prior["name"], "rows", len(rows), flush=True)
    dest = ROOT / "test_exp" / "results" / "e6_noisy"
    dest.mkdir(parents=True, exist_ok=True)
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with (dest / "rows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "experiment_id": "e6_noisy_moments",
        "git_commit": git_commit(),
        "note": "Artificial correlated noise and a bias on m3. raw_stabilized is the current clamp/fallback. project_positive enforces m2>=m1^2 and m3>=m2^2/m1. project_unit enforces the [0,1] moment bounds. shrink drops TwoPois to NB or Poisson when the unclamped two-point is invalid.",
        "n_rows": len(rows),
        "runtime_sec": time.perf_counter() - t0,
    }
    (dest / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "out": str(dest)}), flush=True)


if __name__ == "__main__":
    main()
