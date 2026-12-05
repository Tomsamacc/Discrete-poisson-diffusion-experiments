import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import linalg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import oracle_kernels as ok


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def quadrature(moments):
    m = np.asarray(moments, dtype=np.float64).reshape(-1)
    for n in (3, 2, 1):
        if m.size < 2 * n:
            continue
        raw0 = np.array([[m[i + j] for j in range(n)] for i in range(n)], dtype=np.float64)
        raw1 = np.array([[m[i + j + 1] for j in range(n)] for i in range(n)], dtype=np.float64)
        sym0 = float(np.max(np.abs(raw0 - raw0.T)))
        sym1 = float(np.max(np.abs(raw1 - raw1.T)))
        h0 = 0.5 * (raw0 + raw0.T)
        h1 = 0.5 * (raw1 + raw1.T)
        evals = np.linalg.eigvalsh(h0)
        scale = max(float(np.max(np.abs(evals))), 1.0)
        if float(np.min(evals)) <= 1e-10 * scale:
            continue
        try:
            chol = np.linalg.cholesky(h0)
        except np.linalg.LinAlgError:
            continue
        solved = linalg.solve_triangular(chol, h1, lower=True)
        jacobi = linalg.solve_triangular(chol, solved.T, lower=True).T
        sym_j = float(np.max(np.abs(jacobi - jacobi.T)))
        jacobi = 0.5 * (jacobi + jacobi.T)
        nodes, basis = np.linalg.eigh(jacobi)
        weights = float(m[0]) * basis[0] ** 2
        if not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(weights)):
            continue
        if float(np.min(nodes)) < -1e-8 or float(np.min(weights)) < -1e-10:
            continue
        nodes = np.maximum(nodes, 0.0)
        weights = np.maximum(weights, 0.0)
        resid = [float(np.sum(weights * nodes ** r) - m[r]) for r in range(min(6, m.size))]
        return {
            "nodes": nodes,
            "weights": weights,
            "n": n,
            "h0_eigs": evals,
            "sym_h0": sym0,
            "sym_h1": sym1,
            "sym_jacobi": sym_j,
            "weight_sum": float(weights.sum()),
            "residual": resid,
        }
    return None


def moments_of(prior, z, gamma, order=5):
    _post, _atoms, moms = ok.moments_at(prior, z, gamma)
    if len(moms) < order:
        if prior["kind"] == "gamma":
            raw = ok.gamma_posterior_moments([z], gamma, rate0=prior["rate0"], order=order)
            moms = [float(v[0]) for v in raw]
        else:
            atoms = np.asarray(prior["atoms"], dtype=np.float64)
            log_w = np.log(np.asarray(prior["weights"], dtype=np.float64))
            post = ok.finite_posterior([z], gamma, atoms, log_w)
            raw = ok.raw_moments_from_posterior(post, atoms, order=order)
            moms = [float(v[0]) for v in raw]
    return [1.0] + [float(v) for v in moms[:order]]


def kernel_tv(prior, z, gamma, h, nodes, weights):
    post, atoms, moms = ok.moments_at(prior, z, gamma)
    mean_k = h * float(moms[0])
    var_k = mean_k + (h ** 2) * max(float(moms[1] - moms[0] ** 2), 0.0)
    kmax = ok.kmax_of(mean_k, var_k)

    def exact_builder(k):
        return ok.scalar_exact_pmf(prior["kind"], post, atoms, z, gamma, h, prior.get("rate0", 0.1), k)

    exact, exact_tail = exact_builder(kmax)
    approx, approx_tail = ok.mixture_poisson(weights, h * np.asarray(nodes, dtype=np.float64), kmax)
    guard = 0
    while max(float(exact_tail), float(approx_tail)) > 1e-12 and kmax < 8000 and guard < 5:
        kmax = min(8000, max(kmax + 20, int(kmax * 1.5)))
        exact, exact_tail = exact_builder(kmax)
        approx, approx_tail = ok.mixture_poisson(weights, h * np.asarray(nodes, dtype=np.float64), kmax)
        guard += 1
    window, coarsened, upper = ok.tv_parts(exact, float(exact_tail), approx, float(approx_tail))
    return window, coarsened, upper, kmax


def standard_tv(prior, z, gamma, h, kernel, version):
    post, atoms, moms = ok.moments_at(prior, z, gamma)
    got, _flags, _k = ok.local_compare(
        prior["kind"], post, atoms, z, gamma, h, prior.get("rate0", 0.1), moms, kernel, version
    )
    if got is None:
        return None
    return got["tv_upper"]


def controls():
    cases = (
        ("C1", {"name": "point", "kind": "finite", "atoms": (0.4,), "weights": (1.0,)}, 1, ((0, 0.0, True), (3, 2.0, True))),
        ("C2", {"name": "two_atom", "kind": "finite", "atoms": (0.2, 0.8), "weights": (0.5, 0.5)}, 2, ((0, 0.0, True), (1, 1.0, True))),
        ("C3", {"name": "three_low", "kind": "finite", "atoms": (0.01, 0.5, 1.0), "weights": (1.0 / 3.0,) * 3}, 3, ((0, 0.0, True), (2, 1.0, True), (30, 2.0, False))),
        ("C4", {"name": "exp10", "kind": "gamma", "rate0": 0.1}, None, ((0, 0.0, False), (2, 1.0, False))),
    )
    rows = []
    failed = []
    for label, prior, expect_n, states in cases:
        for z, gamma, require_n in states:
            moments = moments_of(prior, z, gamma, order=5)
            found = quadrature(moments)
            resid = None if found is None else found["residual"]
            max_resid = None if resid is None else max(abs(v) for v in resid)
            tv = None
            moment_scale = max(1.0, max(abs(v) for v in moments))
            if found is None or (max_resid is not None and max_resid > 1e-8 * moment_scale):
                failed.append((label, z, gamma, None if found is None else found["n"], max_resid, None))
            elif prior["kind"] == "finite":
                _window, _c, upper, _k = kernel_tv(prior, z, gamma, 0.1, found["nodes"], found["weights"])
                tv = upper
                bad_n = require_n and expect_n is not None and found["n"] != expect_n
                if bad_n or tv > 1e-6:
                    failed.append((label, z, gamma, found["n"], max_resid, tv))
            rows.append(
                {
                    "control": label,
                    "z": z,
                    "gamma": gamma,
                    "nodes": None if found is None else found["n"],
                    "expected_nodes": expect_n,
                    "weight_sum": None if found is None else found["weight_sum"],
                    "max_abs_residual": max_resid,
                    "tv_upper_h0.1": tv,
                    "node_values": None if found is None else " ".join(f"{v:.8g}" for v in found["nodes"]),
                    "weight_values": None if found is None else " ".join(f"{v:.8g}" for v in found["weights"]),
                    "h0_eigs": None if found is None else " ".join(f"{v:.3e}" for v in found["h0_eigs"]),
                    "sym_jacobi": None if found is None else found["sym_jacobi"],
                }
            )
            print(label, z, gamma, rows[-1]["nodes"], rows[-1]["max_abs_residual"], tv, flush=True)
    return rows, failed


def main():
    t0 = time.perf_counter()
    control_rows, failed = controls()
    control_dir = ROOT / "test_exp" / "results" / "e8_quadrature_control"
    control_dir.mkdir(parents=True, exist_ok=True)
    with (control_dir / "controls.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(control_rows[0]))
        writer.writeheader()
        writer.writerows(control_rows)
    if failed:
        (control_dir / "summary.json").write_text(json.dumps({"passed": False, "failed": failed}, default=str, indent=2) + "\n")
        raise SystemExit(f"quadrature controls failed {failed}")
    (control_dir / "summary.json").write_text(json.dumps({"passed": True, "n": len(control_rows)}, indent=2) + "\n")
    three = {
        "name": "three_low",
        "kind": "finite",
        "atoms": (0.01, 0.5, 1.0),
        "weights": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    }
    priors = (
        three,
        {"name": "exp10", "kind": "gamma", "rate0": 0.1},
        {"name": "two_atom", "kind": "finite", "atoms": (0.2, 0.8), "weights": (0.5, 0.5)},
    )
    rows = []
    rng = np.random.default_rng(0)
    for prior in priors:
        for z, gamma in ok.states_for_prior(prior)[:8]:
            base = moments_of(prior, z, gamma, order=5)
            for noise_name, scale in (("clean", 0.0), ("rel_0.01", 0.01), ("rel_0.05", 0.05), ("rel_0.10", 0.10)):
                moments = list(base)
                if scale > 0.0:
                    shock = float(rng.normal())
                    for j in range(1, len(moments)):
                        moments[j] = moments[j] * (1.0 + scale * shock)
                found = quadrature(moments)
                for h in (1.0, 0.1, 0.01, 0.001):
                    row = {
                        "prior": prior["name"],
                        "z": int(z),
                        "gamma": float(gamma),
                        "h": h,
                        "noise": noise_name,
                        "nodes": None if found is None else int(found["n"]),
                        "infeasible": found is None,
                        "max_abs_residual": None if found is None else max(abs(v) for v in found["residual"]),
                        "weight_sum": None if found is None else found["weight_sum"],
                    }
                    if found is not None:
                        window, coarsened, upper, kmax = kernel_tv(prior, z, gamma, h, found["nodes"], found["weights"])
                        row.update(
                            {
                                "tv_window": window,
                                "tv_coarsened": coarsened,
                                "tv_upper": upper,
                                "kmax": kmax,
                                "node_values": " ".join(f"{v:.6g}" for v in found["nodes"]),
                                "weight_values": " ".join(f"{v:.6g}" for v in found["weights"]),
                            }
                        )
                    for kernel in ("poisson", "nb", "twopois"):
                        row[f"tv_{kernel}"] = standard_tv(prior, z, gamma, h, kernel, "ideal")
                    rows.append(row)
            print(prior["name"], z, gamma, "rows", len(rows), flush=True)
    dest = ROOT / "test_exp" / "results" / "e8_three_node_v2"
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
    clean = [r for r in rows if r["noise"] == "clean" and r["prior"] == "three_low" and not r["infeasible"]]
    payload = {
        "experiment_id": "e8_three_node",
        "git_commit": git_commit(),
        "note": "Gauss quadrature via Cholesky of H0 and the symmetric Jacobi matrix. Weights are m0 times the squared first row of the Euclidean eigenvectors. The previous generalized-eigenvector weights are kept in e8_three_node and are not used. Low-rank H0 drops the node count. Noise multiplies m1..m5 by one shared factor.",
        "n_rows": len(rows),
        "three_low_clean_max_tv": None if not clean else max(r["tv_upper"] for r in clean),
        "runtime_sec": time.perf_counter() - t0,
    }
    (dest / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "max_clean": payload["three_low_clean_max_tv"]}), flush=True)


if __name__ == "__main__":
    main()
