import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import oracle_kernels as ok
from noisy_moments import PRIORS, project_positive, project_unit, shrink_choice, tv_of


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def perturb(m1, m2, m3, kind, factor):
    if kind == "clean":
        return m1, m2, m3
    if kind == "common_factor":
        return m1 * factor, m2 * factor, m3 * factor
    if kind == "intensity_scale":
        return m1 * factor, m2 * factor ** 2, m3 * factor ** 3
    raise ValueError(kind)


def constructions(prior_name, a, b, c):
    family, s1, s2, s3 = shrink_choice(*project_positive(a, b, c))
    shrink_kernel = {"twopois": "twopois", "nb": "nb", "poisson": "poisson"}[family]
    rows = [
        ("raw_stabilized", a, b, c, "twopois", "stabilized", True),
        ("project_positive", *project_positive(a, b, c), "twopois", "ideal", True),
        ("project_unit", *project_unit(a, b, c), "twopois", "ideal", prior_name != "exp10"),
        ("shrink", s1, s2, s3, shrink_kernel, "ideal", True),
    ]
    return rows


def main():
    rng = np.random.default_rng(0)
    levels = (0.01, 0.05, 0.10)
    kinds = ("clean", "common_factor", "intensity_scale")
    hs = (1.0, 0.1, 0.01, 0.001)
    rows = []
    for prior in PRIORS:
        states = ok.states_for_prior(prior)
        for z, gamma in states:
            _p, _a, moms = ok.moments_at(prior, z, gamma)
            m1, m2, m3 = moms[:3]
            for kind in kinds:
                factors = (1.0,) if kind == "clean" else tuple(1.0 + level * float(rng.normal()) for level in levels)
                labels = ("clean",) if kind == "clean" else tuple(f"{kind}_{level}" for level in levels)
                for label, factor in zip(labels, factors):
                    a, b, c = perturb(m1, m2, m3, kind if kind != "clean" else "clean", factor)
                    for name, u1, u2, u3, kernel, version, applicable in constructions(prior["name"], a, b, c):
                        for h in hs:
                            upper, flags, kmax = tv_of(prior, z, gamma, h, u1, u2, u3, kernel, version)
                            rows.append(
                                {
                                    "prior": prior["name"],
                                    "z": int(z),
                                    "gamma": float(gamma),
                                    "h": h,
                                    "noise": label,
                                    "noise_family": kind,
                                    "construction": name,
                                    "applicable": applicable,
                                    "kernel": kernel,
                                    "version": version,
                                    "tv_upper": upper,
                                    "invalid": upper is None,
                                    "fallback": False if flags is None else bool(flags.get("fallback")),
                                    "negative_atom": False if flags is None else bool(flags.get("negative_atom")),
                                    "kmax": kmax,
                                }
                            )
        print(prior["name"], len(rows), flush=True)
    dest = ROOT / "test_exp" / "results" / "e6_protocol"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "rows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    groups = {}
    for row in rows:
        if not row["applicable"]:
            continue
        key = (row["prior"], row["noise"], row["h"])
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        by_name = {}
        for row in group:
            by_name.setdefault(row["construction"], []).append(row)
        common = None
        for name, items in by_name.items():
            ok_ids = {(r["z"], r["gamma"]) for r in items if not r["invalid"]}
            common = ok_ids if common is None else common & ok_ids
        entry = {
            "prior": key[0],
            "noise": key[1],
            "h": key[2],
            "n_states": len(next(iter(by_name.values()))),
            "n_common_valid": 0 if common is None else len(common),
        }
        for name, items in by_name.items():
            invalid = [r for r in items if r["invalid"]]
            paired = [r for r in items if (r["z"], r["gamma"]) in common and r["tv_upper"] is not None]
            vals = [r["tv_upper"] for r in paired]
            entry[name + "_fail"] = len(invalid) / len(items)
            entry[name + "_median_common"] = None if not vals else float(np.median(vals))
        summary.append(entry)
    payload = {
        "experiment_id": "e6_protocol",
        "git_commit": git_commit(),
        "note": "project_unit is not applicable on exp10. common median uses only states where every applicable construction returned a PMF. common_factor multiplies every raw moment by the same c. intensity_scale multiplies the r-th moment by c^r.",
        "n_rows": len(rows),
        "summary": summary,
    }
    (dest / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "summary": len(summary)}), flush=True)


if __name__ == "__main__":
    main()
