import csv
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

import oracle_kernels as ok
from sample import make_gammas, nb_gap, posterior_moments, predict_x, two_pois_gap
from sample_tests import load_model

OUT = ROOT / "test_exp" / "results" / "followup"
CKPTS = {
    "gamma_ltj": ROOT / "experiments/focus1d/gamma_ltj/p0_root_mkl_m23/best.pt",
    "poissmix3": ROOT / "experiments/focus1d/poissmix3/p0_root_mkl_m23/best.pt",
}
TS = (100, 500, 2000)
GMAX = 100.0


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def atoms_of(dataset):
    if dataset == "gamma_ltj":
        return None, None
    ks = np.arange(0, 180)
    p = (stats.poisson.pmf(ks, 1) + stats.poisson.pmf(ks, 50) + stats.poisson.pmf(ks, 100)) / 3.0
    p = np.clip(p, 0.0, None)
    keep = p > 1e-16
    atoms = ks[keep].astype(np.float64)
    w = p[keep]
    w = w / w.sum()
    return atoms, np.log(w)


def oracle_at(dataset, z, gamma, atoms, log_w, order=4):
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    if dataset == "gamma_ltj":
        raw = ok.gamma_posterior_moments(z, gamma, rate0=0.1, order=order)
        return [np.asarray(v, dtype=np.float64) for v in raw]
    post = ok.finite_posterior(z, gamma, atoms, log_w)
    return ok.raw_moments_from_posterior(post, atoms, order=order)


def as_np(t):
    return t.detach().cpu().numpy().reshape(-1).astype(np.float64)


def kernel_parts(source, m1, m2, m3):
    if source == "poisson":
        moms = ok.point_moments(np.maximum(m1, 0.0))
        return moms, np.zeros(np.shape(m1), dtype=bool)
    if source in ("nb_id", "nb_head"):
        nb = ok.nb_params(m1, m2, clamp=True)
        fb = np.asarray(nb["fallback"], dtype=bool)
        moms = []
        for j in range(4):
            moms.append(np.zeros(np.shape(m1), dtype=np.float64))
        if np.any(~fb):
            got = ok.gamma_mix_moments(nb["r"][~fb], nb["rate"][~fb])
            for j in range(4):
                moms[j][~fb] = got[j]
        if np.any(fb):
            base = ok.point_moments(np.maximum(m1[fb], 0.0))
            for j in range(4):
                moms[j][fb] = base[j]
        return moms, fb
    tp = ok.two_point(m1, m2, m3, clamp=True)
    thin = np.asarray(tp["thin"], dtype=bool)
    fb = np.asarray(tp["fallback"], dtype=bool) | thin
    moms = []
    for j in range(4):
        moms.append(np.zeros(np.shape(m1), dtype=np.float64))
    ok_row = ~fb
    if np.any(ok_row):
        got = ok.mix_power_moments(np.asarray(tp["w"])[ok_row], np.maximum(np.asarray(tp["x1"])[ok_row], 0.0), np.maximum(np.asarray(tp["x2"])[ok_row], 0.0))
        for j in range(4):
            moms[j][ok_row] = got[j]
    if np.any(fb):
        base = ok.point_moments(np.maximum(m1[fb], 0.0))
        for j in range(4):
            moms[j][fb] = base[j]
    return moms, fb


def heads_at(model, args, z, gamma):
    zt = torch.as_tensor(z, dtype=torch.float32).reshape(-1, 1)
    moms = posterior_moments(model, zt, float(gamma), args, order=3)
    shift = predict_x(model, zt + 1.0, float(gamma), args)
    raw = [as_np(m) for m in moms]
    return raw, as_np(shift)


def bound_check():
    rows = []
    rng = np.random.default_rng(1)
    worst = 0.0
    violated = 0
    for _ in range(40):
        n_atom = int(rng.integers(1, 4))
        atoms = np.sort(rng.uniform(0.0, 2.0, size=n_atom))
        w = rng.random(n_atom)
        w = w / w.sum()
        h = float(rng.choice([0.05, 0.2, 1.0]))
        m1 = float(np.dot(w, atoms))
        var = float(np.dot(w, (atoms - m1) ** 2))
        mhat = m1 + float(rng.normal(0.0, 0.05))
        kmax = ok.kmax_of(h * max(m1, mhat, 0.0), h * max(m1, mhat, 0.0) + (h ** 2) * var, limit=4000)
        q, qt = ok.mixture_poisson(w, h * atoms, kmax)
        ref, rt = ok.pois_batch(np.array([max(h * mhat, 0.0)]), kmax)
        _window, _low, upper = ok.tv_parts(q, qt, ref.reshape(-1), float(rt[0]))
        bound = h * abs(m1 - mhat) + (h ** 2) * var
        gap = float(upper - bound)
        worst = max(worst, gap)
        if gap > 1e-6:
            violated += 1
        rows.append({"tv_upper": upper, "bound": bound, "gap": gap, "h": h})
    return {"n": len(rows), "n_violations": violated, "worst_gap": worst}


def sample_source(model, args, dataset, steps, source, n, seed, atoms, log_w):
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    device = torch.device("cpu")
    gammas = make_gammas("uniform", int(steps), 0.0, GMAX, device, power=1.0)
    hs = gammas[1:] - gammas[:-1]
    left = int(n)
    counts = []
    fb_count = 0
    seen = 0
    a1_gap = 0.0
    t0 = time.perf_counter()
    while left > 0:
        b = min(4096, left)
        z = torch.zeros(b, 1)
        for i in range(hs.numel()):
            g = float(gammas[i].item())
            h = float(hs[i].item())
            raw, shift = heads_at(model, args, z.numpy(), g)
            if source == "poisson":
                draw = torch.poisson((h * torch.as_tensor(raw[0])).clamp_min(0))
                _moms, fb = kernel_parts("poisson", raw[0], raw[0] ** 2, raw[0] ** 3)
            elif source == "nb_id":
                m2 = raw[0] * shift
                v = np.maximum(m2 - raw[0] ** 2, 0.0)
                draw = nb_gap(torch.as_tensor(raw[0], dtype=torch.float32), torch.as_tensor(v, dtype=torch.float32), h).reshape(-1)
                _moms, fb = kernel_parts("nb_id", raw[0], m2, raw[2])
            elif source == "nb_head":
                v = np.maximum(raw[1] - raw[0] ** 2, 0.0)
                draw = nb_gap(torch.as_tensor(raw[0], dtype=torch.float32), torch.as_tensor(v, dtype=torch.float32), h).reshape(-1)
                moms, fb = kernel_parts("nb_head", raw[0], raw[1], raw[2])
                a1_gap += float(np.mean(np.abs(moms[0] - raw[0])))
            else:
                draw = two_pois_gap(
                    torch.as_tensor(raw[0], dtype=torch.float32),
                    torch.as_tensor(raw[1], dtype=torch.float32),
                    torch.as_tensor(raw[2], dtype=torch.float32),
                    h,
                ).reshape(-1)
                _moms, fb = kernel_parts("twopois", raw[0], raw[1], raw[2])
            z = z + draw.reshape(-1, 1).float()
            fb_count += int(np.sum(fb))
            seen += int(fb.size)
        counts.append(np.rint(z.numpy().reshape(-1)).astype(np.int64))
        left -= b
    counts = np.concatenate(counts)
    if dataset == "gamma_ltj":
        p_end = 0.1 / (0.1 + GMAX)
        ref = stats.nbinom.rvs(1.0, p_end, size=counts.size, random_state=rng)
        cap = int(np.log(1e-6) / np.log(max(1.0 - p_end, 1e-15))) + 8
        ks = np.arange(0, cap + 1)
        exact = stats.nbinom.pmf(ks, 1.0, p_end)
        exact_tail = float(stats.nbinom.sf(cap, 1.0, p_end))
    else:
        w = np.exp(log_w)
        x = rng.choice(atoms, size=counts.size, p=w)
        ref = rng.poisson(GMAX * x)
        cap = int(GMAX * np.max(atoms) + 20.0 * np.sqrt(GMAX * np.max(atoms)) + 50)
        exact, exact_tail = ok.finite_endpoint_pmf(atoms, w, GMAX, cap)
    inside = (counts >= 0) & (counts <= cap)
    emp = np.bincount(counts[inside], minlength=cap + 1).astype(np.float64) / counts.size
    window, lower, upper = ok.tv_parts(exact, exact_tail, emp, float(np.mean(~inside)))
    wd = float(np.mean(np.abs(np.sort(counts.astype(np.float64)) - np.sort(ref.astype(np.float64)))))
    return {
        "dataset": dataset,
        "moment_source": source,
        "T": int(steps),
        "schedule": "constant",
        "gamma_max": GMAX,
        "N": int(n),
        "seed": int(seed),
        "tv_window": window,
        "tv_lower": lower,
        "tv_upper": upper,
        "exact_tail": exact_tail,
        "sample_tail": float(np.mean(~inside)),
        "wd_mc": wd,
        "fallback_rate": fb_count / max(seen, 1),
        "mean_abs_a1_minus_head": a1_gap / max(hs.numel(), 1),
        "runtime_sec": time.perf_counter() - t0,
        "ckpt": str(CKPTS[dataset]),
    }


def diag_pass(model, args, dataset, steps, atoms, log_w, n_state=64):
    rng = np.random.default_rng(steps + (0 if dataset == "gamma_ltj" else 9))
    device = torch.device("cpu")
    gammas = make_gammas("uniform", int(steps), 0.0, GMAX, device, power=1.0)
    hs = (gammas[1:] - gammas[:-1]).detach().cpu().numpy()
    stride = 1 if steps <= 100 else max(1, steps // 100)
    budgets = {k: np.zeros(4) for k in ("poisson", "nb_id", "nb_head", "twopois")}
    t1 = {k: 0.0 for k in ("nb_id", "nb_head", "twopois")}
    local_rows = []
    eff_rows = []
    indexes = list(range(0, hs.size, stride))
    for i in indexes:
        gamma = float(gammas[i].item())
        h = float(hs[i])
        if dataset == "gamma_ltj":
            x = rng.exponential(10.0, size=n_state)
        else:
            x = rng.choice(atoms, size=n_state, p=np.exp(log_w))
        z = np.zeros(n_state, dtype=np.int64) if gamma <= 0 else rng.poisson(gamma * np.maximum(x, 0.0))
        raw, shift = heads_at(model, args, z, gamma)
        star = oracle_at(dataset, z, gamma, atoms, log_w, order=4)
        m2_id = raw[0] * shift
        packs = {
            "poisson": (raw[0], raw[0] ** 2, raw[0] ** 3),
            "nb_id": (raw[0], m2_id, raw[2]),
            "nb_head": (raw[0], raw[1], raw[2]),
            "twopois": (raw[0], raw[1], raw[2]),
        }
        for name, (m1, m2, m3) in packs.items():
            moms, fb = kernel_parts(name, m1, m2, m3)
            eps = [np.abs(star[r] - moms[r]) for r in range(3)]
            m4 = star[3]
            a4 = moms[3]
            budgets[name] += np.array(
                [
                    h * float(np.mean(eps[0])),
                    (h ** 2) * float(np.mean(eps[1])),
                    (2.0 / 3.0) * (h ** 3) * float(np.mean(eps[2])),
                    (1.0 / 3.0) * (h ** 4) * float(np.mean(m4 + a4)),
                ]
            )
            if name != "poisson":
                var = np.maximum(moms[1] - moms[0] ** 2, 0.0)
                t1[name] += h * float(np.mean(np.abs(moms[0] - raw[0]))) + (h ** 2) * float(np.mean(var))
            if i % max(stride, 1) == 0 and z.size >= 4:
                for s in range(min(4, z.size)):
                    eff_rows.append(
                        {
                            "dataset": dataset,
                            "T": int(steps),
                            "gamma": gamma,
                            "h": h,
                            "z": int(z[s]),
                            "source": name,
                            "state_source": "exact_forward",
                            "raw_m1": float(raw[0][s]),
                            "raw_m2": float(raw[1][s]),
                            "a1": float(moms[0][s]),
                            "a2": float(moms[1][s]),
                            "a3": float(moms[2][s]),
                            "a4": float(moms[3][s]),
                            "fallback": bool(fb[s]),
                        }
                    )
        if len(local_rows) < 240:
                prior = {"kind": "gamma", "rate0": 0.1} if dataset == "gamma_ltj" else {"kind": "finite", "atoms": atoms, "weights": np.exp(log_w)}
                for s in range(min(2, z.size)):
                    exact_m = [float(star[r][s]) for r in range(4)]
                    for name, (m1, m2, m3) in packs.items():
                        moms, fb = kernel_parts(name, np.array([m1[s]]), np.array([m2[s]]), np.array([m3[s]]))
                        rate = h * max(exact_m[0], float(m1[s]), 0.0)
                        var = rate + (h ** 2) * max(float(m2[s]) - float(m1[s]) ** 2, 0.0)
                        kmax = ok.kmax_of(rate, var)
                        kind = "poisson" if name == "poisson" else ("nb" if name.startswith("nb") else "twopois")
                        approx, approx_tail, _flags = ok.kernel_pmf_scalar(
                            kind, "stabilized", float(m1[s]), float(m2[s]), float(m3[s]), h, kmax
                        )
                        post = None
                        if dataset != "gamma_ltj":
                            post = ok.finite_posterior([z[s]], gamma, atoms, log_w).reshape(-1)
                        exact, exact_tail = ok.scalar_exact_pmf(
                            prior["kind"], post, atoms, int(z[s]), gamma, h, 0.1, kmax
                        )
                        if approx is None:
                            tv_u = None
                            kl = None
                            kl_status = "invalid_kernel"
                        else:
                            n = max(exact.size, approx.size)
                            def fit(pmf, tail):
                                out = np.zeros(n, dtype=np.float64)
                                m = min(n, pmf.size)
                                out[:m] = pmf[:m]
                                extra = float(pmf[m:].sum()) if pmf.size > m else 0.0
                                return out, float(np.max(tail)) + extra
                            exact_a, exact_t = fit(exact, exact_tail)
                            approx_a, approx_t = fit(approx, approx_tail)
                            _w, _lower, upper = ok.tv_parts(exact_a, exact_t, approx_a, approx_t)
                            tv_u = upper
                            if np.any((exact_a > 1e-12) & (approx_a <= 0)):
                                kl = None
                                kl_status = "infinite"
                            else:
                                mask = exact_a > 0
                                kl = float(np.sum(exact_a[mask] * np.log(exact_a[mask] / np.maximum(approx_a[mask], 1e-300))))
                                kl_status = "window_only"
                        local_rows.append(
                            {
                                "dataset": dataset,
                                "T": int(steps),
                                "gamma": gamma,
                                "h": h,
                                "z": int(z[s]),
                                "source": name,
                                "state_source": "exact_forward",
                                "tv_upper": tv_u,
                                "local_kl": kl,
                                "kl_status": kl_status,
                                "eps1": abs(exact_m[0] - float(moms[0][0])),
                                "eps2": abs(exact_m[1] - float(moms[1][0])),
                                "eps3": abs(exact_m[2] - float(moms[2][0])),
                                "fallback": bool(np.reshape(fb, -1)[0]),
                            }
                        )
    scale = len(indexes) / max(hs.size, 1)
    budget_rows = []
    for name, acc in budgets.items():
        total = float(acc.sum() / scale)
        budget_rows.append(
            {
                "dataset": dataset,
                "T": int(steps),
                "schedule": "constant",
                "source": name,
                "expectation": "exact_forward_mc",
                "h_eps1": float(acc[0] / scale),
                "h2_eps2": float(acc[1] / scale),
                "h3_eps3": float(acc[2] / scale),
                "h4_m4": float(acc[3] / scale),
                "sum_bound": total,
                "informative": total < 1.0,
                "t1_gap_to_poisson": None if name == "poisson" else float(t1[name] / scale),
            }
        )
    return budget_rows, local_rows, eff_rows


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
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
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    check = bound_check()
    (OUT / "t1_inequality_check.json").write_text(json.dumps({"git_commit": commit, **check}, indent=2) + "\n")
    print("bound", check, flush=True)
    count_rows = []
    budget_rows = []
    local_rows = []
    eff_rows = []
    manifest = []
    for dataset, ckpt in CKPTS.items():
        model, args = load_model(ckpt, torch.device("cpu"))
        model.eval()
        atoms, log_w = atoms_of(dataset)
        for steps in TS:
            got_b, got_l, got_e = diag_pass(model, args, dataset, steps, atoms, log_w)
            budget_rows.extend(got_b)
            local_rows.extend(got_l)
            eff_rows.extend(got_e)
            print(dataset, "diag", steps, flush=True)
            for source in ("poisson", "nb_id", "nb_head", "twopois"):
                row = sample_source(model, args, dataset, steps, source, 4000, 0, atoms, log_w)
                row["git_commit"] = commit
                count_rows.append(row)
                manifest.append(
                    {
                        "git_commit": commit,
                        "dataset": dataset,
                        "ckpt": str(ckpt),
                        "moment_source": source,
                        "kernel": source,
                        "schedule": "constant",
                        "gamma_max": GMAX,
                        "T": steps,
                        "N": 4000,
                        "sampling_seed": 0,
                        "training_seed": 0,
                        "dtype": "float32_model_float64_oracle",
                        "output": "count",
                    }
                )
                print(dataset, source, steps, row["tv_upper"], row["wd_mc"], flush=True)
                write_csv(OUT / "count_tv.csv", count_rows)
        del model
    write_csv(OUT / "trajectory_budget.csv", budget_rows)
    write_csv(OUT / "local_error_profile.csv", local_rows)
    write_csv(OUT / "effective_moments.csv", eff_rows)
    write_csv(OUT / "run_manifest.csv", manifest)
    (OUT / "summary.json").write_text(
        json.dumps({"git_commit": commit, "bound_check": check, "n_count": len(count_rows), "n_budget": len(budget_rows)}, indent=2)
        + "\n"
    )
    print("done", len(count_rows), flush=True)


if __name__ == "__main__":
    main()
