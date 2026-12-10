"""Same-mean scalar second-head protocol from the 2026-12-08 finite-step note.

This is a new diagnostic network. It is not the CIFAR or MPDM backbone.
Outputs go to a new directory and do not overwrite oracle rows or checkpoints.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from scipy.special import gammaln, logsumexp, xlogy

ROOT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments")
RUN = ROOT / "runs/audited_v1/finite_step_scalar_v1"
GAMMA_MAX = 16.0
GMIN = 1.6e-5
MEAN_UPDATES = 50_000
HEAD_UPDATES = 25_000
BATCH = 256
LR = 1e-4
EVAL_PATHS = 20_000


def targets():
    return [
        {"name": "three_low", "atoms": [0.01, 0.5, 1.0], "weights": [1 / 3, 1 / 3, 1 / 3]},
        {"name": "uniform20", "atoms": np.linspace(0.05, 1.95, 20).tolist(), "weights": [0.05] * 20},
        {"name": "two_atom", "atoms": [0.2, 0.8], "weights": [0.5, 0.5]},
    ]


def moments_of(spec):
    atoms = np.asarray(spec["atoms"], dtype=np.float64)
    weights = np.asarray(spec["weights"], dtype=np.float64)
    mean = float(weights @ atoms)
    second = float(weights @ atoms**2)
    fourth = float(weights @ atoms**4)
    return mean, second - mean**2, second, fourth, float(atoms.max())


class ScalarNet(torch.nn.Module):
    def __init__(self, upper, mean, variance):
        super().__init__()
        self.upper = float(upper)
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(2, 128),
            torch.nn.SiLU(),
            torch.nn.Linear(128, 128),
            torch.nn.SiLU(),
            torch.nn.Linear(128, 128),
            torch.nn.SiLU(),
        )
        self.head1 = torch.nn.Linear(128, 1)
        self.head2 = torch.nn.Linear(128, 1)
        torch.nn.init.zeros_(self.head1.weight)
        torch.nn.init.zeros_(self.head2.weight)
        mean_ratio = min(max(mean / self.upper, 1e-6), 1 - 1e-6)
        span = mean * (self.upper - mean)
        var_ratio = 0.5 if span <= 0 else min(max(variance / span, 1e-6), 1 - 1e-6)
        self.head1.bias.data.fill_(math.log(mean_ratio / (1 - mean_ratio)))
        self.head2.bias.data.fill_(math.log(var_ratio / (1 - var_ratio)))

    def forward(self, z, gamma):
        g = gamma.clamp_min(GMIN)
        raw = torch.stack((z / g, g.log()), dim=-1)
        hidden = self.trunk(raw)
        return self.head1(hidden).squeeze(-1), self.head2(hidden).squeeze(-1)

    def decode(self, z, gamma):
        raw1, raw2 = self.forward(z, gamma)
        mean = self.upper * torch.sigmoid(raw1)
        variance = mean * (self.upper - mean) * torch.sigmoid(raw2)
        return mean, variance, raw1, raw2


def parameter_counts(model):
    trunk = sum(p.numel() for p in model.trunk.parameters())
    head = sum(p.numel() for p in model.head1.parameters())
    return {"backbone": trunk, "one_head": head, "mean_only": trunk + head, "two_head": trunk + 2 * head}


def sample_batch(spec, n, generator):
    atoms = torch.as_tensor(spec["atoms"], dtype=torch.float32)
    weights = torch.as_tensor(spec["weights"], dtype=torch.float32)
    weights = weights / weights.sum()
    choice = torch.multinomial(weights, n, replacement=True, generator=generator)
    clean = atoms[choice]
    unit = torch.rand(n, generator=generator)
    gamma = GAMMA_MAX * unit.square().clamp_min(1e-6)
    count = torch.poisson(gamma * clean, generator=generator)
    return clean, count, gamma


def fixed_bank(spec, n, seed):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    clean, count, gamma = sample_batch(spec, n, generator)
    return {"x": clean, "z": count, "gamma": gamma}


def ema_update(ema, model, decay=0.999):
    with torch.no_grad():
        for dest, src in zip(ema.parameters(), model.parameters()):
            if src.requires_grad:
                dest.mul_(decay).add_(src, alpha=1 - decay)
            else:
                dest.copy_(src)


def mse(pred, target, denom):
    return (pred - target).square().mean() / denom


@torch.no_grad()
def score_mean(model, bank, denom):
    mean, _, _, _ = model.decode(bank["z"], bank["gamma"])
    return float(mse(mean, bank["x"], denom))


@torch.no_grad()
def score_m2(model, bank, denom):
    mean, variance, _, _ = model.decode(bank["z"], bank["gamma"])
    return float(mse(mean.square() + variance, bank["x"].square(), denom))


def train_mean(model, spec, updates, seed, denom, bank):
    ema = ScalarNet(model.upper, 1.0, 0.0)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    generator = torch.Generator()
    generator.manual_seed(10_000 + int(seed))
    best = None
    best_state = None
    for step in range(1, updates + 1):
        clean, count, gamma = sample_batch(spec, BATCH, generator)
        mean, _, _, _ = model.decode(count, gamma)
        loss = mse(mean, clean, denom)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite mean loss at update {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema_update(ema, model)
        if step % 1000 == 0 or step == updates:
            value = score_mean(ema, bank, denom)
            if best is None or value < best:
                best = value
                best_state = {key: value.detach().clone() for key, value in ema.state_dict().items()}
    last_raw = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None or not math.isfinite(best):
        raise RuntimeError("mean training produced no finite selected checkpoint")
    model.load_state_dict(best_state)
    return best, last_raw


def train_variance(model, spec, seed, denom, bank):
    for parameter in list(model.trunk.parameters()) + list(model.head1.parameters()):
        parameter.requires_grad_(False)
    ema = ScalarNet(model.upper, 1.0, 0.0)
    ema.load_state_dict(model.state_dict())
    for parameter in list(ema.trunk.parameters()) + list(ema.head1.parameters()):
        parameter.requires_grad_(False)
    opt = torch.optim.Adam(model.head2.parameters(), lr=LR)
    generator = torch.Generator()
    generator.manual_seed(20_000 + int(seed))
    best = None
    best_state = None
    for step in range(1, HEAD_UPDATES + 1):
        clean, count, gamma = sample_batch(spec, BATCH, generator)
        mean, variance, _, _ = model.decode(count, gamma)
        loss = mse(mean.square() + variance, clean.square(), denom)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite variance loss at update {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema_update(ema, model)
        if step % 1000 == 0 or step == HEAD_UPDATES:
            value = score_m2(ema, bank, denom)
            if best is None or value < best:
                best = value
                best_state = {key: value.detach().clone() for key, value in ema.state_dict().items()}
    last_raw = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None or not math.isfinite(best):
        raise RuntimeError("variance training produced no finite selected checkpoint")
    model.load_state_dict(best_state)
    return best, last_raw


def posterior_moments(z, gamma, atoms, weights):
    z = np.asarray(z, dtype=np.int64)
    atoms = np.asarray(atoms, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    log_w = np.log(weights)[None, :] + xlogy(z[:, None], atoms[None, :]) - gamma * atoms[None, :]
    log_w -= logsumexp(log_w, axis=1, keepdims=True)
    mix = np.exp(log_w)
    mean = mix @ atoms
    second = mix @ (atoms ** 2)
    variance = np.maximum(second - mean ** 2, 0.0)
    return mean, variance, second


def nb_logpmf(k, h, mean, variance):
    k = np.asarray(k, dtype=np.int64)
    mean = np.maximum(np.asarray(mean, dtype=np.float64), 1e-12)
    variance = np.maximum(np.asarray(variance, dtype=np.float64), 0.0)
    inv_shape = variance / mean**2
    scale = h * variance / mean
    ratio = np.ones_like(scale)
    np.divide(np.log1p(scale), scale, out=ratio, where=scale > 0)
    result = -h * mean * ratio + xlogy(k, h * mean) - k * np.log1p(scale) - gammaln(k + 1)
    kmax = int(np.max(k, initial=0))
    if kmax <= 1:
        return result
    width = max(kmax - 1, 1)
    chunk = max(1, min(len(k), 2_000_000 // width))
    for start in range(0, len(k), chunk):
        sl = slice(start, start + chunk)
        local = k[sl]
        local_max = int(local.max())
        if local_max <= 1:
            continue
        ell = np.arange(1, local_max, dtype=np.float64)
        terms = np.log1p(ell[:, None] * inv_shape[sl][None, :])
        terms *= ell[:, None] < local[None, :]
        result[sl] += terms.sum(axis=0)
    return result


def positive_part(log_ratio):
    log_ratio = np.asarray(log_ratio, dtype=np.float64)
    if not np.all(np.isfinite(log_ratio) | np.isneginf(log_ratio)):
        raise FloatingPointError("nonfinite learned likelihood")
    out = np.zeros_like(log_ratio)
    mask = log_ratio < 0
    out[mask] = -np.expm1(log_ratio[mask])
    return out


@torch.no_grad()
def predict_np(model, z, gamma):
    mean, variance, raw1, raw2 = model.decode(
        torch.as_tensor(z, dtype=torch.float32),
        torch.as_tensor(gamma, dtype=torch.float32),
    )
    return mean.numpy(), variance.numpy(), raw1.numpy(), raw2.numpy()


def constant_cv(model, bank):
    with torch.no_grad():
        mean, _, _, _ = model.decode(bank["z"], bank["gamma"])
    mean = mean.numpy()
    target = bank["x"].numpy() ** 2
    numerator = float(np.mean((target - mean**2) * mean**2))
    denominator = float(np.mean(mean**4))
    return 0.0 if denominator <= 0 else max(0.0, numerator / denominator)


def path_grid(steps, schedule):
    unit = np.arange(steps + 1, dtype=np.float64) / steps
    gamma = GAMMA_MAX * (unit if schedule == "constant" else unit ** 2)
    return gamma[:-1], np.diff(gamma)


def evaluate_budget(model, spec, seed, schedule, steps, lam, role):
    """Exact-path likelihood-ratio TV. Paths are deterministic in (target, seed, schedule, steps)."""
    rng = np.random.default_rng(900_000 + int(seed) + 100 * steps + (0 if schedule == "constant" else 1))
    atoms = np.asarray(spec["atoms"], dtype=np.float64)
    weights = np.asarray(spec["weights"], dtype=np.float64)
    weights = weights / weights.sum()
    latent = atoms[rng.choice(len(atoms), size=EVAL_PATHS, p=weights)]
    marginal_variance = float(np.sum(weights * (atoms - np.sum(weights * atoms)) ** 2))
    z = np.zeros(EVAL_PATHS, dtype=np.int64)
    gammas, gaps = path_grid(steps, schedule)
    names = ("shared",) if role == "extra_mean" else ("shared", "learned", "oracle_variance", "constant_cv", "shifted")
    logs = {name: np.zeros(EVAL_PATHS) for name in names}
    log_p = np.zeros(EVAL_PATHS)
    mean_abs = 0.0
    m2_abs = 0.0
    saturated = 0
    projections = 0
    shifted_queries = 0
    for gamma, gap in zip(gammas, gaps):
        k = rng.poisson(gap * latent)
        learned_mean, learned_var, raw1, raw2 = predict_np(model, z, np.full(EVAL_PATHS, gamma))
        if not np.all(np.isfinite(learned_mean) & np.isfinite(learned_var) & np.isfinite(raw1) & np.isfinite(raw2)):
            raise FloatingPointError("nonfinite learned moment")
        if np.any(learned_mean <= 0) or np.any(learned_var < 0):
            raise FloatingPointError("illegal learned moment")
        saturated += int(((np.abs(raw1) > 8) | (np.abs(raw2) > 8)).sum())
        post_mean, post_var, post_second = posterior_moments(z, gamma, atoms, weights)
        mean_abs += float(np.mean(np.abs(learned_mean - post_mean)))
        m2_abs += float(np.mean(np.abs(learned_mean ** 2 + learned_var - post_second)))
        log_w = np.log(weights)[None, :] + xlogy(z[:, None], atoms[None, :]) - gamma * atoms[None, :]
        log_w -= logsumexp(log_w, axis=1, keepdims=True)
        exact = logsumexp(
            log_w - gap * atoms[None, :] + xlogy(k[:, None], gap * atoms[None, :]) - gammaln(k[:, None] + 1),
            axis=1,
        )
        logs["shared"] += -gap * learned_mean + xlogy(k, gap * learned_mean) - gammaln(k + 1)
        if role != "extra_mean":
            if gamma > 0:
                shift_mean, _, _, _ = predict_np(model, z + 1, np.full(EVAL_PATHS, gamma))
                raw_shift = learned_mean * shift_mean
                projections += int(np.sum(raw_shift < learned_mean ** 2))
                shifted_queries += EVAL_PATHS
                shifted_var = np.maximum(raw_shift - learned_mean ** 2, 0.0)
            else:
                shifted_var = np.full(EVAL_PATHS, marginal_variance)
            logs["learned"] += nb_logpmf(k, gap, learned_mean, learned_var)
            logs["oracle_variance"] += nb_logpmf(k, gap, learned_mean, post_var)
            logs["constant_cv"] += nb_logpmf(k, gap, learned_mean, lam * learned_mean ** 2)
            logs["shifted"] += nb_logpmf(k, gap, learned_mean, shifted_var)
        if not np.all(np.isfinite(exact)):
            raise FloatingPointError("nonfinite exact path likelihood")
        log_p += exact
        z += k
    base = positive_part(logs["shared"] - log_p)
    rows = []
    visits = EVAL_PATHS * steps
    for name, log_q in logs.items():
        statistic = positive_part(log_q - log_p)
        gain = base - statistic
        rows.append({
            "role": role,
            "row": name,
            "path_tv": float(statistic.mean()),
            "gain_vs_shared_poisson": float(gain.mean()),
            "paired_difference_std": float(gain.std(ddof=1)),
            "forwards_per_step": 1 + (shifted_queries / visits if name == "shifted" else 0),
            "forwards_per_path": steps + (shifted_queries // EVAL_PATHS if name == "shifted" else 0),
            "shifted_projection_fraction": (projections / shifted_queries) if name == "shifted" and shifted_queries else 0.0,
            "gamma0_shifted_protocol": "marginal prior variance; adjacent-count identity is not queried at gamma=0",
            "constant_cv_lambda": lam,
            "exact_state_mean_mae": mean_abs / steps,
            "exact_state_m2_mae": None if role == "extra_mean" else m2_abs / steps,
            "sigmoid_saturation_fraction": saturated / visits,
            "n": EVAL_PATHS,
            "steps": steps,
            "schedule": schedule,
            "terminal_exposure": GAMMA_MAX,
            "actual_nfe_note": "shifted counts a second mean query; other rows use one forward per state",
        })
    return rows


def gamma0_anchor(model):
    with torch.no_grad():
        mean, variance, _, _ = model.decode(torch.zeros(1024), torch.zeros(1024))
    return {
        "row": "gamma0_anchor_prediction",
        "mean": float(mean.mean()),
        "variance": float(variance.mean()),
        "note": "network output at gamma=0 using the gmin input; not replaced by the exact prior mean",
    }


def learned_rollout_error(model, spec, seed):
    rng = np.random.default_rng(910_000 + int(seed))
    atoms = np.asarray(spec["atoms"], dtype=np.float64)
    weights = np.asarray(spec["weights"], dtype=np.float64)
    weights = weights / weights.sum()
    n = 1024
    latent = atoms[rng.choice(len(atoms), size=n, p=weights)]
    z = np.zeros(n, dtype=np.int64)
    gammas, gaps = path_grid(16, "quadratic")
    mean_abs = 0.0
    m2_abs = 0.0
    for gamma, gap in zip(gammas, gaps):
        learned_mean, learned_var, _, _ = predict_np(model, z, np.full(n, gamma))
        post_mean, _, post_second = posterior_moments(z, gamma, atoms, weights)
        mean_abs += float(np.mean(np.abs(learned_mean - post_mean)))
        m2_abs += float(np.mean(np.abs(learned_mean ** 2 + learned_var - post_second)))
        k = rng.poisson(gap * np.maximum(learned_mean, 0.0))
        if not np.all(np.isfinite(k)):
            raise RuntimeError("nonfinite learned rollout increment")
        z += k
    return {
        "row": "learned_rollout_state_error",
        "schedule": "quadratic",
        "steps": 16,
        "n": n,
        "mean_mae": mean_abs / 16,
        "m2_mae": m2_abs / 16,
        "note": "states visited by the learned Poisson kernel, scored against the exact posterior",
    }


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def run_target(spec, seed, outdir):
    mean, variance, second, fourth, upper = moments_of(spec)
    bank = fixed_bank(spec, 8192, 50_000 + seed)
    model = ScalarNet(upper, mean, variance)
    counts = parameter_counts(model)
    if counts["mean_only"] != 33537 or counts["two_head"] != 33666:
        raise RuntimeError(f"unexpected parameter count {counts}")
    mean_score, mean_last = train_mean(model, spec, MEAN_UPDATES, seed, max(second, 1e-12), bank)
    save_state(outdir / "mean_selected.pt", model.state_dict())
    save_state(outdir / "mean_last_raw.pt", mean_last)
    extra = ScalarNet(upper, mean, variance)
    extra.load_state_dict(model.state_dict())
    for parameter in extra.parameters():
        parameter.requires_grad_(True)
    extra_score, extra_last = train_mean(extra, spec, HEAD_UPDATES, 30_000 + seed, max(second, 1e-12), bank)
    save_state(outdir / "extra_mean_selected.pt", extra.state_dict())
    save_state(outdir / "extra_mean_last_raw.pt", extra_last)
    m2_score, variance_last = train_variance(model, spec, seed, max(fourth, 1e-12), bank)
    save_state(outdir / "variance_selected.pt", model.state_dict())
    save_state(outdir / "variance_last_raw.pt", variance_last)
    lam = constant_cv(model, bank)
    rows = [gamma0_anchor(model), learned_rollout_error(model, spec, seed)]
    for schedule in ("constant", "quadratic"):
        for steps in (4, 8, 16, 32, 64):
            print(f"eval frozen {spec['name']} s{seed} {schedule} T={steps}", flush=True)
            rows.extend(evaluate_budget(model, spec, seed, schedule, steps, lam, "frozen_mean"))
            rows.extend(evaluate_budget(extra, spec, seed, schedule, steps, lam, "extra_mean"))
    return {
        "target": spec["name"],
        "seed": int(seed),
        "parameter_counts": counts,
        "marginal_mean": mean,
        "marginal_variance": variance,
        "selected_mean_mse": mean_score,
        "selected_extra_mean_mse": extra_score,
        "selected_m2_mse": m2_score,
        "constant_cv_lambda_fit_on_validation_bank": lam,
        "rows": rows,
        "note": "frozen_mean rows share one mean. extra_mean continues mean training and is only a cost control; its unused variance head is not evaluated.",
    }


def main():
    import hashlib
    RUN.mkdir(parents=True, exist_ok=True)
    manifest = {
        "targets": targets(),
        "gamma_max": GAMMA_MAX,
        "gmin": GMIN,
        "updates": [MEAN_UPDATES, HEAD_UPDATES],
        "budgets": [4, 8, 16, 32, 64],
        "schedules": ["constant", "quadratic"],
        "eval_paths": EVAL_PATHS,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (RUN / "protocol.json").write_text(json.dumps(manifest) + "\n")
    for spec in targets():
        for seed in range(5):
            outdir = RUN / spec["name"] / f"s{seed}"
            dest = outdir / "result.json"
            if dest.is_file():
                print(f"skip {spec['name']} s{seed}", flush=True)
                continue
            print(f"train {spec['name']} s{seed}", flush=True)
            payload = run_target(spec, seed, outdir)
            dest.write_text(json.dumps(payload) + "\n")
            kept = [row for row in payload["rows"] if row.get("steps") == 16 and row.get("schedule") == "quadratic"]
            print(json.dumps(kept), flush=True)
    write_summary()


def write_summary():
    rows = []
    for path in sorted(RUN.glob("*/*/result.json")):
        payload = json.loads(path.read_text())
        for row in payload["rows"]:
            if "path_tv" not in row:
                continue
            rows.append({
                "target": payload["target"],
                "seed": payload["seed"],
                "role": row["role"],
                "kernel": row["row"],
                "schedule": row["schedule"],
                "steps": row["steps"],
                "path_tv": row["path_tv"],
                "gain_vs_shared_poisson": row["gain_vs_shared_poisson"],
            })
    (RUN / "summary_rows.json").write_text(json.dumps(rows) + "\n")
    print(f"summary_rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
