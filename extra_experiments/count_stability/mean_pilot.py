"""20 Newsgroups seed-0 mean pilot.

Config 1 and config 2 share the backbone, signal scale, exposure, data, and prior.
Config 3 runs only after one of those means stays finite on its own T=100 rollout.
The existing runaway checkpoint is not used as initialization.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse

from bench.kernels import prepare, sample
from bench.train_count_matrix import exposure, gene_scale
from count_stability.log_scores import score_from_logs
from count_stability.moment_maps import feasible_log_moment_map
ROOT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments")
DATA = Path("/home/tomsama/scratch/itdpdm/datasets/processed_later/20newsgroups/x_train.npz")
OUT = ROOT / "runs/audited_v1/count_mean_pilot/20newsgroups/s0"


class CountMLP(torch.nn.Module):
    def __init__(self, dim, width, out_dim):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim + 1, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, out_dim),
        )

    def raw(self, z, t):
        return self.net(torch.cat([z, t.reshape(-1, 1)], dim=1))


def inv_softplus(value):
    value = np.asarray(value, dtype=np.float64)
    out = np.empty_like(value)
    small = value < 1e-6
    out[small] = np.log(np.maximum(value[small], 1e-30))
    large = value > 20
    out[large] = value[large]
    mid = ~small & ~large
    out[mid] = np.log(np.expm1(value[mid]))
    return out


def load_train():
    matrix = sparse.load_npz(DATA).tocsr()
    scale = gene_scale(matrix).astype(np.float64)
    mean_x = np.asarray(matrix.mean(axis=0)).ravel().astype(np.float64)
    prior_y = mean_x / scale
    return matrix, scale, prior_y, float(mean_x.sum())


def train_scales(matrix, scale):
    """Fixed c_r and raw prior moments. Both use uniform document weights."""
    n = int(matrix.shape[0])
    acc = {power: np.zeros(matrix.shape[1], dtype=np.float64) for power in (1, 2, 3, 4, 6)}
    for start in range(0, n, 1024):
        block = np.asarray(matrix[start : start + 1024].todense(), dtype=np.float64)
        for power in acc:
            acc[power] += np.power(block, power).sum(axis=0)
    means = {power: value / float(n) for power, value in acc.items()}
    log_c = {}
    for order, power in ((1, 2), (2, 4), (3, 6)):
        mean_power = means[power]
        log_c_x = np.zeros_like(mean_power)
        positive = mean_power >= 1.0
        log_c_x[positive] = 0.5 * np.log(mean_power[positive])
        log_c[order] = log_c_x - order * np.log(scale)
    moments_y = {order: means[order] / np.power(scale, order) for order in (1, 2, 3)}
    return log_c, moments_y


def row_batch(matrix, index, scale, device):
    clean = np.asarray(matrix[index].todense(), dtype=np.float32)
    y = torch.as_tensor(clean, device=device) / torch.as_tensor(scale, dtype=torch.float32, device=device)
    return y


def make_bank(matrix, scale, n, seed, device):
    rng = np.random.default_rng(seed)
    index = np.sort(rng.choice(matrix.shape[0], size=n, replace=False))
    u = rng.random(n).astype(np.float32)
    gamma = 100.0 * np.maximum(u * u, 1e-6)
    y = row_batch(matrix, index, scale, device)
    rate = y * torch.as_tensor(gamma, device=device).unsqueeze(1)
    z = torch.poisson(rate.clamp_min(0))
    return {
        "index": index,
        "y": y,
        "z": z,
        "gamma": torch.as_tensor(gamma, device=device),
        "z0": torch.zeros_like(z),
    }


class MeanModel(torch.nn.Module):
    def __init__(self, dim, width, kind, prior_y, log_c1):
        super().__init__()
        self.kind = kind
        self.body = CountMLP(dim, width, dim)
        last = self.body.net[-1]
        torch.nn.init.zeros_(last.weight)
        if kind == "mse_fixed":
            bias = inv_softplus(prior_y)
        elif kind == "log_sp":
            bias = np.log(np.maximum(prior_y, 1e-30)) - log_c1
        else:
            raise ValueError(kind)
        with torch.no_grad():
            last.bias.copy_(torch.as_tensor(bias, dtype=last.bias.dtype))
        self.register_buffer("log_c1", torch.as_tensor(log_c1, dtype=torch.float32))

    def predict(self, z, t):
        raw = self.body.raw(z, t)
        if self.kind == "mse_fixed":
            return F.softplus(raw), None
        b = raw
        mean = torch.exp(self.log_c1) * torch.exp(b)
        return mean, b


def loss_for(model, y, mean, b, log_c1):
    if model.kind == "mse_fixed":
        c = torch.exp(torch.as_tensor(log_c1, device=y.device, dtype=torch.float32))
        return (((mean - y) / c) ** 2).mean()
    log_c = torch.as_tensor(log_c1, device=y.device, dtype=torch.float64).view(1, -1)
    log_t = torch.full(y.shape, float("-inf"), dtype=torch.float64, device=y.device)
    positive = y > 0
    log_y = torch.zeros(y.shape, dtype=torch.float64, device=y.device)
    log_y[positive] = y[positive].double().log()
    log_t[positive] = log_y[positive] - log_c.expand_as(log_y)[positive]
    return score_from_logs(b.double(), log_t, "poisson")


def load_criteria():
    directory = Path(__file__).resolve().parent
    path = directory / "pilot_criteria_v2.json"
    if not path.is_file():
        path = directory / "pilot_criteria.json"
    payload = json.loads(path.read_text())
    payload["_source_file"] = str(path)
    return payload


def prior_calibration(model, scale, prior_y, mean_library, device):
    model.eval()
    with torch.no_grad():
        mean, _ = model.predict(
            torch.zeros(1, prior_y.shape[0], device=device),
            torch.zeros(1, device=device),
        )
    predicted = mean.detach().float().cpu().numpy().reshape(-1)
    error = predicted - prior_y
    decoded = float((predicted * scale).sum())
    return {
        "prior_total_ratio": decoded / float(mean_library),
        "decoded_total": decoded,
        "reference_total": float(mean_library),
        "weighted_signed_gap": float((scale * error).sum()),
        "abs_error_mean": float(np.mean(np.abs(error))),
        "abs_error_p50": float(np.median(np.abs(error))),
        "abs_error_p95": float(np.quantile(np.abs(error), 0.95)),
        "abs_error_max": float(np.max(np.abs(error))),
        "fraction_abs_error_gt_0p02": float(np.mean(np.abs(error) > 0.02)),
    }


def corruption_error(model, bank, prior_y):
    model.eval()
    prior = torch.as_tensor(prior_y, dtype=bank["y"].dtype, device=bank["y"].device)
    with torch.no_grad():
        t = (bank["gamma"] / 100.0).clamp(0.0, 1.0)
        mean, b = model.predict(bank["z"], t)
    y = bank["y"]
    model_mae = (mean - y).abs().mean(dim=0)
    prior_mae = (prior - y).abs().mean(dim=0)
    model_mse = float(((mean - y) ** 2).mean())
    prior_mse = float(((prior.expand_as(y) - y) ** 2).mean())
    model_score = float(loss_for(model, y, mean, b, model.log_c1).detach())
    if model.kind == "mse_fixed":
        prior_mean = prior.expand_as(y)
        prior_score = float(loss_for(model, y, prior_mean, None, model.log_c1).detach())
        selection_name = "fixed_scale_mse_on_train_corruption_bank"
    else:
        b_prior = prior.clamp_min(1e-30).log() - model.log_c1
        prior_score = float(loss_for(model, y, prior.expand_as(y), b_prior.expand_as(y), model.log_c1).detach())
        selection_name = "S_P_on_train_corruption_bank"
    return {
        "model_mae": float(model_mae.mean()),
        "prior_baseline_mae": float(prior_mae.mean()),
        "model_mse": model_mse,
        "prior_baseline_mse": prior_mse,
        "model_selection_score": model_score,
        "prior_selection_score": prior_score,
        "selection_metric": selection_name,
        "selection_beats_prior": bool(model_score < prior_score),
        "fraction_words_worse_than_prior": float((model_mae > prior_mae).float().mean()),
        "corruption_finite": bool(torch.isfinite(mean).all()),
        "mae_beats_constant_prior": bool(model_mae.mean() < prior_mae.mean()),
    }


def rollout(model, scale, steps, criteria):
    """Fixed path set. The same seed is used for T=20 and T=100, so the shorter run is the prefix."""
    model.eval()
    n = int(criteria["rollout_paths"])
    device = next(model.parameters()).device
    generator = torch.Generator(device=device)
    generator.manual_seed(int(criteria["rollout_seed"]))
    limits = criteria["statistical_alert_if"]
    z = torch.zeros(n, scale.shape[0], device=device)
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)
    validity = torch.zeros(n, dtype=torch.bool, device=device)
    alert = torch.zeros(n, dtype=torch.bool, device=device)
    previous = None
    gammas = exposure(steps, 100.0, device)
    quantiles = []
    final_total = None
    final_nnz = None
    with torch.no_grad():
        for i in range(int(steps)):
            h = float(gammas[i + 1] - gammas[i])
            t = (gammas[i].expand(n) / 100.0).clamp(0.0, 1.0)
            mean, _ = model.predict(z, t)
            finite_mean = torch.isfinite(mean).all(dim=1)
            a1_max = torch.where(finite_mean, mean.amax(dim=1), torch.full((n,), float("inf"), device=device))
            decoded = mean * scale_t
            total = torch.where(finite_mean, decoded.sum(dim=1), torch.full((n,), float("inf"), device=device))
            nnz = (decoded > 0.5).sum(dim=1)
            validity |= ~finite_mean.to(device)
            alert |= a1_max > float(limits["a1_max_above"])
            alert |= total > float(limits["decoded_total_above"])
            if previous is not None:
                alert |= a1_max > float(limits["consecutive_a1_max_ratio_above"]) * previous
            previous = torch.where(finite_mean, a1_max.clamp_min(1e-6), previous if previous is not None else a1_max.clamp_min(1e-6))
            safe = torch.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)
            before = z.clone()
            prepared = prepare("poisson", safe, policy="fallback", max_shape=1e8)
            increment = sample(prepared, h, generator=generator)
            bad_draw = (~torch.isfinite(increment).all(dim=1)) | (increment < 0).any(dim=1)
            validity |= bad_draw
            kept = increment.clone()
            kept[bad_draw] = 0
            z = before + kept.to(dtype=before.dtype)
            validity |= ~torch.isfinite(z).all(dim=1)
            validity |= (z < before).any(dim=1)
            final_total = total
            final_nnz = nnz
            if i + 1 in (1, 20, 100) or i + 1 == int(steps):
                finite_total = total[torch.isfinite(total)]
                quantiles.append({
                    "step": i + 1,
                    "validity_failure_count": int(validity.sum()),
                    "statistical_alert_count": int(alert.sum()),
                    "a1_max": None if not bool(finite_mean.any()) else float(a1_max[finite_mean].max()),
                    "total_p50": None if finite_total.numel() == 0 else float(finite_total.median()),
                    "nnz_p50": None if not bool(finite_mean.any()) else float(nnz[finite_mean].float().median()),
                })
    finite_final = final_total[torch.isfinite(final_total)] if final_total is not None else torch.empty(0)
    return {
        "n_paths": n,
        "seed": int(criteria["rollout_seed"]),
        "steps": int(steps),
        "validity_failure_count": int(validity.sum()),
        "validity_failure_fraction": float(validity.float().mean()),
        "statistical_alert_count": int(alert.sum()),
        "statistical_alert_fraction": float(alert.float().mean()),
        "final_total_p50": None if finite_final.numel() == 0 else float(finite_final.median()),
        "final_nnz_p50": None if final_nnz is None else float(final_nnz.float().median()),
        "checkpoints": quantiles,
    }


def passes(record, criteria):
    cal = record["prior_calibration"]
    cor = record["corruption"]
    need = criteria["pass_requires"]
    return bool(
        record["rollout_T20"]["validity_failure_fraction"] == float(need["validity_failure_fraction_T20"])
        and record["rollout_T100"]["validity_failure_fraction"] == float(need["validity_failure_fraction_T100"])
        and float(need["prior_total_ratio_min"]) <= cal["prior_total_ratio"] <= float(need["prior_total_ratio_max"])
        and cal["abs_error_mean"] <= float(need["per_word_mean_abs_error_max"])
        and cor["selection_beats_prior"] is True
    )


def train_config(kind, matrix, scale, prior_y, log_c, bank, updates, batch, lr, width, device, mean_library, criteria):
    torch.manual_seed(0)
    model = MeanModel(matrix.shape[1], width, kind, prior_y, log_c[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = int(matrix.shape[0])
    log_c1 = torch.as_tensor(log_c[1], dtype=torch.float32, device=device)
    history = []

    def checkpoint(step, loss_value):
        record = {
            "update": int(step),
            "loss": None if loss_value is None else float(loss_value),
            "prior_calibration": prior_calibration(model, scale, prior_y, mean_library, device),
            "corruption": corruption_error(model, bank, prior_y),
            "rollout_T20": rollout(model, scale, 20, criteria),
            "rollout_T100": rollout(model, scale, 100, criteria),
        }
        record["passes_registered_criteria"] = passes(record, criteria)
        history.append(record)
        print({
            "config": kind,
            "update": int(step),
            "prior_total_ratio": record["prior_calibration"]["prior_total_ratio"],
            "per_word_mae": record["prior_calibration"]["abs_error_mean"],
            "selection_metric": record["corruption"]["selection_metric"],
            "selection_beats_prior": record["corruption"]["selection_beats_prior"],
            "validity_T20": record["rollout_T20"]["validity_failure_fraction"],
            "validity_T100": record["rollout_T100"]["validity_failure_fraction"],
            "alert_T100": record["rollout_T100"]["statistical_alert_fraction"],
        }, flush=True)
        model.train()

    checkpoint(0, None)
    model.train()
    for step in range(1, int(updates) + 1):
        choice = np.random.randint(0, n, size=min(int(batch), n))
        y = row_batch(matrix, choice, scale, device)
        u = torch.rand(y.shape[0], device=device)
        gamma = 100.0 * u.square().clamp_min(1e-6)
        z = torch.poisson((gamma.unsqueeze(1) * y).clamp_min(0))
        t = (gamma / 100.0).clamp(0.0, 1.0)
        mean, b = model.predict(z, t)
        loss = loss_for(model, y, mean, b, log_c1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
            history.append({"update": step, "nonfinite_grad": True})
            break
        opt.step()
        if step in set(criteria["record_at_updates"]) or step == int(updates):
            checkpoint(step, loss.detach())
    passed = bool(history) and history[-1]["update"] == int(updates) and history[-1]["passes_registered_criteria"]
    dest = OUT / kind
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "kind": kind,
            "scale": scale,
            "prior_y": prior_y,
            "log_c1": log_c[1],
            "updates": int(updates),
            "qualified": passed,
        },
        dest / "checkpoint.pt",
    )
    (dest / "history.json").write_text(json.dumps(history, indent=2))
    (dest / "completed.json").write_text(json.dumps({"status": "completed", "qualified": passed, "updates": int(updates)}))
    return model, passed, history


def train_higher(mean_model, matrix, scale, prior_y, moments_y, log_c, bank, updates, batch, lr, width, device):
    dim = matrix.shape[1]
    higher = CountMLP(dim, width, 2 * dim).to(device)
    last = higher.net[-1]
    torch.nn.init.zeros_(last.weight)
    # Prior gaps in Y units. E[Y^r] = E[X^r] / s^r, estimated from the same sparse pass as log_c.
    # theta = log(gap) - log(c). Use a positive floor when a coordinate has no empirical gap.
    log_c2 = torch.as_tensor(log_c[2], dtype=torch.float64, device=device)
    log_c3 = torch.as_tensor(log_c[3], dtype=torch.float64, device=device)
    m1 = np.maximum(prior_y, 1e-12)
    gap2 = np.maximum(moments_y[2] - np.square(m1), 1e-12)
    gap3 = np.maximum(moments_y[3] - np.square(moments_y[2]) / m1, 1e-12)
    theta2 = torch.as_tensor(np.log(gap2) - log_c[2], dtype=torch.float64, device=device)
    theta3 = torch.as_tensor(np.log(gap3) - log_c[3], dtype=torch.float64, device=device)
    with torch.no_grad():
        last.bias.copy_(torch.cat([theta2, theta3]).float())
    for param in mean_model.parameters():
        param.requires_grad_(False)
    opt = torch.optim.Adam(higher.parameters(), lr=lr)
    mean_model.eval()
    n = int(matrix.shape[0])
    history = []
    for step in range(1, int(updates) + 1):
        choice = np.random.randint(0, n, size=min(int(batch), n))
        y = row_batch(matrix, choice, scale, device)
        u = torch.rand(y.shape[0], device=device)
        gamma = 100.0 * u.square().clamp_min(1e-6)
        z = torch.poisson((gamma.unsqueeze(1) * y).clamp_min(0))
        t = (gamma / 100.0).clamp(0.0, 1.0)
        with torch.no_grad():
            m1_hat, _ = mean_model.predict(z, t)
        theta = higher.raw(z, t)
        mapped = feasible_log_moment_map(
            m1_hat.double().clamp_min(1e-12).log(),
            theta[:, :dim].double(),
            theta[:, dim:].double(),
            log_c2,
            log_c3,
        )
        losses = []
        for order, b_key in ((2, "b2"), (3, "b3")):
            log_c = log_c2 if order == 2 else log_c3
            power = y.double().clamp_min(0).pow(order)
            log_t = torch.full_like(power, float("-inf"))
            positive = power > 0
            broadcast = log_c.view(1, -1).expand_as(power)
            log_t[positive] = power[positive].log() - broadcast[positive]
            losses.append(score_from_logs(mapped[b_key], log_t, "poisson"))
        loss = losses[0] + losses[1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1, 250, 1000, 2000) or step == int(updates):
            history.append({"update": step, "loss": float(loss.detach())})
            print({"config": "higher_sp", "update": step, "loss": history[-1]["loss"]}, flush=True)
    dest = OUT / "higher_sp"
    dest.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": higher.state_dict(), "frozen_mean_kind": mean_model.kind}, dest / "checkpoint.pt")
    (dest / "history.json").write_text(json.dumps(history, indent=2))
    (dest / "completed.json").write_text(json.dumps({"status": "completed", "updates": int(updates)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    global OUT
    if args.smoke:
        OUT = Path("/tmp/count_mean_smoke")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    matrix, scale, prior_y, mean_library = load_train()
    criteria = load_criteria()
    identity_dir = OUT
    identity_dir.mkdir(parents=True, exist_ok=True)
    tracked = [
        Path(__file__).resolve(),
        Path(criteria["_source_file"]),
        Path(__file__).resolve().parent / "pilot_criteria.json",
    ]
    (identity_dir / "run_identity.json").write_text(json.dumps({
        "criteria_file": criteria["_source_file"],
        "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in tracked if path.is_file()},
    }, indent=2))
    log_c, moments_y = train_scales(matrix, scale)
    bank = make_bank(matrix, scale, int(criteria["corruption_bank_size"]), int(criteria["corruption_bank_seed"]), device)
    print({"device": str(device), "mean_library": mean_library, "prior_y_p50": float(np.median(prior_y))}, flush=True)
    qualified = []
    models = {}
    for kind in ("mse_fixed", "log_sp"):
        model, passed, _ = train_config(
            kind, matrix, scale, prior_y, log_c, bank, args.updates, args.batch, args.lr, args.width, device, mean_library, criteria
        )
        models[kind] = model
        if passed:
            qualified.append(kind)
    if args.smoke:
        train_higher(models["mse_fixed"], matrix, scale, prior_y, moments_y, log_c, bank, 1, args.batch, args.lr, args.width, device)
        print({"smoke": True, "qualified": qualified}, flush=True)
        return
    if len(qualified) == 1:
        chosen = qualified[0]
        print({"freeze": chosen}, flush=True)
        train_higher(models[chosen], matrix, scale, prior_y, moments_y, log_c, bank, args.updates, args.batch, args.lr, args.width, device)
    else:
        print({"higher_sp": "skipped", "qualified": qualified, "reason": "v2 starts higher heads only when exactly one mean config passes"}, flush=True)


if __name__ == "__main__":
    main()
