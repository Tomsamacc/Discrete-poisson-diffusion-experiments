import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.common import ROOT, atomic_json, config_hash, environment_identity, git_identity, seed_all
from bench.kernels import prepare, sample

MLP = importlib.import_module("model.1d_mlp").MLP


DATA = Path("/home/tomsama/scratch/itdpdm/datasets/countfm_toy/data.npz")
KERNELS = ("poisson", "nb", "twopois")


def w2_empirical(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.shape[0]
    m = y.shape[0]
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    d2 = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
    try:
        import ot

        emd2 = getattr(ot, "emd2", None)
        if not callable(emd2):
            raise ImportError("ot.emd2 is not available")
        return float(np.sqrt(max(emd2(a, b, d2), 0.0)))
    except ImportError:
        if n != m:
            raise RuntimeError("w2 unavailable: POT is not installed and the two samples have different sizes")
        from scipy.optimize import linear_sum_assignment

        row, column = linear_sum_assignment(d2)
        return float(np.sqrt(max(d2[row, column].mean(), 0.0)))


def mmd2_rbf(x, y, gamma):
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)

    def k(a, b):
        a2 = (a * a).sum(1, keepdim=True)
        b2 = (b * b).sum(1, keepdim=True)
        dist2 = a2 - 2.0 * (a @ b.T) + b2.T
        return torch.exp(-float(gamma) * dist2)

    n = x.shape[0]
    m = y.shape[0]
    kxx = k(x, x)
    kyy = k(y, y)
    kxy = k(x, y)
    return float(
        (kxx.sum() - kxx.diag().sum()) / (n * (n - 1) + 1e-8)
        + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1) + 1e-8)
        - 2.0 * kxy.mean()
    )


def median_gamma(x, max_points=2000, seed=2026):
    rng = np.random.default_rng(seed)
    idx = rng.choice(x.shape[0], size=min(x.shape[0], max_points), replace=False)
    t = torch.as_tensor(x[idx], dtype=torch.float64)
    dist2 = torch.cdist(t, t, p=2).pow(2)
    vals = dist2[torch.triu(torch.ones_like(dist2, dtype=torch.bool), diagonal=1)]
    sigma2 = float(torch.median(vals).clamp_min(1e-8))
    return 1.0 / sigma2


class MomentNet(nn.Module):
    def __init__(self, dim=2, hidden=128, layers=3):
        super().__init__()
        self.net = MLP(in_dim=dim, hidden=hidden, out_dim=3 * dim, layers=layers, continuous_t=True)
        self.dim = dim

    def forward(self, z, t):
        raw = self.net(z, t)
        parts = raw.split(self.dim, dim=-1)
        m1 = parts[0]
        m2 = parts[1] + m1.square()
        m3 = parts[2] + m1 * m2
        return m1, m2, m3


def exposure_grid(steps, gamma_max, power, device):
    i = torch.arange(int(steps) + 1, dtype=torch.float32, device=device)
    out = float(gamma_max) * (i / float(steps)).pow(float(power))
    out[0] = 0.0
    out[-1] = float(gamma_max)
    return out


def train_model(x_train, scale, gamma_max, steps, batch, lr, hidden, device, seed):
    seed_all(seed)
    y = torch.as_tensor(x_train, dtype=torch.float32, device=device) / float(scale)
    model = MomentNet(dim=2, hidden=hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = y.shape[0]
    losses = []
    model.train()
    for step in range(int(steps)):
        idx = torch.randint(0, n, (min(int(batch), n),), device=device)
        clean = y[idx]
        u = torch.rand(clean.shape[0], device=device)
        gamma = float(gamma_max) * u.square().clamp_min(1e-6)
        rate = gamma.unsqueeze(-1) * clean
        z = torch.poisson(rate)
        t = (gamma / float(gamma_max)).clamp(0.0, 1.0)
        m1, m2, m3 = model(z, t)
        target2 = clean.square()
        target3 = clean.pow(3)
        loss = F.mse_loss(m1, clean) + F.mse_loss(m2, target2) + F.mse_loss(m3, target3)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 2000 == 0 or step == 0:
            print(json.dumps({"step": step + 1, "loss": float(np.mean(losses[-200:]))}), flush=True)
    return model, float(np.mean(losses[-200:]))


@torch.no_grad()
def generate(model, kernel, n, steps, batch, gamma_max, power, scale, device, seed):
    seed_all(seed)
    model.eval()
    gammas = exposure_grid(steps, gamma_max, power, device)
    outs = []
    left = int(n)
    while left > 0:
        b = min(int(batch), left)
        z = torch.zeros(b, 2, dtype=torch.float32, device=device)
        for i in range(int(steps)):
            gamma = gammas[i].expand(b)
            h = float(gammas[i + 1] - gammas[i])
            t = (gamma / float(gamma_max)).clamp(0.0, 1.0)
            m1, m2, m3 = model(z, t)
            prepared = prepare(
                kernel,
                m1,
                None if kernel == "poisson" else m2,
                None if kernel != "twopois" else m3,
                policy="fallback",
                max_shape=1e8,
            )
            increment = sample(prepared, h).reshape_as(z).to(dtype=z.dtype)
            z = z + increment
        gamma_last = gammas[-1].expand(b)
        t_last = torch.ones(b, device=device)
        m1, _, _ = model(z, t_last)
        xhat = (m1 * float(scale)).clamp_min(0.0)
        outs.append(xhat.detach().cpu().numpy())
        left -= b
    return np.concatenate(outs, 0)


def eval_metrics(generated, reference, n_rep=20, seed=20260329):
    gamma = median_gamma(reference, seed=2026)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(int(n_rep)):
        idx = rng.choice(reference.shape[0], size=generated.shape[0], replace=False)
        ref = reference[idx]
        rows.append(
            {
                "W2": w2_empirical(generated, ref),
                "MMD2_RBF": mmd2_rbf(generated, ref, gamma),
                "mean_l1": float(np.abs(generated.mean(0) - ref.mean(0)).mean()),
                "var_l1": float(np.abs(generated.var(0) - ref.var(0)).mean()),
            }
        )
    out = {}
    for key in rows[0]:
        vals = np.asarray([r[key] for r in rows], dtype=np.float64)
        out[f"{key}_mean"] = float(vals.mean())
        out[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    out["mmd_gamma"] = float(gamma)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--scale", type=float, default=100.0)
    p.add_argument("--gamma-max", type=float, default=100.0)
    p.add_argument("--train-steps", type=int, default=20000)
    p.add_argument("--sample-steps", type=int, default=100)
    p.add_argument("--power", type=float, default=2.0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sample-seed", type=int, default=10000)
    p.add_argument("--kernels", default="poisson,nb,twopois")
    p.add_argument("--output", default=str(ROOT / "runs/audited_v1/c1_countfm_toy"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise SystemExit("cuda required")
    blob = np.load(args.data)
    x_train = np.asarray(blob["x_train"], dtype=np.int64)
    x_reference = np.asarray(blob["x_reference"], dtype=np.int64)
    config = {
        "schema_version": 1,
        "implementation_id": "audited_v1_count2d_toy",
        "data": str(Path(args.data).resolve()),
        "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "train_sha256": hashlib.sha256(np.ascontiguousarray(x_train).tobytes()).hexdigest(),
        "scale": float(args.scale),
        "gamma_max": float(args.gamma_max),
        "schedule": "quadratic",
        "power": float(args.power),
        "train_steps": int(args.train_steps),
        "sample_steps": int(args.sample_steps),
        "hidden": int(args.hidden),
        "lr": float(args.lr),
        "batch": int(args.batch),
        "samples": int(args.samples),
        "seed": int(args.seed),
        "sample_seed": int(args.sample_seed),
        "kernels": [k.strip() for k in args.kernels.split(",") if k.strip()],
        "decoder": "terminal_mean_times_scale_round",
    }
    run_id = config_hash(config)
    dest = Path(args.output) / f"s{args.seed}" / run_id[:12]
    if (dest / "completed.json").is_file():
        print(f"skip {dest}")
        return
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model, train_loss = train_model(
        x_train,
        args.scale,
        args.gamma_max,
        args.train_steps,
        args.batch,
        args.lr,
        args.hidden,
        device,
        args.seed,
    )
    torch.save({"model": model.state_dict(), "config": config}, dest / "checkpoint.pt")
    results = {"train_loss_tail": train_loss}
    for kernel in config["kernels"]:
        print(f"sample {kernel}", flush=True)
        raw = generate(
            model,
            kernel,
            args.samples,
            args.sample_steps,
            args.batch,
            args.gamma_max,
            args.power,
            args.scale,
            device,
            args.sample_seed,
        )
        gen = np.rint(raw).astype(np.int64)
        np.save(dest / f"generated_{kernel}.npy", gen)
        metrics = eval_metrics(gen.astype(np.float64), x_reference.astype(np.float64))
        results[kernel] = {
            "metrics": metrics,
            "gen_mean": gen.mean(0).tolist(),
            "gen_var": gen.var(0).tolist(),
            "sample_sha256": hashlib.sha256(np.ascontiguousarray(gen).tobytes()).hexdigest(),
        }
        print(json.dumps({"kernel": kernel, **{k: metrics[k] for k in ("W2_mean", "MMD2_RBF_mean")}}, sort_keys=True), flush=True)
    payload = {
        "config": config,
        "run_id": run_id,
        "git": git_identity(),
        "environment": environment_identity(),
        "results": results,
        "runtime_seconds": time.perf_counter() - t0,
        "parameters": int(sum(p.numel() for p in model.parameters())),
    }
    atomic_json(dest / "config.json", config)
    atomic_json(dest / "metrics.json", payload)
    atomic_json(dest / "completed.json", {"run_id": run_id, "status": "completed"})
    print(json.dumps({"output": str(dest), "run_id": run_id}, sort_keys=True))


if __name__ == "__main__":
    main()
