import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from bench.common import ROOT, atomic_json, git_identity, seed_all
from bench.count2d_run import mmd2_rbf, median_gamma
from bench.kernels import prepare, sample
from loss.loss import full_bregman


DATA = Path("/home/tomsama/scratch/itdpdm/datasets/processed_later")
OUT = ROOT / "runs/audited_v1/e_later"


class MomentMLP(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.dim = int(dim)
        self.net = nn.Sequential(
            nn.Linear(self.dim + 1, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 3 * self.dim),
        )

    def forward(self, z, t):
        raw = self.net(torch.cat([z, t.reshape(-1, 1)], dim=1))
        d = self.dim
        a1 = F.softplus(raw[:, :d]) + 1e-6
        a2 = a1.square() + F.softplus(raw[:, d : 2 * d])
        a3 = a2.square() / a1 + F.softplus(raw[:, 2 * d :])
        return a1, a2, a3


def load_matrix(path):
    if path.suffix == ".npy":
        arr = np.load(path)
        return arr
    return sparse.load_npz(path)


def row_numpy(matrix, index):
    if sparse.issparse(matrix):
        return np.asarray(matrix[index].todense(), dtype=np.float32)
    return np.asarray(matrix[index], dtype=np.float32)


def gene_scale(matrix):
    if sparse.issparse(matrix):
        scale = np.ones(matrix.shape[1], dtype=np.float32)
        # column max via a pass over stored values
        csc = matrix.tocsc()
        for gene in range(csc.shape[1]):
            vals = csc.data[csc.indptr[gene] : csc.indptr[gene + 1]]
            if vals.size:
                scale[gene] = float(max(1, np.quantile(vals, 0.99)))
        return scale
    vals = np.asarray(matrix, dtype=np.float32)
    scale = np.quantile(vals, 0.99, axis=0)
    return np.maximum(scale, 1.0).astype(np.float32)


def exposure(steps, gamma_max, device):
    i = torch.arange(int(steps) + 1, dtype=torch.float32, device=device)
    out = float(gamma_max) * (i / float(steps)).square()
    out[0] = 0.0
    out[-1] = float(gamma_max)
    return out


def train_one(matrix, scale, seed, steps, batch, lr, width, device):
    seed_all(seed)
    dim = int(matrix.shape[1])
    model = MomentMLP(dim, width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = int(matrix.shape[0])
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)
    last = None
    model.train()
    for step in range(int(steps)):
        choice = np.random.randint(0, n, size=min(int(batch), n))
        clean = torch.as_tensor(row_numpy(matrix, choice), device=device) / scale_t
        u = torch.rand(clean.shape[0], device=device)
        gamma = 100.0 * u.square().clamp_min(1e-6)
        z = torch.poisson((gamma.unsqueeze(-1) * clean).clamp_min(0))
        t = (gamma / 100.0).clamp(0.0, 1.0)
        a1, a2, a3 = model(z, t)
        denom2 = clean.square().mean().clamp_min(1.0)
        denom3 = clean.pow(3).mean().clamp_min(1.0)
        loss = full_bregman(clean, a1).mean() + F.mse_loss(a2, clean.square()) / denom2 + F.mse_loss(a3, clean.pow(3)) / denom3
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss.detach())
        if step == 0 or (step + 1) % 1000 == 0:
            print({"seed": seed, "step": step + 1, "loss": last, "params": int(sum(p.numel() for p in model.parameters()))}, flush=True)
    return model, last


@torch.no_grad()
def generate(model, scale, n, steps, kernel, device, seed):
    seed_all(seed)
    model.eval()
    dim = int(scale.shape[0])
    gammas = exposure(steps, 100.0, device)
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)
    outs = []
    left = int(n)
    while left > 0:
        b = min(32, left)
        z = torch.zeros(b, dim, device=device)
        for i in range(int(steps)):
            h = float(gammas[i + 1] - gammas[i])
            t = (gammas[i].expand(b) / 100.0).clamp(0.0, 1.0)
            a1, a2, a3 = model(z, t)
            prepared = prepare(
                kernel,
                a1,
                None if kernel == "poisson" else a2,
                None if kernel != "twopois" else a3,
                policy="fallback",
                max_shape=1e8,
            )
            z = z + sample(prepared, h).reshape_as(z).to(z.dtype)
        a1, _, _ = model(z, torch.ones(b, device=device))
        outs.append(torch.round(a1 * scale_t).clamp_min(0).cpu())
        left -= b
    return torch.cat(outs, 0).numpy()


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def evaluate_legacy(generated, reference):
    from scipy.stats import wasserstein_distance

    gen = np.asarray(generated, dtype=np.float64)
    nonfinite = float((~np.isfinite(gen)).mean())
    gen = np.nan_to_num(gen, nan=0.0, posinf=0.0, neginf=0.0)
    ref = np.asarray(reference[: gen.shape[0]], dtype=np.float64)
    center = ref.mean(0)
    std = np.sqrt(np.maximum(ref.var(0), 1.0))
    gs = (gen - center) / std
    rs = (ref - center) / std
    rng = np.random.default_rng(20261125)
    dirs = rng.normal(size=(32, gs.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    sw = float(np.mean([wasserstein_distance(gs @ v, rs @ v) for v in dirs]))
    subset = min(512, gs.shape[0])
    gamma = median_gamma(ref.astype(np.float64), seed=2026)
    gi = rng.choice(gs.shape[0], size=subset, replace=False)
    ri = rng.choice(rs.shape[0], size=subset, replace=False)
    return {
        "gene_mean_mae": float(np.abs(gen.mean(0) - ref.mean(0)).mean()),
        "library_w1": float(wasserstein_distance(gen.sum(1), ref.sum(1))),
        "sliced_w1": sw,
        "mmd2_rbf": mmd2_rbf(gs[gi], rs[ri], gamma),
        "nonfinite_fraction": nonfinite,
        "n": int(gen.shape[0]),
    }


def evaluate(generated, reference):
    """Count-only metric. Overflow and saturated kernels stay visible."""
    from count_stability.metrics import evaluate_counts

    return evaluate_counts(generated, reference)


def dataset_paths(name):
    root = DATA / name
    if name == "dentate_gyrus":
        return root / "x_train.npy", root / "x_test.npy", None
    if name == "20newsgroups":
        return root / "x_train.npz", root / "x_test.npz", None
    if name == "onek1k":
        return root / "x_train.npz", root / "x_test.npz", root / "scale.npy"
    raise SystemExit(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=("20newsgroups", "dentate_gyrus", "onek1k"))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--sample-steps", type=int, default=100)
    p.add_argument("--samples", type=int, default=512)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    train_path, test_path, scale_path = dataset_paths(args.dataset)
    train = load_matrix(train_path)
    test = load_matrix(test_path)
    if scale_path is not None and scale_path.is_file():
        scale = np.load(scale_path).astype(np.float32)
    else:
        scale = gene_scale(train)
    test_dense = test.toarray() if sparse.issparse(test) else np.asarray(test)
    for seed in [int(x) for x in args.seeds.split(",") if x]:
        dest = OUT / args.dataset / f"s{seed}"
        if (dest / "completed.json").is_file():
            print(f"skip {dest}", flush=True)
            continue
        ckpt_path = dest / "checkpoint.pt"
        if ckpt_path.is_file():
            print(f"resume {args.dataset} seed={seed}", flush=True)
            blob = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = MomentMLP(int(scale.shape[0]), args.width).to(device)
            model.load_state_dict(blob["state_dict"])
            last = blob.get("final_loss")
        else:
            print(f"train {args.dataset} seed={seed}", flush=True)
            model, last = train_one(train, scale, seed, args.steps, args.batch, args.lr, args.width, device)
            dest.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"state_dict": model.state_dict(), "scale": scale, "dim": int(scale.shape[0]), "final_loss": last},
                ckpt_path,
            )
        metrics = {}
        for kernel in ("poisson", "nb", "twopois"):
            print(f"sample {args.dataset} seed={seed} {kernel}", flush=True)
            generated = generate(model, scale, args.samples, args.sample_steps, kernel, device, 10000 + seed)
            reference = test_dense[np.random.default_rng(seed).choice(test_dense.shape[0], size=min(args.samples, test_dense.shape[0]), replace=False)]
            metrics[kernel] = evaluate(generated, reference)
        atomic_json(
            dest / "metrics.json",
            json_ready(
                {
                    "dataset": args.dataset,
                    "seed": int(seed),
                    "steps": int(args.steps),
                    "lr": float(args.lr),
                    "width": int(args.width),
                    "parameters": int(sum(p.numel() for p in model.parameters())),
                    "final_loss": last,
                    "kernels": metrics,
                    "git": git_identity(),
                }
            ),
        )
        atomic_json(dest / "completed.json", {"status": "completed"})


if __name__ == "__main__":
    main()
