import argparse
import hashlib
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.common import ROOT, atomic_json, environment_identity, git_identity, seed_all
from bench.count2d_run import median_gamma, mmd2_rbf
from bench.kernels import prepare, sample
from loss.loss import full_bregman


DATA_ROOT = Path("/home/tomsama/scratch/itdpdm/datasets/count2d_matched")
OUT_ROOT = ROOT / "runs/audited_v1/c2_count2d_matched"
K_SUPPORT = 128
TRAIN_N = 20000
VAL_N = 5000
TEST_N = 20000
DATA_SEED = 20261125
OPT_STEPS = 20000
BATCH = 256
LR = 1e-4
GAMMA_MAX = 100.0
WIDTH = 156
SEEDS = (0, 1, 2)
CONFIRM_NFE = (64, 256)
SCREEN_NFE = (16, 32, 128)


def install_ot_stub():
    for key in list(sys.modules):
        if key == "ot" or key.startswith("ot."):
            del sys.modules[key]
    stub = types.ModuleType("ot")

    def unif(n):
        return np.ones(int(n), dtype=np.float64) / float(n)

    def emd(*_args, **_kwargs):
        raise RuntimeError("POT unavailable; ot_cost=none does not call this")

    stub.unif = unif
    stub.emd = emd
    sys.modules["ot"] = stub


def plain_count(in_dim, out_dim, width):
    return (in_dim + 1) * width + 2 * (width + 1) * width + (width + 1) * out_dim


class PlainMLP(nn.Module):
    def __init__(self, in_dim, out_dim, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class BoundedMomentNet(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.net = PlainMLP(3, 6, width)

    def forward(self, z, t):
        raw = self.net(torch.cat([z, t.reshape(-1, 1)], dim=1))
        a1 = torch.sigmoid(raw[:, 0:2]).clamp(1e-4, 1.0 - 1e-4)
        a2 = a1.square() + a1 * (1.0 - a1) * torch.sigmoid(raw[:, 2:4])
        lower = a2.square() / a1
        upper = a2 - (a1 - a2).square() / (1.0 - a1)
        upper = torch.maximum(upper, lower)
        a3 = lower + (upper - lower) * torch.sigmoid(raw[:, 4:6])
        return a1, a2, a3


def make_pmf(kind, support=K_SUPPORT, shape=10.0):
    from scipy.stats import nbinom

    ks = np.arange(support)
    low = nbinom.pmf(ks, n=shape, p=shape / (shape + 12.0))
    high = nbinom.pmf(ks, n=shape, p=shape / (shape + 48.0))
    if kind == "positive":
        raw = 0.5 * np.outer(low, low) + 0.5 * np.outer(high, high)
    elif kind == "negative":
        raw = 0.5 * np.outer(low, high) + 0.5 * np.outer(high, low)
    else:
        raise ValueError(kind)
    retained = float(raw.sum())
    return raw / retained, 1.0 - retained


def prepare_target(kind):
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    path = DATA_ROOT / f"{kind}.npz"
    if path.is_file():
        return path
    pmf, tail = make_pmf(kind)
    rng = np.random.default_rng(DATA_SEED)
    flat = rng.choice(pmf.size, size=TRAIN_N + VAL_N + TEST_N, p=pmf.ravel())
    coords = np.stack([flat // K_SUPPORT, flat % K_SUPPORT], axis=1).astype(np.int64)
    splits = {
        "x_train": coords[:TRAIN_N],
        "x_val": coords[TRAIN_N : TRAIN_N + VAL_N],
        "x_test": coords[TRAIN_N + VAL_N :],
    }
    np.savez_compressed(path, pmf=pmf.astype(np.float64), tail_mass=np.float64(tail), **splits)
    manifest = {
        "kind": kind,
        "K": K_SUPPORT,
        "train": TRAIN_N,
        "val": VAL_N,
        "test": TEST_N,
        "data_seed": DATA_SEED,
        "tail_mass": tail,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    atomic_json(path.with_suffix(".json"), manifest)
    return path


def load_target(kind):
    path = prepare_target(kind)
    blob = np.load(path)
    return path, blob


def sliced_w1(x, y, n_proj=128, seed=20261125):
    from scipy.stats import wasserstein_distance

    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_proj, x.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    vals = [wasserstein_distance(x @ v, y @ v) for v in dirs]
    return float(np.mean(vals))


def joint_tv(samples, pmf):
    samples = np.asarray(samples, dtype=np.int64)
    inside = (samples[:, 0] >= 0) & (samples[:, 0] < K_SUPPORT) & (samples[:, 1] >= 0) & (samples[:, 1] < K_SUPPORT)
    overflow = float(1.0 - inside.mean())
    hist = np.zeros_like(pmf)
    kept = samples[inside]
    if len(kept):
        np.add.at(hist, (kept[:, 0], kept[:, 1]), 1.0)
    hist /= max(len(samples), 1)
    gap = float(np.abs(hist - pmf).sum())
    return {"tv": 0.5 * (gap + overflow), "overflow_fraction": overflow}


def score_samples(generated, reference, train, pmf):
    gen = np.asarray(generated, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    subset = min(2000, gen.shape[0], ref.shape[0])
    rng = np.random.default_rng(20261125)
    g = gen[rng.choice(gen.shape[0], size=subset, replace=False)]
    r = ref[rng.choice(ref.shape[0], size=subset, replace=False)]
    gamma = median_gamma(train.astype(np.float64), seed=2026)
    return {
        "sliced_w1": sliced_w1(gen, ref[: gen.shape[0]]),
        "mmd2_rbf_2k": mmd2_rbf(g, r, gamma),
        "mmd_gamma": float(gamma),
        "mean_l1": float(np.abs(gen.mean(0) - ref.mean(0)).mean()),
        "var_l1": float(np.abs(gen.var(0) - ref.var(0)).mean()),
        "cov_l1": float(abs(np.cov(gen.T)[0, 1] - np.cov(ref.T)[0, 1])),
        **joint_tv(np.rint(gen).astype(np.int64), pmf),
        "n": int(gen.shape[0]),
    }


def epochs_for(n_data, steps):
    per_epoch = (int(n_data) + BATCH - 1) // BATCH
    epochs = int(math.ceil(int(steps) / per_epoch))
    return epochs, epochs * per_epoch


def exposure_grid(steps, device):
    i = torch.arange(int(steps) + 1, dtype=torch.float32, device=device)
    out = GAMMA_MAX * (i / float(steps)).square()
    out[0] = 0.0
    out[-1] = GAMMA_MAX
    return out


def train_ours(x_train, device, seed, dest):
    ckpt = dest / "checkpoint.pt"
    done = dest / "train.json"
    if ckpt.is_file() and done.is_file():
        model = BoundedMomentNet().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
        return model
    seed_all(seed)
    model = BoundedMomentNet().to(device)
    n_param = int(sum(p.numel() for p in model.parameters()))
    expected = plain_count(3, 6, WIDTH)
    if n_param != expected:
        raise SystemExit(f"ours params {n_param} != {expected}")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    y = torch.as_tensor(x_train, dtype=torch.float32, device=device) / float(K_SUPPORT - 1)
    n = y.shape[0]
    last = None
    model.train()
    for step in range(OPT_STEPS):
        idx = torch.randint(0, n, (min(BATCH, n),), device=device)
        clean = y[idx]
        u = torch.rand(clean.shape[0], device=device)
        gamma = GAMMA_MAX * u.square().clamp_min(1e-6)
        z = torch.poisson(gamma.unsqueeze(-1) * clean)
        t = (gamma / GAMMA_MAX).clamp(0.0, 1.0)
        a1, a2, a3 = model(z, t)
        loss = full_bregman(clean, a1).mean() + F.mse_loss(a2, clean.square()) + F.mse_loss(a3, clean.pow(3))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss.detach())
        if step == 0 or (step + 1) % 2000 == 0:
            print({"method": "ours", "seed": seed, "step": step + 1, "loss": last}, flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "parameters": n_param}, ckpt)
    atomic_json(done, {"steps": OPT_STEPS, "parameters": n_param, "lr": LR, "loss": last, "width": WIDTH})
    return model


@torch.no_grad()
def sample_ours(model, kernel, n, steps, device, seed):
    seed_all(seed)
    model.eval()
    gammas = exposure_grid(steps, device)
    outs = []
    left = int(n)
    while left > 0:
        b = min(256, left)
        z = torch.zeros(b, 2, device=device)
        for i in range(int(steps)):
            h = float(gammas[i + 1] - gammas[i])
            t = (gammas[i].expand(b) / GAMMA_MAX).clamp(0.0, 1.0)
            a1, a2, a3 = model(z, t)
            prepared = prepare(
                kernel,
                a1,
                None if kernel == "poisson" else a2,
                None if kernel != "twopois" else a3,
                policy="fallback",
                max_shape=1e8,
            )
            z = z + sample(prepared, h).reshape_as(z).to(dtype=z.dtype)
        a1, _, _ = model(z, torch.ones(b, device=device))
        outs.append(torch.round((K_SUPPORT - 1) * a1).detach().cpu())
        left -= b
    return torch.cat(outs, 0).numpy()


def sample_countfm(net, n, steps, device, seed, c_max):
    from count_fm.sampling import sample_euler

    seed_all(seed)
    pieces = []
    left = int(n)
    while left > 0:
        b = min(1024, left)
        source = torch.randint(0, int(c_max) + 1, (b, 2), device=device).float()
        generated, _traj = sample_euler(net, n_step=int(steps), x0=source, device=device, separate_heads=False)
        pieces.append(torch.round(generated).detach().cpu())
        left -= b
    return torch.cat(pieces, 0).numpy()


def sample_sedd(net, n, steps, device, seed):
    from count_fm.baselines.sedd import sample_sedd_uniform

    seed_all(seed)
    pieces = []
    left = int(n)
    while left > 0:
        b = min(1024, left)
        drawn = sample_sedd_uniform(
            net,
            num_samples=b,
            D=2,
            C_max=K_SUPPORT - 1,
            num_steps=int(steps),
            device=device,
            return_traj=False,
        )
        x = drawn[0] if isinstance(drawn, tuple) else drawn
        pieces.append(x.detach().cpu())
        left -= b
    return torch.cat(pieces, 0).numpy()


def sample_d3pm(net, n, steps, device, seed):
    from count_fm.baselines.d3pm import sample_d3pm_counts

    seed_all(seed)
    pieces = []
    left = int(n)
    while left > 0:
        b = min(512, left)
        x = sample_d3pm_counts(
            net,
            num_samples=b,
            D=2,
            C_max=K_SUPPORT - 1,
            num_steps=int(steps),
            device=device,
            return_traj=False,
        )
        if isinstance(x, tuple):
            x = x[0]
        pieces.append(x.detach().cpu())
        left -= b
    return torch.cat(pieces, 0).numpy()


def train_countfm(x_train, device, seed, dest):
    from count_fm.models import MLP, MLP_rate
    from count_fm.training import CountFM_train

    ckpt = dest / "checkpoint.pt"
    done = dest / "train.json"
    net = MLP_rate(MLP(dim=2, out_dim=4, w=WIDTH, time_varying=True)).to(device)
    if ckpt.is_file() and done.is_file():
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
        return net
    seed_all(seed)
    n_param = int(sum(p.numel() for p in net.parameters()))
    epochs, actual = epochs_for(len(x_train), OPT_STEPS)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    net, _loss = CountFM_train(
        torch.as_tensor(x_train),
        net,
        opt,
        num_epochs=epochs,
        batch_size=BATCH,
        device=device,
        separate_heads=False,
        x0_mode="uniform",
        ot_cost="none",
        C_max=K_SUPPORT - 1,
        eps_t=1e-4,
        loss_mode="poisson",
    )
    dest.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "parameters": n_param}, ckpt)
    atomic_json(
        done,
        {
            "requested_steps": OPT_STEPS,
            "optimizer_steps": actual,
            "epochs": epochs,
            "parameters": n_param,
            "lr": LR,
            "ot_cost": "none",
            "activation": "selu_official_mlp",
        },
    )
    return net


def train_sedd(x_train, device, seed, dest):
    from count_fm.baselines.sedd import SEDDUniformClassifier, sedd_train

    ckpt = dest / "checkpoint.pt"
    done = dest / "train.json"
    net = SEDDUniformClassifier(dim=2, K=K_SUPPORT, C_max=K_SUPPORT - 1, hidden=75, depth=3).to(device)
    if ckpt.is_file() and done.is_file():
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
        return net
    seed_all(seed)
    n_param = int(sum(p.numel() for p in net.parameters()))
    expected = plain_count(257, 256, 75)
    if n_param != expected:
        raise SystemExit(f"sedd params {n_param} != {expected}")
    epochs, actual = epochs_for(len(x_train), OPT_STEPS)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    net, _losses = sedd_train(
        torch.as_tensor(x_train),
        C_max=K_SUPPORT - 1,
        batch_size=BATCH,
        num_epochs=epochs,
        classifier=net,
        opt=opt,
        device=device,
    )
    dest.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "parameters": n_param}, ckpt)
    atomic_json(done, {"requested_steps": OPT_STEPS, "optimizer_steps": actual, "epochs": epochs, "parameters": n_param, "lr": LR})
    return net


def train_d3pm(x_train, device, seed, dest):
    from count_fm.baselines.d3pm import D3PMClassifier, D3PM_train

    ckpt = dest / "checkpoint.pt"
    done = dest / "train.json"
    net = D3PMClassifier(num_dims=2, K=K_SUPPORT, mlp_width=75).to(device)
    if ckpt.is_file() and done.is_file():
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
        return net
    seed_all(seed)
    n_param = int(sum(p.numel() for p in net.parameters()))
    epochs, actual = epochs_for(len(x_train), OPT_STEPS)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    net, _hist = D3PM_train(
        torch.as_tensor(x_train),
        C_max=K_SUPPORT - 1,
        batch_size=BATCH,
        num_epochs=epochs,
        classifier=net,
        optimizer=opt,
        device=device,
        num_steps=128,
        schedule="cosine",
    )
    dest.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "parameters": n_param, "native_steps": 128}, ckpt)
    atomic_json(
        done,
        {
            "requested_steps": OPT_STEPS,
            "optimizer_steps": actual,
            "epochs": epochs,
            "parameters": n_param,
            "lr": LR,
            "native_T": 128,
            "skip_sampler": False,
            "activation": "selu_official_mlp",
        },
    )
    return net


def write_eval(dest, method, kind, seed, nfe, generated, blob, extra):
    metrics = score_samples(generated, blob["x_test"], blob["x_train"], blob["pmf"])
    payload = {
        "method": method,
        "target": kind,
        "seed": int(seed),
        "nfe": int(nfe),
        "git": git_identity(),
        "environment": environment_identity(),
        **extra,
        **metrics,
    }
    atomic_json(dest / "metrics.json", payload)
    atomic_json(dest / "completed.json", {"status": "completed"})
    print({"wrote": str(dest), "sliced_w1": metrics["sliced_w1"], "tv": metrics["tv"]}, flush=True)


def eval_plan(seed):
    rows = [(nfe, 10000) for nfe in CONFIRM_NFE]
    if int(seed) == 0:
        rows.extend((nfe, 2000) for nfe in SCREEN_NFE)
    return rows


def run_method(method, device):
    runners = {
        "ours": (train_ours, sample_ours),
        "countfm": (train_countfm, sample_countfm),
        "sedd": (train_sedd, sample_sedd),
        "d3pm": (train_d3pm, sample_d3pm),
    }
    train_fn, _sample_fn = runners[method]
    for kind in ("positive", "negative"):
        _path, blob = load_target(kind)
        x_train = np.asarray(blob["x_train"], dtype=np.int64)
        for seed in SEEDS:
            dest = OUT_ROOT / method / kind / f"s{seed}"
            model = train_fn(x_train, device, seed, dest)
            plan = [(128, 10000)] + ([(128, 2000)] if int(seed) == 0 else []) if method == "d3pm" else eval_plan(seed)
            for nfe, n_samples in plan:
                out = dest / f"B{int(nfe)}_n{int(n_samples)}"
                if (out / "completed.json").is_file():
                    print(f"skip {out}", flush=True)
                    continue
                print(f"{method} {kind} seed={seed} B={nfe} n={n_samples}", flush=True)
                if method == "ours":
                    kernel_rows = {}
                    for kernel in ("poisson", "nb", "twopois"):
                        steps = int(nfe) - 1
                        generated = sample_ours(model, kernel, n_samples, steps, device, 10000 + seed)
                        kernel_rows[kernel] = score_samples(generated, blob["x_test"], blob["x_train"], blob["pmf"])
                    atomic_json(
                        out / "metrics.json",
                        {
                            "method": "ours",
                            "target": kind,
                            "seed": int(seed),
                            "nfe": int(nfe),
                            "T": int(nfe) - 1,
                            "decoder": "round_terminal_m1",
                            "kernels": kernel_rows,
                            "git": git_identity(),
                        },
                    )
                    atomic_json(out / "completed.json", {"status": "completed"})
                elif method == "countfm":
                    generated = sample_countfm(model, n_samples, nfe, device, 10000 + seed, K_SUPPORT - 1)
                    write_eval(out, method, kind, seed, nfe, generated, blob, {"decoder": "euler_unit_jump"})
                elif method == "sedd":
                    generated = sample_sedd(model, n_samples, nfe, device, 10000 + seed)
                    write_eval(out, method, kind, seed, nfe, generated, blob, {"decoder": "native_categorical"})
                else:
                    generated = sample_d3pm(model, n_samples, 128, device, 10000 + seed)
                    write_eval(out, method, kind, seed, 128, generated, blob, {"decoder": "native_T", "native_T": 128})


def main():
    install_ot_stub()
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=("ours", "countfm", "sedd", "d3pm"), required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    run_method(args.method, torch.device("cuda"))


if __name__ == "__main__":
    main()
