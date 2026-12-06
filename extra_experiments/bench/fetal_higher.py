import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.common import ROOT, atomic_json, git_identity, seed_all
from bench.count2d_run import mmd2_rbf, median_gamma
from bench.kernels import prepare, sample
from loss.loss import full_bregman
from scrna.train_mean import MeanNet


PILOT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/scrna/fetus/pilot200")
OUT = ROOT / "runs/audited_v1/d1_fetal_higher"


class FrozenHigher(nn.Module):
    def __init__(self, mean_net):
        super().__init__()
        children = list(mean_net.net.children())
        self.feat = nn.Sequential(*children[:-1])
        self.readout = children[-1]
        for module in (self.feat, self.readout):
            for param in module.parameters():
                param.requires_grad = False
        hidden = int(self.readout.in_features)
        genes = int(self.readout.out_features)
        self.head2 = nn.Linear(hidden, genes)
        self.head3 = nn.Linear(hidden, genes)
        nn.init.normal_(self.head2.weight, std=0.01)
        nn.init.normal_(self.head3.weight, std=0.01)
        nn.init.constant_(self.head2.bias, -8.0)
        nn.init.constant_(self.head3.bias, -8.0)

    def features(self, inp, log_lam):
        packed = torch.cat([inp, log_lam.reshape(-1, 1)], dim=1)
        return self.feat(packed)

    def moments(self, feat):
        a1 = F.softplus(self.readout(feat))
        a2 = a1.square() + F.softplus(self.head2(feat))
        positive = a1 > 0
        lower = torch.full_like(a1, float("inf"))
        lower = torch.where(positive, a2.square() / a1, lower)
        a3 = lower + F.softplus(self.head3(feat))
        return a1, a2, a3

    def forward(self, inp, log_lam):
        return self.moments(self.features(inp, log_lam))


def batch_input(y, lam, kind, lam_min):
    rate = (lam.view(-1, 1) * y.clamp_min(0)).clamp_min(0)
    z = torch.poisson(rate)
    log_lam = lam.clamp_min(lam_min).log()
    if kind == "log1p":
        inp = torch.log1p(z)
    elif kind == "z_over_lambda":
        inp = z / lam.view(-1, 1).clamp_min(lam_min)
    else:
        raise ValueError(kind)
    return inp, log_lam


def probe_mean(base, wrapped, x, s, lbd, kind, lam_min, device):
    y = (x / s).to(device)
    u = torch.linspace(0.05, 1.0, y.shape[0], device=device)
    lam = lbd * u.square()
    inp, log_lam = batch_input(y, lam, kind, lam_min)
    with torch.no_grad():
        base.eval()
        wrapped.eval()
        reference = base(inp, log_lam)
        got, _, _ = wrapped(inp, log_lam)
    err = float((reference - got).abs().max())
    return err


def train_heads(kind, steps, lr, batch, seed, device):
    blob = np.load(PILOT / "data.npz")
    report = json.loads((PILOT / "e0_report.json").read_text())
    s = float(blob["s"])
    lbd = float(report.get("lambda_max_for_median_count_10") or 100.0)
    lam_min = max(1e-6, 1e-4 * lbd)
    ckpt = torch.load(PILOT / kind / "best.pt", map_location=device, weights_only=False)
    base = MeanNet(int(ckpt["d"])).to(device)
    base.load_state_dict(ckpt["model"])
    base.eval()
    wrapped = FrozenHigher(base).to(device)
    x_train = torch.from_numpy(blob["x_train"]).float()
    x_val = torch.from_numpy(blob["x_val"][:4096]).float()
    err = probe_mean(base, wrapped, x_train[:256], s, lbd, kind, lam_min, device)
    if err > 1e-5:
        raise SystemExit(f"frozen mean drifted by {err}")
    dest = OUT / kind / f"s{seed}"
    done = dest / "train.json"
    if (dest / "heads.pt").is_file() and done.is_file():
        wrapped.load_state_dict(torch.load(dest / "heads.pt", map_location=device, weights_only=False)["state_dict"])
        return wrapped, base, s, lbd, lam_min, blob
    seed_all(seed)
    opt = torch.optim.Adam([p for p in wrapped.parameters() if p.requires_grad], lr=lr)
    n = x_train.shape[0]
    best = float("inf")
    last = None
    wrapped.train()
    for step in range(int(steps)):
        idx = torch.randint(0, n, (batch,))
        y = x_train[idx].to(device) / s
        u = torch.rand(batch, device=device).clamp_min(1e-4)
        lam = lbd * u.square()
        inp, log_lam = batch_input(y, lam, kind, lam_min)
        _a1, a2, a3 = wrapped(inp, log_lam)
        loss = full_bregman(y.square(), a2).mean() + full_bregman(y.pow(3), a3).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss.detach())
        if step == 0 or (step + 1) % 500 == 0:
            wrapped.eval()
            with torch.no_grad():
                yv = x_val.to(device) / s
                uv = torch.rand(yv.shape[0], device=device).clamp_min(1e-4)
                lamv = lbd * uv.square()
                inpv, logv = batch_input(yv, lamv, kind, lam_min)
                _a1v, a2v, a3v = wrapped(inpv, logv)
                val = float((full_bregman(yv.square(), a2v).mean() + full_bregman(yv.pow(3), a3v).mean()).detach())
            print({"input": kind, "step": step + 1, "train": last, "val": val, "mean_probe": err}, flush=True)
            if val < best:
                best = val
                dest.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": wrapped.state_dict(), "s": s, "lambda_max": lbd, "d": int(ckpt["d"])}, dest / "heads.pt")
            wrapped.train()
    atomic_json(
        done,
        {
            "steps": int(steps),
            "lr": float(lr),
            "batch": int(batch),
            "best_val": best,
            "last_train": last,
            "mean_probe_max_abs": err,
            "trainable": int(sum(p.numel() for p in wrapped.parameters() if p.requires_grad)),
            "git": git_identity(),
        },
    )
    wrapped.load_state_dict(torch.load(dest / "heads.pt", map_location=device, weights_only=False)["state_dict"])
    return wrapped, base, s, lbd, lam_min, blob


@torch.no_grad()
def generate(model, n, genes, s, lbd, kind, lam_min, steps, kernel, device):
    i = torch.arange(int(steps) + 1, device=device, dtype=torch.float32)
    lam = lbd * (i / float(steps)).square()
    lam[0] = 0.0
    lam[-1] = lbd
    z = torch.zeros(n, genes, device=device)
    model.eval()
    for k in range(int(steps)):
        h = float(lam[k + 1] - lam[k])
        log_lam = lam[k].clamp_min(lam_min).expand(n).log()
        current = lam[k].clamp_min(lam_min)
        if kind == "log1p":
            inp = torch.log1p(z)
        else:
            inp = z / current
        a1, a2, a3 = model(inp, log_lam)
        prepared = prepare(
            kernel,
            a1,
            None if kernel == "poisson" else a2,
            None if kernel != "twopois" else a3,
            policy="fallback",
            max_shape=1e8,
        )
        z = z + sample(prepared, h).reshape_as(z).to(dtype=z.dtype)
    log_last = lam[-1].expand(n).log()
    if kind == "log1p":
        inp = torch.log1p(z)
    else:
        inp = z / lam[-1]
    a1, _, _ = model(inp, log_last)
    mean_count = torch.round((s * a1).clamp_min(0))
    raw_count = torch.round((s * z / lam[-1]).clamp_min(0))
    return mean_count.cpu().numpy(), raw_count.cpu().numpy()


def summarize(generated, train, test):
    from scipy.stats import wasserstein_distance

    gen = np.asarray(generated, dtype=np.float64)
    ref = np.asarray(test[: gen.shape[0]], dtype=np.float64)
    center = train.mean(0)
    scale = np.sqrt(np.maximum(train.var(0), 1.0))
    gs = (gen - center) / scale
    rs = (ref - center) / scale
    train_s = (np.asarray(train, dtype=np.float64) - center) / scale
    subset = min(2000, gs.shape[0])
    gamma = median_gamma(train_s, seed=2026)
    rng = np.random.default_rng(20261125)
    gi = rng.choice(gs.shape[0], size=subset, replace=False)
    ri = rng.choice(rs.shape[0], size=subset, replace=False)
    dirs = rng.normal(size=(32, gs.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    sw = float(np.mean([wasserstein_distance(gs @ v, rs @ v) for v in dirs]))
    lib = wasserstein_distance(gen.sum(1), ref.sum(1))
    return {
        "gene_mean_mae": float(np.abs(gen.mean(0) - ref.mean(0)).mean()),
        "gene_var_mae": float(np.abs(gen.var(0) - ref.var(0)).mean()),
        "zero_mae": float(np.abs((gen == 0).mean(0) - (ref == 0).mean(0)).mean()),
        "library_w1": float(lib),
        "sliced_w1_std": sw,
        "mmd2_rbf_2k": mmd2_rbf(gs[gi], rs[ri], gamma),
        "n": int(gen.shape[0]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", default="log1p,z_over_lambda")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--sample-steps", default="50,100")
    p.add_argument("--samples", type=int, default=5000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    sample_steps = [int(x) for x in args.sample_steps.split(",") if x]
    for kind in [x.strip() for x in args.inputs.split(",") if x.strip()]:
        wrapped, _base, s, lbd, lam_min, blob = train_heads(kind, args.steps, args.lr, args.batch, args.seed, device)
        genes = int(blob["x_train"].shape[1])
        train = blob["x_train"]
        test = blob["x_test"]
        for steps in sample_steps:
            for kernel in ("poisson", "nb", "twopois"):
                dest = OUT / kind / f"s{args.seed}" / f"T{steps}" / kernel / f"n{args.samples}"
                if (dest / "completed.json").is_file():
                    print(f"skip {dest}", flush=True)
                    continue
                print(f"sample {kind} T={steps} {kernel}", flush=True)
                mean_count, raw_count = generate(wrapped, args.samples, genes, s, lbd, kind, lam_min, steps, kernel, device)
                payload = {
                    "input": kind,
                    "kernel": kernel,
                    "T": int(steps),
                    "decoder_mean": summarize(mean_count, train, test),
                    "decoder_raw": summarize(raw_count, train, test),
                    "git": git_identity(),
                }
                atomic_json(dest / "metrics.json", payload)
                atomic_json(dest / "completed.json", {"status": "completed"})
                print({"input": kind, "T": steps, "kernel": kernel, "mean_mae": payload["decoder_mean"]["gene_mean_mae"]}, flush=True)


if __name__ == "__main__":
    main()
