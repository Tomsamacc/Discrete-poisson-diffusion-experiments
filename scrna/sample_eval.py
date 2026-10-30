import json
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scrna.train_mean import MeanNet

ROOT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/scrna/fetus/pilot200")


@torch.no_grad()
def generate(model, n, d, s, lbd, power, steps, kind, lam_min, device):
    i = torch.arange(steps + 1, device=device, dtype=torch.float32)
    lam = lbd * (i / float(steps)).pow(power)
    lam[0] = lbd * (1e-4 ** power)
    lam[-1] = lbd
    z = torch.zeros(n, d, device=device)
    for k in range(steps):
        h = lam[k + 1] - lam[k]
        log_lam = lam[k].clamp_min(lam_min).expand(n).log()
        if kind == "log1p":
            inp = torch.log1p(z)
        else:
            inp = z / lam[k].clamp_min(lam_min)
        mu = model(inp, log_lam)
        z = z + torch.poisson((h * mu).clamp_min(0))
    log_last = lam[-1].expand(n).log()
    if kind == "log1p":
        inp = torch.log1p(z)
    else:
        inp = z / lam[-1]
    yhat = model(inp, log_last)
    return (s * yhat).cpu()


def summarize(name, x, ref):
    lib = x.sum(1)
    rlib = ref.sum(1)
    gmean = x.mean(0)
    rmean = ref.mean(0)
    return {
        "name": name,
        "zero_fraction": float((x == 0).mean()) if name.endswith("round") else float((x <= 0).mean()),
        "negative_fraction": float((x < 0).mean()),
        "integer_gap": float(np.max(np.abs(x - np.rint(x)))),
        "library_mean": float(lib.mean()),
        "library_q50": float(np.quantile(lib, 0.5)),
        "ref_zero_fraction": float((ref == 0).mean()),
        "ref_library_mean": float(rlib.mean()),
        "ref_library_q50": float(np.quantile(rlib, 0.5)),
        "gene_mean_mae": float(np.mean(np.abs(gmean - rmean))),
    }


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--steps", type=int, default=100)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    blob = np.load(ROOT / "data.npz")
    ref = blob["x_test"].astype(np.float64)
    ckpt = torch.load(ROOT / args.input / "best.pt", map_location=device, weights_only=False)
    model = MeanNet(int(ckpt["d"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    s = float(ckpt["s"])
    lbd = float(ckpt["lambda_max"])
    lam_min = max(1e-6, 1e-4 * lbd)
    xhat = generate(model, args.n, int(ckpt["d"]), s, lbd, float(ckpt["power"]), args.steps, args.input, lam_min, device)
    xhat = xhat.numpy().astype(np.float64)
    rounded = np.rint(xhat).clip(min=0)
    report = {
        "continuous": summarize(args.input, xhat, ref),
        "round": summarize(args.input + "_round", rounded, ref),
        "n": args.n,
        "steps": args.steps,
        "s": s,
        "lambda_max": lbd,
        "n_genes": int(ckpt["d"]),
    }
    path = ROOT / args.input / "sample_eval.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
