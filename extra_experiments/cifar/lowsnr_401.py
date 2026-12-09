"""Section 5.4 / Appendix I denoise at natural-log SNR 4.01.

One Poisson draw at gamma = exp(4.01) is scored by one denoiser call and
then bridged, with that same count, onto the first quadratic-grid point at
or above that exposure. The walk does not draw a new observation from the
clean image. This does not overwrite psnr_snr1.json.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if _ROOT.name == "cifar":
    _ROOT = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cifar.ddpm_sched import snr_grid
from cifar.losses import load_split
from cifar.model import CifarPoissonNet
from cifar.sample import _kernels, final_image, predict_moments


LOG_SNR = 4.01


def psnr_from_sse(sse, seen):
    mse = sse / max(seen, 1)
    if mse <= 0:
        return float("inf"), 0.0
    return 10.0 * float(np.log10(1.0 / mse)), float(mse ** 0.5)


@torch.no_grad()
def evaluate(model, spec, x, gamma_max, device, gmin):
    gamma0 = math.exp(LOG_SNR)
    gammas = snr_grid(100, gamma_max, 2.0, 1e-4, device)
    hits = (gammas >= gamma0).nonzero()
    if hits.numel() == 0:
        raise ValueError("gamma_max is below the denoise exposure exp(4.01)")
    start = int(hits[0])
    kern = _kernels()
    one_sse = 0.0
    walk_sse = 0.0
    seen = 0
    forwards_one = 0
    forwards_walk = 0
    observation = hashlib.sha256()
    for i in range(0, int(x.shape[0]), 16):
        batch = x[i : i + 16].to(device)
        g0 = torch.full((batch.shape[0],), gamma0, device=device)
        z = torch.poisson(g0.view(-1, 1, 1, 1) * batch.clamp_min(0))
        observation.update(z.detach().cpu().contiguous().numpy().tobytes())
        one = final_image(model, z, g0, spec, gmin).clamp(0, 1)
        forwards_one += int(batch.shape[0])
        one_sse += float(((one - batch) ** 2).sum())
        bridge = float(gammas[start]) - gamma0
        if bridge > 0:
            moms = predict_moments(model, z, g0, spec, gmin)
            forwards_walk += int(batch.shape[0])
            z = kern.step_from_moments(z.reshape(-1, 1), bridge, "poisson", moms).reshape(batch.shape)
        for k in range(start, 100):
            h = float((gammas[k + 1] - gammas[k]).item())
            g = gammas[k].expand(batch.shape[0])
            moms = predict_moments(model, z, g, spec, gmin)
            forwards_walk += int(batch.shape[0])
            z = kern.step_from_moments(z.reshape(-1, 1), h, "poisson", moms).reshape(batch.shape)
        g_last = gammas[-1].expand(batch.shape[0])
        walked = final_image(model, z, g_last, spec, gmin).clamp(0, 1)
        forwards_walk += int(batch.shape[0])
        walk_sse += float(((walked - batch) ** 2).sum())
        seen += int(batch.numel())
    one_psnr, one_rmse = psnr_from_sse(one_sse, seen)
    walk_psnr, walk_rmse = psnr_from_sse(walk_sse, seen)
    return {
        "log_snr": LOG_SNR,
        "log_base": "natural",
        "gamma": gamma0,
        "one_step_psnr": one_psnr,
        "one_step_rmse": one_rmse,
        "one_step_forwards_per_image": 1,
        "walk_psnr": walk_psnr,
        "walk_rmse": walk_rmse,
        "walk_initial_gamma": gamma0,
        "walk_grid_start_gamma": float(gammas[start]),
        "bridge_gap": float(gammas[start]) - gamma0,
        "paired_observation": True,
        "observation_sha256": observation.hexdigest(),
        "walk_steps_after_start": int(100 - start),
        "walk_forward_calls": int(forwards_walk),
        "one_step_forward_calls": int(forwards_one),
        "n": int(x.shape[0]),
        "gamma_max": float(gamma_max),
        "decoder": "final_image clamp to [0,1]",
        "noise": "one Poisson(gamma * x) shared by the one-step score and the walk",
        "gmin": float(gmin),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="/home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz")
    parser.add_argument("--gamma-max", type=float, default=100.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    ckpt = Path(args.checkpoint)
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    spec = blob["spec"]
    stored = blob.get("conditioning") or {}
    gmin = float(stored["gmin"]) if stored.get("gmin") is not None else 1e-4 * float(args.gamma_max)
    model = CifarPoissonNet(int(spec["heads"]), gmin, int(spec.get("size", 32))).to(device)
    weights = blob.get("ema") or blob.get("model")
    model.load_state_dict(weights)
    model.eval()
    _xtr, xva = load_split(args.data)
    metrics = evaluate(model, spec, xva, args.gamma_max, device, gmin)
    metrics.update({
        "checkpoint": str(ckpt),
        "weights": "ema" if blob.get("ema") is not None else "model",
        "data": args.data,
        "split": "load_split validation, the second array in the npz",
    })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
