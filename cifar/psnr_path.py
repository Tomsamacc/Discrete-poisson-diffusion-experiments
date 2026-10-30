import json
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cifar.ddpm_sched import corrupt, snr_grid, transition
from cifar.losses import load_split
from cifar.model import CifarPoissonNet
from cifar.sample import _kernels, final_image, predict_moments

def psnr_from_mse(sse, seen):
    mse = sse / max(seen, 1)
    if mse <= 0:
        return float("inf"), 0.0
    return 10.0 * float(np.log10(1.0 / mse)), float(mse ** 0.5)


@torch.no_grad()
def poisson_from_snr(model, spec, x, lbd, steps, power, snr0, device):
    gmin = 1e-4 * float(lbd)
    gammas = snr_grid(steps, lbd, power, 1e-4, device)
    start = int((gammas >= float(snr0)).nonzero()[0])
    kern = _kernels()
    sse = 0.0
    seen = 0
    for i in range(0, int(x.shape[0]), 16):
        batch = x[i : i + 16].to(device)
        g0 = gammas[start].expand(batch.shape[0])
        z = torch.poisson((g0.view(-1, 1, 1, 1) * batch.clamp_min(0)))
        for k in range(start, int(steps)):
            h = float((gammas[k + 1] - gammas[k]).item())
            g = gammas[k].expand(batch.shape[0])
            moms = predict_moments(model, z, g, spec, gmin)
            nxt = kern.step_from_moments(z.reshape(-1, 1), h, "poisson", moms)
            z = nxt.reshape(batch.shape)
        g_last = gammas[-1].expand(batch.shape[0])
        xhat = final_image(model, z, g_last, spec, gmin).clamp(0, 1)
        sse += float(((xhat - batch) ** 2).sum())
        seen += int(batch.numel())
    psnr, rmse = psnr_from_mse(sse, seen)
    return {"psnr": psnr, "rmse": rmse, "snr_start": float(gammas[start]), "steps_used": int(steps) - start}


@torch.no_grad()
def ddpm_from_snr(model, x, lbd, steps, power, snr0, device):
    gmin = 1e-4 * float(lbd)
    snr = snr_grid(steps, lbd, power, 1e-4, device)
    start = int((snr >= float(snr0)).nonzero()[0])
    sse = 0.0
    seen = 0
    for i in range(0, int(x.shape[0]), 16):
        batch = x[i : i + 16].to(device)
        z, _eps, _a, _s = corrupt(batch, snr[start].expand(batch.shape[0]))
        for k in range(start, int(steps)):
            x0 = model.forward_x0(z, snr[k].expand(batch.shape[0]).clamp_min(gmin))
            sx, sz, sigma = transition(snr[k], snr[k + 1])
            mean = sx * x0 + sz * z
            if k + 1 == int(steps):
                z = mean
            else:
                z = mean + sigma * torch.randn_like(z)
        xhat = z.clamp(0, 1)
        sse += float(((xhat - batch) ** 2).sum())
        seen += int(batch.numel())
    psnr, rmse = psnr_from_mse(sse, seen)
    return {"psnr": psnr, "rmse": rmse, "snr_start": float(snr[start]), "steps_used": int(steps) - start}


def main():
    import sys

    ckpt = Path(sys.argv[1])
    data = sys.argv[2]
    lbd = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    spec = blob["spec"]
    gmin = 1e-4 * lbd
    model = CifarPoissonNet(int(spec["heads"]), gmin, int(spec.get("size", 32))).to(device)
    model.load_state_dict(blob["ema"])
    model.eval()
    _xtr, xva = load_split(data)
    if spec.get("family") == "ddpm":
        metrics = ddpm_from_snr(model, xva, lbd, int(spec.get("steps", 100)), float(spec.get("power", 2.0)), 1.0, device)
    else:
        metrics = poisson_from_snr(model, spec, xva, lbd, 100, 2.0, 1.0, device)
    metrics.update({"ckpt": str(ckpt), "gamma_max": lbd, "power": 2.0, "T": 100, "n": int(xva.shape[0])})
    out = ckpt.parent / "psnr_snr1.json"
    out.write_text(json.dumps(metrics) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
