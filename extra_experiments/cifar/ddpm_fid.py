import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cifar.c100_eval import write_ppm
from cifar.ddpm_sched import snr_grid, transition
from cifar.fid_inception import FidInception
from cifar.model import CifarPoissonNet
from cifar.sample import clip_image
from cifar.screen_fid import features, frechet, ref_stats
from cifar.sys_run import brightness
from cifar.train import set_seed

INCEPT = "/home/tomsama/scratch/itdpdm/refs/weights-inception-2015-12-05-6726825d.pth"


@torch.no_grad()
def generate(model, lbd, steps, power, t_eps, n, device, batch):
    gmin = float(t_eps) * float(lbd)
    snr = snr_grid(steps, lbd, power, t_eps, device)
    outs = []
    made = 0
    while made < int(n):
        b = min(int(batch), int(n) - made)
        z = torch.randn(b, 3, model.size, model.size, device=device)
        for k in range(int(steps)):
            x0 = model.forward_x0(z, snr[k].expand(b))
            sx, sz, sigma = transition(snr[k], snr[k + 1])
            mean = sx * x0 + sz * z
            z = mean + sigma * torch.randn_like(z)
        outs.append(z.detach().cpu())
        made += b
    return torch.cat(outs, 0), snr


def main():
    run = Path(sys.argv[1])
    ref = Path(sys.argv[2])
    dataset = sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
    steps_arg = int(sys.argv[5]) if len(sys.argv) > 5 else None
    ckpt = run / "best_ema.pt"
    if not ckpt.is_file():
        raise SystemExit(f"missing {ckpt}")
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    if not ref.is_file():
        raise SystemExit(f"missing {ref}")
    device = torch.device("cuda")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    spec = blob["spec"]
    if spec.get("family") != "ddpm":
        raise SystemExit(f"not a ddpm checkpoint {ckpt}")
    lbd = float(spec["lbd"])
    power = float(spec["power"])
    steps = int(steps_arg if steps_arg is not None else spec["steps"])
    t_eps = 1e-4
    dest = run / "sched" / f"p{int(power)}_T{steps}"
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "fid.json"
    if out.is_file():
        prev = json.loads(out.read_text())
        got = (prev.get("fid") or {}).get("ddpm") or {}
        if got.get("fid10000") is not None and int(prev.get("n", 0)) == int(n):
            print(f"skip {out}", flush=True)
            return
    gmin = float(t_eps) * lbd
    model = CifarPoissonNet(int(spec["heads"]), gmin, int(spec.get("size", 32))).to(device)
    model.load_state_dict(blob["ema"])
    model.eval()
    set_seed(0)
    started = time.perf_counter()
    raw, snr = generate(model, lbd, steps, power, t_eps, n, device, 64)
    sample_seconds = time.perf_counter() - started
    if not torch.isfinite(raw).all():
        raise RuntimeError("nonfinite ddpm terminal")
    u8 = (clip_image(raw) * 255.0).round().to(torch.uint8)
    u8_np = u8.numpy()
    np.save(dest / "grid64_ddpm.npy", u8_np[:64])
    write_ppm(dest / "grid64_ddpm.ppm", u8_np[:64])
    net = FidInception(INCEPT).to(device)
    mu, sigma = ref_stats(net, device, ref)
    feat1 = features(net, u8[:1000], device)
    feat10 = features(net, u8, device)
    score = {
        "fid1000": frechet(feat1.mean(0), np.cov(feat1, rowvar=False), mu, sigma),
        "fid10000": frechet(feat10.mean(0), np.cov(feat10, rowvar=False), mu, sigma),
        "sha256": hashlib.sha256(u8_np.tobytes()).hexdigest(),
        "clip_hi": float((raw > 1).float().mean()),
        "clip_lo": float((raw < 0).float().mean()),
    }
    ab = snr / (1.0 + snr)
    payload = {
        "dataset": dataset,
        "family": "ddpm",
        "protocol_id": "finite_snr_terminal_noise",
        "protocol": "custom finite-SNR Gaussian baseline; transition noise is kept on every step, including the last. This is not an external-paper DDPM.",
        "terminal_noise": "kept",
        "gamma_max": lbd,
        "p": power,
        "T": steps,
        "actual_nfe": steps,
        "sample_seconds": sample_seconds,
        "training_steps": int(spec["steps"]),
        "n": int(n),
        "seed": 0,
        "snr_start": float(snr[0]),
        "snr_end": float(snr[-1]),
        "alpha_bar_start": float(ab[0]),
        "alpha_bar_end": float(ab[-1]),
        "train_snr_floor": gmin,
        "ckpt": str(ckpt),
        "ref": str(ref),
        "fid": {"ddpm": score},
        "brightness": {"ddpm": brightness(u8_np)},
    }
    out.write_text(json.dumps(payload) + "\n")
    print(
        f"{dataset} ddpm fid1k {score['fid1000']:.4f} fid10k {score['fid10000']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
