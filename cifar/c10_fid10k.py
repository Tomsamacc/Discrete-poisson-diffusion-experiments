import hashlib
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch

from cifar.c100_eval import kernels_for, terminal, write_ppm
from cifar.fid_inception import FidInception
from cifar.losses import load_split
from cifar.model import CifarPoissonNet
from cifar.sample import clip_image, generate
from cifar.screen_fid import features, frechet, ref_stats
from cifar.sys_run import brightness

INCEPT = "/home/tomsama/scratch/itdpdm/refs/weights-inception-2015-12-05-6726825d.pth"
DATA = "/home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz"
REF = _ROOT / "experiments" / "cifar" / "focus" / "screen" / "cifar10_train_inception.npz"


def main():
    run = Path(sys.argv[1])
    gamma = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
    power = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    ckpt = run / "best_ema.pt"
    if not ckpt.is_file():
        raise SystemExit(f"missing {ckpt}")
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    spec = blob["spec"]
    stored = (blob.get("conditioning") or {}).get("gmin")
    gmin = float(stored) if stored is not None else 1e-4 * float(gamma)
    model = CifarPoissonNet(int(spec["heads"]), gmin, int(spec.get("size", 32))).to(device)
    model.load_state_dict(blob["ema"])
    model.eval()
    _xtr, xva = load_split(DATA)
    term = terminal(model, spec, xva, float(gamma), device)
    net = FidInception(INCEPT).to(device)
    mu, sigma = ref_stats(net, device, REF)
    dest = run / "sched" / f"p{power}_T{steps}"
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "fid.json"
    if out.is_file():
        previous = json.loads(out.read_text()).get("fid") or {}
        failed = any(
            isinstance(row, dict) and row.get("qualifies_for_main_result") is False for row in previous.values()
        )
        if previous.get("poisson", {}).get("fid10000") and not failed:
            print(f"skip {dest}", flush=True)
            return
    scores = {}
    bright = {}
    for kernel in kernels_for(spec["heads"]):
        torch.manual_seed(0)
        xhat, stats = generate(
            model, spec, 10000, kernel, steps, float(gamma), gmin, device, batch=16, power=float(power)
        )
        raw = xhat.float()
        failed = ~torch.isfinite(raw)
        if bool(failed.any()) or float(stats.get("nonfinite_frac") or 0.0) > 0.0:
            scores[kernel] = {
                "qualifies_for_main_result": False,
                "reason": "nonfinite_terminal",
                "nonfinite_count": int(failed.sum()),
                "sample": stats,
            }
            print(f"{run.name} {kernel} nonfinite terminal; fid not published", flush=True)
            del xhat, raw
            torch.cuda.empty_cache()
            continue
        u8 = (clip_image(raw) * 255.0).round().to(torch.uint8)
        u8_np = u8.cpu().numpy()
        np.save(dest / f"grid64_{kernel}.npy", u8_np[:64])
        write_ppm(dest / f"grid64_{kernel}.ppm", u8_np[:64])
        feat1 = features(net, u8[:1000], device)
        feat10 = features(net, u8, device)
        scores[kernel] = {
            "fid1000": frechet(feat1.mean(0), np.cov(feat1, rowvar=False), mu, sigma),
            "fid10000": frechet(feat10.mean(0), np.cov(feat10, rowvar=False), mu, sigma),
            "sha256": hashlib.sha256(u8_np.tobytes()).hexdigest(),
            "clip_hi": float((raw > 1).float().mean()),
            "clip_lo": float((raw < 0).float().mean()),
            "sample": stats,
        }
        bright[kernel] = brightness(u8_np)
        print(
            f"{run.name} {kernel} fid1k {scores[kernel]['fid1000']:.4f} fid10k {scores[kernel]['fid10000']:.4f}",
            flush=True,
        )
        del xhat, raw, u8
        torch.cuda.empty_cache()
    payload = {
        "dataset": "cifar10",
        "gamma_max": int(gamma),
        "p": power,
        "T": steps,
        "ckpt": str(ckpt),
        "terminal": term,
        "fid": scores,
        "brightness": bright,
    }
    out.write_text(json.dumps(payload) + "\n")


if __name__ == "__main__":
    main()
