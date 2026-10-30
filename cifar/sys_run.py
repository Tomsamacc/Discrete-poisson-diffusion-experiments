import hashlib
import json
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch

from cifar.fid_inception import FidInception
from cifar.losses import load_split, q_sample
from cifar.model import CifarPoissonNet
from cifar.sample import clip_image, generate
from cifar.screen_fid import features, frechet, ref_stats
from loss.loss import full_bregman as bregman

DATA = "/home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz"
INCEPT = "/home/tomsama/scratch/itdpdm/refs/weights-inception-2015-12-05-6726825d.pth"
REF = _ROOT / "experiments" / "cifar" / "focus" / "screen" / "cifar10_train_inception.npz"
GMAX = _ROOT / "experiments" / "cifar" / "gmax"
SYS = _ROOT / "experiments" / "cifar" / "sys"
JOBS = (
    (100, 3, 100, False),
    (200, 3, 100, False),
    (400, 3, 100, False),
    (200, 2, 200, False),
    (200, 3, 300, False),
    (400, 2, 400, False),
    (400, 3, 600, False),
    (800, 2, 100, True),
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_ppm(path, images):
    n = min(64, int(images.shape[0]))
    canvas = np.zeros((8 * 32, 8 * 32, 3), dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, 8)
        canvas[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32] = np.transpose(images[i], (1, 2, 0))
    with open(path, "wb") as f:
        f.write(f"P6\n{canvas.shape[1]} {canvas.shape[0]}\n255\n".encode())
        f.write(np.ascontiguousarray(canvas).tobytes())


def brightness(u8):
    x = u8.astype(np.float64) / 255.0
    flat = x.reshape(-1)
    qs = np.quantile(flat, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    ch_mean = x.mean(axis=(0, 2, 3))
    ch_std = x.std(axis=(0, 2, 3))
    return {
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "ch_mean": [float(v) for v in ch_mean],
        "ch_std": [float(v) for v in ch_std],
        "q01": float(qs[0]),
        "q05": float(qs[1]),
        "q25": float(qs[2]),
        "q50": float(qs[3]),
        "q75": float(qs[4]),
        "q95": float(qs[5]),
        "q99": float(qs[6]),
        "frac_lt_0p01": float((flat < 0.01).mean()),
        "frac_lt_0p05": float((flat < 0.05).mean()),
        "frac_lt_0p10": float((flat < 0.10).mean()),
    }


def ckpt_for(gamma):
    return GMAX / f"lbd{int(gamma)}" / "s0" / "a0_bounded" / "best_ema.pt"


def train_a0(gamma):
    out = GMAX / f"lbd{int(gamma)}"
    dest = out / "s0" / "a0_bounded" / "finished.json"
    if dest.is_file() and ckpt_for(gamma).is_file():
        print(f"train skip gamma {gamma}", flush=True)
        return
    cmd = [
        sys.executable,
        "-u",
        str(_ROOT / "cifar" / "train.py"),
        "--group",
        "ab",
        "--index",
        "1",
        "--epochs",
        "600",
        "--patience",
        "10",
        "--val-every",
        "5",
        "--batch-size",
        "64",
        "--lr",
        "2e-5",
        "--lbd",
        str(int(gamma)),
        "--seed",
        "0",
        "--out-root",
        str(out),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=_ROOT)


def terminal(model, spec, x, gamma, device):
    total = 0.0
    mae = 0.0
    sse = 0.0
    seen = 0
    link = spec["link"]
    for i in range(0, int(x.shape[0]), 64):
        batch = x[i : i + 64].to(device)
        t = torch.ones(batch.shape[0], device=device)
        z, g = q_sample(batch, t, gamma)
        pred = model(z, g)
        raw = pred[:, 0]
        m1 = torch.sigmoid(raw) if link == "bounded" else torch.nn.functional.softplus(raw)
        total += float(bregman(batch.reshape(-1).double(), m1.reshape(-1).double()).sum())
        mae += float((m1 - batch).abs().sum())
        sse += float(((m1 - batch) ** 2).sum())
        seen += int(batch.numel())
    mse = sse / max(seen, 1)
    psnr = float("inf") if mse <= 0 else 10.0 * float(np.log10(1.0 / mse))
    return {
        "terminal_bregman": total / max(seen, 1),
        "terminal_mae": mae / max(seen, 1),
        "terminal_rmse": float(np.sqrt(mse)),
        "terminal_psnr": psnr,
    }


def run_one(gamma, power, steps, do_train):
    tag = f"g{int(gamma)}_p{int(power)}_T{int(steps)}"
    dest = SYS / tag
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "fid.json"
    if out.is_file():
        prev = json.loads(out.read_text())
        if prev.get("fid10000") is not None:
            print(f"skip {tag}", flush=True)
            return
    if do_train:
        train_a0(gamma)
    ckpt = ckpt_for(gamma)
    if not ckpt.is_file():
        raise SystemExit(f"missing {ckpt}")
    device = torch.device("cuda")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    spec = blob["spec"]
    gmin = 1e-4 * float(gamma)
    model = CifarPoissonNet(int(spec["heads"]), gmin).to(device)
    model.load_state_dict(blob["ema"])
    model.eval()
    _xtr, xva = load_split(DATA)
    term = terminal(model, spec, xva, float(gamma), device)
    torch.manual_seed(0)
    xhat, stats = generate(model, spec, 10000, "poisson", int(steps), float(gamma), gmin, device, batch=16, power=float(power))
    raw = xhat.float()
    shown = clip_image(raw)
    u8 = (shown * 255.0).round().to(torch.uint8)
    u8_np = u8.cpu().numpy()
    u64 = u8_np[:64]
    np.save(dest / "grid64_u8.npy", u64)
    write_ppm(dest / "grid64.ppm", u64)
    np.save(dest / "gen1000_u8.npy", u8_np[:1000])
    np.save(dest / "gen10000_u8.npy", u8_np)
    net = FidInception(INCEPT).to(device)
    mu, sigma = ref_stats(net, device, REF)
    feat1 = features(net, u8[:1000], device)
    feat10 = features(net, u8, device)
    score1 = frechet(feat1.mean(0), np.cov(feat1, rowvar=False), mu, sigma)
    score10 = frechet(feat10.mean(0), np.cov(feat10, rowvar=False), mu, sigma)
    h_max = float(power) * float(gamma) / float(steps)
    payload = {
        "gamma_max": int(gamma),
        "p": int(power),
        "T": int(steps),
        "h_max_approx": h_max,
        "ckpt": str(ckpt),
        "sha256": sha256(ckpt),
        "fid1000": score1,
        "fid10000": score10,
        "n": 1000,
        "n10k": 10000,
        "gen_sha256": hashlib.sha256(u8_np[:1000].tobytes()).hexdigest(),
        "gen10k_sha256": hashlib.sha256(u8_np.tobytes()).hexdigest(),
        "brightness": brightness(u8_np),
        "brightness1000": brightness(u8_np[:1000]),
        "grid64_brightness": brightness(u64),
        "clip_hi": float((raw > 1).float().mean()),
        "clip_lo": float((raw < 0).float().mean()),
        "before_mean": float(raw.mean()),
        "before_std": float(raw.std()),
        "terminal": term,
        "sample": stats,
    }
    out.write_text(json.dumps(payload) + "\n")
    print(
        f"{tag} fid1k {score1:.4f} fid10k {score10:.4f} mean {payload['brightness']['mean']:.4f} dark01 {payload['brightness']['frac_lt_0p01']:.4f}",
        flush=True,
    )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        for i, job in enumerate(JOBS):
            print(i, job)
        return
    task = int(sys.argv[1])
    gamma, power, steps, do_train = JOBS[task]
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    run_one(gamma, power, steps, do_train)


if __name__ == "__main__":
    main()
