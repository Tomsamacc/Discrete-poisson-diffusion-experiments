import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from bench.common import ROOT, atomic_json, config_hash, environment_identity, git_identity, seed_all, sha256_file
from bench.kernels import MODE_NB, MODE_POISSON, MODE_TWOPOIS, prepare, sample
from cifar.fid_inception import FidInception
from cifar.losses import load_split
from cifar.model import CifarPoissonNet
from cifar.sample import clip_image, final_image, predict_moments
from cifar.screen_fid import features, frechet, ref_stats
from cifar.sys_run import brightness


DATA = Path("/home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz")
REF = ROOT / "experiments/cifar/focus/screen/cifar10_train_inception.npz"
INCEPT = Path("/home/tomsama/scratch/itdpdm/refs/weights-inception-2015-12-05-6726825d.pth")
DEFAULT_CKPT = ROOT / "experiments/cifar/free/s0/m23_moment_free/best_ema.pt"
KERNELS = ("poisson", "nb", "twopois")


def write_ppm(path, images):
    n = min(64, int(images.shape[0]))
    canvas = np.zeros((8 * 32, 8 * 32, 3), dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, 8)
        canvas[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32] = np.transpose(images[i], (1, 2, 0))
    with Path(path).open("wb") as f:
        f.write(f"P6\n{canvas.shape[1]} {canvas.shape[0]}\n255\n".encode())
        f.write(np.ascontiguousarray(canvas).tobytes())


def grid(steps, gamma_max, power, device):
    i = torch.arange(int(steps) + 1, dtype=torch.float32, device=device)
    out = float(gamma_max) * (i / float(steps)).pow(float(power))
    out[0] = 0.0
    out[-1] = float(gamma_max)
    return out


def new_stats():
    return {
        "n": 0,
        "mode_poisson": 0,
        "mode_nb": 0,
        "mode_twopois": 0,
        "invalid": 0,
        "fallback": 0,
        "degenerate": 0,
        "shape_cap": 0,
        "corrected_atom": 0,
        "extreme_weight": 0,
        "h1_abs_m1": 0.0,
        "h2_abs_m2": 0.0,
        "h3_abs_m3": 0.0,
    }


def add_stats(stats, prepared, h):
    mode = prepared["mode"]
    stats["n"] += int(mode.numel())
    stats["mode_poisson"] += int((mode == MODE_POISSON).sum())
    stats["mode_nb"] += int((mode == MODE_NB).sum())
    stats["mode_twopois"] += int((mode == MODE_TWOPOIS).sum())
    for key in ("invalid", "fallback", "degenerate", "shape_cap", "corrected_atom", "extreme_weight"):
        stats[key] += int(prepared["flags"][key].sum())
    for j in range(3):
        requested = prepared["requested"][j]
        if requested is not None:
            stats[f"h{j + 1}_abs_m{j + 1}"] += float((prepared["effective"][j] - requested).abs().sum()) * float(h) ** (j + 1)


def finish_stats(stats):
    out = dict(stats)
    n = max(int(stats["n"]), 1)
    for key in ("mode_poisson", "mode_nb", "mode_twopois", "invalid", "fallback", "degenerate", "shape_cap", "corrected_atom", "extreme_weight"):
        out[key + "_fraction"] = float(stats[key]) / n
    numeric = [value for value in out.values() if isinstance(value, (float, np.floating))]
    out["diagnostics_finite"] = bool(numeric) and all(np.isfinite(value) for value in numeric)
    out["path_failure_count"] = int(stats.get("invalid", 0))
    return out


@torch.no_grad()
def generate(model, spec, kernel, steps, n, batch, gamma_max, power, gmin, device, collect, decoder="terminal_mean"):
    gammas = grid(steps, gamma_max, power, device)
    outs = []
    stats = new_stats()
    nonfinite = 0
    overflow = 0
    seen = 0
    left = int(n)
    while left > 0:
        b = min(int(batch), left)
        z = torch.zeros(b, 3, int(spec.get("size", 32)), int(spec.get("size", 32)), dtype=torch.float32, device=device)
        for i in range(int(steps)):
            gamma = gammas[i].expand(b)
            h = float(gammas[i + 1] - gammas[i])
            moms = predict_moments(model, z, gamma, spec, gmin)
            if kernel != "poisson" and len(moms) < 2:
                raise ValueError("nb and two-poisson need a second moment; a one-head model only supplies the mean")
            if kernel == "twopois" and len(moms) < 3:
                raise ValueError("two-poisson needs a third moment")
            prepared = prepare(
                kernel,
                moms[0],
                None if kernel == "poisson" else moms[1],
                None if kernel != "twopois" else moms[2],
                policy="fallback",
                max_shape=1e8,
            )
            if collect:
                add_stats(stats, prepared, h)
            increment = sample(prepared, h).reshape_as(z).to(dtype=z.dtype)
            z = z + increment
        gamma_last = gammas[-1].expand(b)
        if decoder == "terminal_mean":
            xhat = final_image(model, z, gamma_last, spec, gmin)
        elif decoder == "raw":
            xhat = z / gamma_last.view(-1, 1, 1, 1)
        else:
            raise ValueError(decoder)
        nonfinite += int((~torch.isfinite(xhat)).sum())
        overflow += int(((xhat < 0.0) | (xhat > 1.0)).sum())
        seen += int(xhat.numel())
        outs.append(xhat.detach().cpu())
        left -= b
    info = finish_stats(stats) if collect else None
    if info is not None:
        info["nonfinite_fraction"] = nonfinite / max(seen, 1)
        info["decoder_overflow_fraction"] = overflow / max(seen, 1)
    return torch.cat(outs, 0), info


def time_kernel(model, spec, kernel, steps, batch, gamma_max, power, gmin, device, decoder="terminal_mean"):
    seed_all(29001)
    generate(model, spec, kernel, steps, batch, batch, gamma_max, power, gmin, device, False, decoder)
    records = []
    peaks = []
    for repeat in range(3):
        seed_all(29002 + repeat)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        generate(model, spec, kernel, steps, batch * 2, batch, gamma_max, power, gmin, device, False, decoder)
        torch.cuda.synchronize(device)
        records.append(time.perf_counter() - t0)
        peaks.append(int(torch.cuda.max_memory_allocated(device)))
    return {
        "examples": int(batch * 2),
        "seconds": records,
        "median_seconds": float(np.median(records)),
        "median_examples_per_second": float((batch * 2) / np.median(records)),
        "peak_memory_bytes": peaks,
        "decoder": decoder,
        "actual_nfe": int(steps) + (1 if decoder == "terminal_mean" else 0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--gamma-max", type=float, default=100.0)
    p.add_argument("--power", type=float, default=2.0)
    p.add_argument("--sample-seed", type=int, default=10000)
    p.add_argument("--output", default=str(ROOT / "runs/audited_v1/b1_cifar_screen"))
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    ckpt = Path(args.checkpoint)
    checkpoint_sha = sha256_file(ckpt)
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    spec = blob["spec"]
    if int(spec.get("heads", 0)) < 3:
        raise SystemExit("three-head checkpoint required")
    legacy_gmin = 1e-4 * float(args.gamma_max)
    stored = (blob.get("conditioning") or {}).get("gmin")
    gmin = float(stored) if stored is not None else legacy_gmin
    config = {
        "schema_version": 1,
        "implementation_id": "audited_v1_reference_eigh",
        "dataset_protocol": "legacy_cifar60k_80_20",
        "checkpoint": str(ckpt),
        "checkpoint_sha256": checkpoint_sha,
        "gamma_max": float(args.gamma_max),
        "schedule": "quadratic",
        "power": float(args.power),
        "T": int(args.steps),
        "kernels": list(KERNELS),
        "decoder": "terminal_mean",
        "actual_nfe": int(args.steps) + 1,
        "n": int(args.n),
        "batch": int(args.batch),
        "sample_seed": int(args.sample_seed),
        "data_sha256": sha256_file(DATA),
        "reference_sha256": sha256_file(REF),
        "inception_sha256": sha256_file(INCEPT),
    }
    if abs(gmin - legacy_gmin) > 1e-12 * max(1.0, abs(legacy_gmin)):
        config["gmin"] = gmin
        config["gmin_source"] = "checkpoint"
    run_id = config_hash(config)
    dest = Path(args.output) / checkpoint_sha[:12] / f"T{args.steps}" / run_id[:12]
    if (dest / "completed.json").is_file():
        print(f"skip {dest}")
        return
    device = torch.device("cuda")
    model = CifarPoissonNet(int(spec["heads"]), gmin, int(spec.get("size", 32))).to(device)
    model.load_state_dict(blob["ema"])
    model.eval()
    net = FidInception(str(INCEPT)).to(device)
    mu, sigma = ref_stats(net, device, REF)
    results = {}
    dest.mkdir(parents=True, exist_ok=True)
    for index, kernel in enumerate(KERNELS):
        print(f"T={args.steps} {kernel} n={args.n}", flush=True)
        timing = time_kernel(model, spec, kernel, args.steps, args.batch, args.gamma_max, args.power, gmin, device)
        seed_all(args.sample_seed)
        raw, stats = generate(
            model,
            spec,
            kernel,
            args.steps,
            args.n,
            args.batch,
            args.gamma_max,
            args.power,
            gmin,
            device,
            True,
        )
        if not torch.isfinite(raw).all():
            raise RuntimeError(f"nonfinite output {kernel}")
        u8 = (clip_image(raw) * 255.0).round().to(torch.uint8)
        u8_np = u8.numpy()
        np.save(dest / f"grid64_{kernel}.npy", u8_np[:64])
        write_ppm(dest / f"grid64_{kernel}.ppm", u8_np[:64])
        feat = features(net, u8, device)
        score = frechet(feat.mean(0), np.cov(feat, rowvar=False), mu, sigma)
        results[kernel] = {
            "fid_smoke": score,
            "n": int(args.n),
            "sample_sha256": hashlib.sha256(u8_np.tobytes()).hexdigest(),
            "diagnostics": stats,
            "timing": timing,
            "brightness": brightness(u8_np),
        }
        atomic_json(dest / "progress.json", {"config": config, "results": results})
        print(json.dumps({"kernel": kernel, "fid_smoke": score, "fallback": stats["fallback_fraction"], "time": timing["median_seconds"]}, sort_keys=True), flush=True)
    payload = {
        "config": config,
        "run_id": run_id,
        "git": git_identity(),
        "environment": environment_identity(),
        "results": results,
    }
    atomic_json(dest / "config.json", config)
    atomic_json(dest / "metrics.json", payload)
    atomic_json(dest / "completed.json", {"run_id": run_id, "status": "completed"})
    print(json.dumps({"output": str(dest), "run_id": run_id}, sort_keys=True))


if __name__ == "__main__":
    main()
