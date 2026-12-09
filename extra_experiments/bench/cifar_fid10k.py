import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from bench.cifar_profile import DEFAULT_CKPT, KERNELS, generate, time_kernel
from bench.common import ROOT, atomic_json, config_hash, environment_identity, git_identity, seed_all, sha256_file
from cifar.fid_inception import FidInception
from cifar.model import CifarPoissonNet
from cifar.sample import clip_image
from cifar.screen_fid import features, frechet, ref_stats
from cifar.sys_run import brightness


DATA = Path("/home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz")
REF = ROOT / "experiments/cifar/focus/screen/cifar10_train_inception.npz"
INCEPT = Path("/home/tomsama/scratch/itdpdm/refs/weights-inception-2015-12-05-6726825d.pth")


def write_ppm(path, images):
    n = min(64, int(images.shape[0]))
    canvas = np.zeros((8 * 32, 8 * 32, 3), dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, 8)
        canvas[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32] = np.transpose(images[i], (1, 2, 0))
    with Path(path).open("wb") as f:
        f.write(f"P6\n{canvas.shape[1]} {canvas.shape[0]}\n255\n".encode())
        f.write(np.ascontiguousarray(canvas).tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--gamma-max", type=float, default=100.0)
    p.add_argument("--power", type=float, default=2.0)
    p.add_argument("--sample-seed", type=int, default=10000)
    p.add_argument("--kernels", default="poisson,nb,twopois")
    p.add_argument("--decoder", choices=("terminal_mean", "raw"), default="terminal_mean")
    p.add_argument("--output", default=str(ROOT / "runs/audited_v1/b2_cifar_fid10k"))
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    kernels = [k.strip() for k in args.kernels.split(",") if k.strip()]
    for kernel in kernels:
        if kernel not in KERNELS:
            raise SystemExit(f"unknown kernel {kernel}")
    ckpt = Path(args.checkpoint)
    checkpoint_sha = sha256_file(ckpt)
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    spec = blob["spec"]
    heads = int(spec.get("heads", 0))
    allowed = []
    skipped = []
    for kernel in kernels:
        need = {"poisson": 1, "nb": 2, "twopois": 3}[kernel]
        if heads >= need:
            allowed.append(kernel)
        else:
            skipped.append(kernel)
            print(f"skip {kernel}: checkpoint has {heads} heads", flush=True)
    if not allowed:
        raise SystemExit(f"checkpoint has {heads} heads and no usable kernel")
    config = {
        "schema_version": 1,
        "implementation_id": "audit_fix_v1",
        "dataset_protocol": "legacy_cifar60k_80_20",
        "checkpoint": str(ckpt),
        "checkpoint_sha256": checkpoint_sha,
        "gamma_max": float(args.gamma_max),
        "schedule": "quadratic" if float(args.power) == 2.0 else "constant",
        "power": float(args.power),
        "T": int(args.steps),
        "kernels": allowed,
        "kernels_requested": kernels,
        "kernels_skipped": skipped,
        "heads": heads,
        "decoder": "terminal_mean" if args.decoder == "terminal_mean" else "raw_count",
        "actual_nfe": int(args.steps) + (1 if args.decoder == "terminal_mean" else 0),
        "n": int(args.n),
        "batch": int(args.batch),
        "sample_seed": int(args.sample_seed),
        "data_sha256": sha256_file(DATA),
        "reference_sha256": sha256_file(REF),
        "inception_sha256": sha256_file(INCEPT),
        "metric": "fid10k_inception_legacy_train_ref",
    }
    legacy_gmin = 1e-4 * float(args.gamma_max)
    stored = (blob.get("conditioning") or {}).get("gmin")
    gmin = float(stored) if stored is not None else legacy_gmin
    if abs(gmin - legacy_gmin) > 1e-12 * max(1.0, abs(legacy_gmin)):
        config["gmin"] = gmin
        config["gmin_source"] = "checkpoint"
    kernels = allowed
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
    t_all = time.perf_counter()
    for kernel in kernels:
        print(f"fid10k T={args.steps} {kernel} n={args.n}", flush=True)
        timing = time_kernel(
            model, spec, kernel, args.steps, args.batch, args.gamma_max, args.power, gmin, device, args.decoder
        )
        seed_all(args.sample_seed)
        t0 = time.perf_counter()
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
            args.decoder,
        )
        sample_seconds = time.perf_counter() - t0
        diagnostics_finite = stats is None or stats.get("diagnostics_finite") is not False
        if not torch.isfinite(raw).all() or not diagnostics_finite or float((stats or {}).get("nonfinite_fraction") or 0.0) > 0.0:
            atomic_json(dest / f"{kernel}_failed.json", {
                "qualifies_for_main_result": False,
                "status": "failed_sampling",
                "reason": "nonfinite_path_or_diagnostics",
                "kernel": kernel,
                "diagnostics_finite": None if stats is None else bool(stats.get("diagnostics_finite")),
                "nonfinite_fraction": None if stats is None else stats.get("nonfinite_fraction"),
                "path_failure_count": None if stats is None else stats.get("path_failure_count"),
            })
            raise RuntimeError(f"nonfinite output {kernel}")
        u8 = (clip_image(raw) * 255.0).round().to(torch.uint8)
        u8_np = u8.numpy()
        np.save(dest / f"grid64_{kernel}.npy", u8_np[:64])
        write_ppm(dest / f"grid64_{kernel}.ppm", u8_np[:64])
        feat1 = features(net, u8[:1000], device)
        feat10 = features(net, u8, device)
        results[kernel] = {
            "fid1000": frechet(feat1.mean(0), np.cov(feat1, rowvar=False), mu, sigma),
            "fid10000": frechet(feat10.mean(0), np.cov(feat10, rowvar=False), mu, sigma),
            "n": int(args.n),
            "sample_sha256": hashlib.sha256(u8_np.tobytes()).hexdigest(),
            "diagnostics": stats,
            "timing": timing,
            "sample_wall_seconds": sample_seconds,
            "brightness": brightness(u8_np),
        }
        atomic_json(dest / "progress.json", {"config": config, "results": results})
        print(
            json.dumps(
                {
                    "kernel": kernel,
                    "fid1000": results[kernel]["fid1000"],
                    "fid10000": results[kernel]["fid10000"],
                    "fallback": stats["fallback_fraction"],
                    "sample_wall_seconds": sample_seconds,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        del raw, u8
        torch.cuda.empty_cache()
    payload = {
        "config": config,
        "run_id": run_id,
        "git": git_identity(),
        "environment": environment_identity(),
        "results": results,
        "runtime_seconds": time.perf_counter() - t_all,
    }
    atomic_json(dest / "config.json", config)
    atomic_json(dest / "metrics.json", payload)
    atomic_json(dest / "completed.json", {"run_id": run_id, "status": "completed"})
    print(json.dumps({"output": str(dest), "run_id": run_id}, sort_keys=True))


if __name__ == "__main__":
    main()
