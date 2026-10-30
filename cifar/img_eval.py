import hashlib
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch

from cifar.c100_eval import A0_SCHEDULES, HEAD_SCHEDULES, kernels_for, terminal
from cifar.fid_inception import FidInception
from cifar.losses import load_split
from cifar.model import CifarPoissonNet
from cifar.sample import clip_image, generate
from cifar.screen_fid import features, frechet
from cifar.sys_run import brightness

INCEPT = "/home/tomsama/scratch/itdpdm/refs/weights-inception-2015-12-05-6726825d.pth"
SETS = {
    "tiny": {
        "data": "/home/tomsama/scratch/itdpdm/datasets/tinyimagenet/split_80_20.npz",
        "official": "/home/tomsama/scratch/itdpdm/datasets/tinyimagenet/official_train.npz",
        "ref": _ROOT / "experiments" / "tiny" / "train_inception.npz",
    },
    "celeba": {
        "data": "/home/tomsama/scratch/itdpdm/datasets/celeba64/split_80_20.npz",
        "official": "/home/tomsama/scratch/itdpdm/datasets/celeba64/official_train.npz",
        "ref": _ROOT / "experiments" / "celeba" / "train_inception.npz",
    },
}


def write_ppm(path, images):
    n = min(64, int(images.shape[0]))
    hw = int(images.shape[-1])
    side = 8
    canvas = np.zeros((side * hw, side * hw, 3), dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, side)
        canvas[r * hw : (r + 1) * hw, c * hw : (c + 1) * hw] = np.transpose(images[i], (1, 2, 0))
    with open(path, "wb") as f:
        f.write(f"P6\n{canvas.shape[1]} {canvas.shape[0]}\n255\n".encode())
        f.write(np.ascontiguousarray(canvas).tobytes())


def ref_mu_sigma(net, device, spec):
    cache = spec["ref"]
    if cache.is_file():
        blob = np.load(cache)
        return blob["mu"], blob["sigma"]
    raw = np.asarray(np.load(spec["official"])["x_train"], dtype=np.uint8)
    if raw.ndim == 4 and raw.shape[-1] == 3:
        raw = np.transpose(raw, (0, 3, 1, 2))
    images = torch.from_numpy(np.ascontiguousarray(raw))
    feat = features(net, images, device)
    mu = feat.mean(axis=0)
    sigma = np.cov(feat, rowvar=False)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, mu=mu, sigma=sigma)
    return mu, sigma


def eval_run(run, gamma, schedules, meta):
    run = Path(run)
    ckpt = run / "best_ema.pt"
    if not ckpt.is_file():
        raise SystemExit(f"missing {ckpt}")
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    spec = blob["spec"]
    gmin = 1e-4 * float(gamma)
    _xtr, xva = load_split(meta["data"])
    net = FidInception(INCEPT).to(device)
    mu, sigma = ref_mu_sigma(net, device, meta)
    del net
    torch.cuda.empty_cache()
    model = CifarPoissonNet(int(spec["heads"]), gmin, int(spec.get("size", 64))).to(device)
    model.load_state_dict(blob["ema"])
    model.eval()
    term = terminal(model, spec, xva, float(gamma), device)
    gen_batch = 2 if int(spec.get("size", 64)) >= 64 else 8
    pending = []
    for power, steps in schedules:
        dest = run / "sched" / f"p{int(power)}_T{int(steps)}"
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / "fid.json"
        if out.is_file() and json.loads(out.read_text()).get("fid", {}).get("poisson", {}).get("fid10000"):
            print(f"skip {dest}", flush=True)
            continue
        packed = {}
        for kernel in kernels_for(spec["heads"]):
            torch.manual_seed(0)
            xhat, stats = generate(
                model, spec, 10000, kernel, int(steps), float(gamma), gmin, device, batch=gen_batch, power=float(power)
            )
            raw = xhat.float()
            u8 = (clip_image(raw) * 255.0).round().to(torch.uint8)
            u8_np = u8.cpu().numpy()
            np.save(dest / f"grid64_{kernel}.npy", u8_np[:64])
            write_ppm(dest / f"grid64_{kernel}.ppm", u8_np[:64])
            packed[kernel] = {
                "u8": u8_np,
                "clip_hi": float((raw > 1).float().mean()),
                "clip_lo": float((raw < 0).float().mean()),
                "sample": stats,
            }
            del xhat, raw, u8
            torch.cuda.empty_cache()
        pending.append((dest, out, packed))
    del model
    torch.cuda.empty_cache()
    net = FidInception(INCEPT).to(device)
    for dest, out, packed in pending:
        scores = {}
        bright = {}
        power = int(dest.name.split("_")[0][1:])
        steps = int(dest.name.split("_")[1][1:])
        for kernel, item in packed.items():
            u8_np = item["u8"]
            u8 = torch.from_numpy(u8_np)
            feat1 = features(net, u8[:1000], device)
            feat10 = features(net, u8, device)
            scores[kernel] = {
                "fid1000": frechet(feat1.mean(0), np.cov(feat1, rowvar=False), mu, sigma),
                "fid10000": frechet(feat10.mean(0), np.cov(feat10, rowvar=False), mu, sigma),
                "sha256": hashlib.sha256(u8_np.tobytes()).hexdigest(),
                "clip_hi": item["clip_hi"],
                "clip_lo": item["clip_lo"],
                "sample": item["sample"],
            }
            bright[kernel] = brightness(u8_np)
            print(
                f"{meta['name']} g{gamma} p{power} T{steps} {kernel} "
                f"fid1k {scores[kernel]['fid1000']:.4f} fid10k {scores[kernel]['fid10000']:.4f}",
                flush=True,
            )
        payload = {
            "dataset": meta["name"],
            "gamma_max": int(gamma),
            "p": int(power),
            "T": int(steps),
            "ckpt": str(ckpt),
            "terminal": term,
            "fid": scores,
            "brightness": bright,
        }
        out.write_text(json.dumps(payload) + "\n")


def _run_dir(data, kind, gamma, index):
    os.environ["IMG_DATA"] = data
    os.environ["IMG_GAMMA"] = str(gamma)
    base = _ROOT / "experiments" / data
    if kind == "a0":
        return base / f"g{gamma}" / "s0" / "a0_bounded", A0_SCHEDULES[int(gamma)]
    if kind == "match":
        tag = os.environ["MATCH_TAG"]
        power = int(os.environ["MATCH_POWER"])
        return base / f"g{gamma}_{tag}" / "s0" / "a0_bounded", ((power, 100),)
    if kind == "matchhi":
        tag = os.environ["MATCH_TAG"]
        power = int(os.environ["MATCH_POWER"])
        if int(gamma) == 200 and power == 2:
            sched = ((2, 100), (2, 200))
        elif int(gamma) == 200 and power == 3:
            sched = ((3, 100), (3, 300))
        elif int(gamma) == 400 and power == 2:
            sched = ((2, 100), (2, 400))
        elif int(gamma) == 400 and power == 3:
            sched = ((3, 100), (3, 600))
        else:
            raise SystemExit(f"matchhi {gamma} {power}")
        return base / f"g{gamma}_{tag}" / "s0" / "a0_bounded", sched
    if kind == "eq":
        from cifar.variants import img_eq_rows

        name = img_eq_rows()[int(index)]["name"]
        tag = os.environ["EQ_TAG"]
        power = int(os.environ["EVAL_POWER"])
        return base / "g100" / tag / "s0" / name, ((power, 100),)
    from cifar.variants import img_frozen_rows, img_l1_rows, img_link_rows, img_matchh_rows, img_open_rows, img_sg_rows

    table = {
        "head": (img_frozen_rows, "heads"),
        "open": (img_open_rows, "openm1"),
        "link": (img_link_rows, "link"),
        "l1": (img_l1_rows, "m1l1"),
        "sg": (img_sg_rows, "vssg"),
        "matchh": (img_matchh_rows, None),
    }
    fn, leaf = table[kind]
    name = fn()[int(index)]["name"]
    if kind == "matchh":
        return base / "g100_trainp3" / "matchh" / "s0" / name, HEAD_SCHEDULES
    return base / f"g{gamma}" / leaf / "s0" / name, HEAD_SCHEDULES


def main():
    data = sys.argv[1]
    kind = sys.argv[2]
    gamma = int(sys.argv[3])
    index = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    meta = dict(SETS[data])
    meta["name"] = data
    run, sched = _run_dir(data, kind, gamma, index)
    eval_run(run, gamma, sched, meta)


if __name__ == "__main__":
    main()
