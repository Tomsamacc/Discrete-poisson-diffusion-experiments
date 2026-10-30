import hashlib
import json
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
from cifar.sample import _kernels, clip_image, generate, predict_moments
from cifar.screen_fid import features, frechet, ref_stats
from cifar.variants import A0_TIER1, tier1_rows

DATA = "/home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz"
INCEPT = "/home/tomsama/scratch/itdpdm/refs/weights-inception-2015-12-05-6726825d.pth"
REF = _ROOT / "experiments" / "cifar" / "focus" / "screen" / "cifar10_train_inception.npz"
OUT = _ROOT / "experiments" / "cifar" / "tier1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_ppm(path, images):
    n = min(64, int(images.shape[0]))
    side = 8
    canvas = np.zeros((side * 32, side * 32, 3), dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, side)
        canvas[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32] = np.transpose(images[i], (1, 2, 0))
    with open(path, "wb") as f:
        f.write(f"P6\n{canvas.shape[1]} {canvas.shape[0]}\n255\n".encode())
        f.write(np.ascontiguousarray(canvas).tobytes())


def stat(t):
    t = t.detach().float()
    return {
        "mean": float(t.mean()),
        "std": float(t.std()),
        "min": float(t.min()),
        "max": float(t.max()),
    }


def head_norm(sd, name):
    w = sd.get(name)
    if w is None:
        return None
    return {"l2": float(w.float().norm()), "max": float(w.abs().max()), "finite": bool(torch.isfinite(w).all())}


def main():
    index = int(sys.argv[1])
    group = sys.argv[2] if len(sys.argv) > 2 else "tier1"
    if group == "openm1":
        from cifar.variants import openm1_rows

        spec = openm1_rows()[index]
        root = _ROOT / "experiments" / "cifar" / "openm1"
    elif group == "link":
        from cifar.variants import cifar_link_rows

        spec = cifar_link_rows()[index]
        root = _ROOT / "experiments" / "cifar" / "link"
    else:
        spec = tier1_rows()[index]
        root = OUT
    a0_path = spec.get("init") or str(A0_TIER1)
    run = root / "s0" / spec["name"]
    ckpt = run / "best_ema.pt"
    if not ckpt.is_file():
        raise SystemExit(f"missing {ckpt}")
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = blob["ema"]
    digest = sha256(ckpt)
    old = sha256(a0_path)
    print(f"ckpt {ckpt}", flush=True)
    print(f"sha256 {digest}", flush=True)
    print(f"a0_sha256 {old}", flush=True)
    print("heads", {k: head_norm(sd, k) for k in ("heads.0.weight", "heads.1.weight", "heads.2.weight")}, flush=True)
    if digest == old:
        raise SystemExit("checkpoint hash equals A0")
    finite = all(torch.isfinite(v).all() for v in sd.values() if torch.is_floating_point(v))
    _xtr, xva = load_split(DATA)
    x = xva[:4].to(device)
    torch.manual_seed(0)
    z, gamma = q_sample(x, torch.full((4,), 0.5, device=device), 100.0)
    gmin = 0.01
    model = CifarPoissonNet(int(spec["heads"]), gmin, int(spec.get("size", 32))).to(device)
    model.load_state_dict(sd)
    model.eval()
    a0_blob = torch.load(a0_path, map_location="cpu", weights_only=False)
    a0 = CifarPoissonNet(1, gmin).to(device)
    a0.load_state_dict(a0_blob["ema"])
    a0.eval()
    with torch.no_grad():
        moms = predict_moments(model, z, gamma, spec, gmin)
        a0_m = predict_moments(a0, z, gamma, a0_blob["spec"], gmin)[0]
    moment_stats = [stat(m) for m in moms]
    m1_gap = float((moms[0] - a0_m.reshape_as(moms[0])).abs().max())
    print("fixed_m", moment_stats, "m1_vs_a0", m1_gap, flush=True)
    kern = _kernels()
    gammas = kern.make_gammas("quad", 100, 0.0, 100.0, device, power=2.0)
    route = []
    zz = z[:1]
    for step in range(3):
        g = gammas[step].expand(zz.shape[0])
        h = float((gammas[step + 1] - gammas[step]).item())
        moms_s = predict_moments(model, zz, g, spec, gmin)
        drawn = {}
        for kernel in ("poisson", "nb", "twopois"):
            if kernel == "nb" and len(moms_s) < 2:
                continue
            if kernel == "twopois" and len(moms_s) < 3:
                continue
            torch.manual_seed(0)
            out = kern.step_from_moments(zz.reshape(-1, 1), h, kernel, moms_s)
            drawn[kernel] = out - zz.reshape(-1, 1)
        row = {"step": step, "h": h, "n_mom": len(moms_s)}
        if "nb" in drawn:
            row["pois_eq_nb"] = bool(torch.equal(drawn["poisson"], drawn["nb"]))
            v = moms_s[1] - moms_s[0] * moms_s[0]
            row["v_le_0"] = float((v <= 0).float().mean())
            row["v_p50"] = float(v.median())
        if "twopois" in drawn:
            row["pois_eq_twopois"] = bool(torch.equal(drawn["poisson"], drawn["twopois"]))
        route.append(row)
        print("route", row, flush=True)
    kernels = ("poisson", "nb") if int(spec["heads"]) == 2 else ("poisson", "nb", "twopois")
    fid = {}
    grids = {}
    net = None
    mu = sigma = None
    for kernel in kernels:
        torch.manual_seed(0)
        xhat, stats = generate(model, spec, 64, kernel, 100, 100.0, gmin, device, batch=16)
        raw = xhat.float()
        shown = clip_image(raw)
        u8 = (shown * 255.0).round().to(torch.uint8).cpu()
        digest_g = hashlib.sha256(u8.numpy().tobytes()).hexdigest()
        np.save(run / f"grid64_{kernel}.npy", u8.numpy())
        write_ppm(run / f"grid64_{kernel}.ppm", u8.numpy())
        flat = bool(torch.equal(u8[0], u8[1])) and float(u8.float().std()) < 1.0
        grids[kernel] = {
            "sha256": digest_g,
            "before": stat(raw),
            "uint8_std": float(u8.float().std()),
            "clip_hi": float((raw > 1).float().mean()),
            "clip_lo": float((raw < 0).float().mean()),
            "flat": flat,
            "sample": stats,
        }
        print(kernel, "grid", grids[kernel]["sha256"], "flat", flat, "std", grids[kernel]["uint8_std"], flush=True)
        if flat or not finite:
            fid[kernel] = None
            continue
        torch.manual_seed(0)
        xhat, stats = generate(model, spec, 1000, kernel, 100, 100.0, gmin, device, batch=16)
        u8 = (clip_image(xhat) * 255.0).round().to(torch.uint8)
        if net is None:
            net = FidInception(INCEPT).to(device)
            mu, sigma = ref_stats(net, device, REF)
        feat = features(net, u8, device)
        score = frechet(feat.mean(0), np.cov(feat, rowvar=False), mu, sigma)
        fid[kernel] = {"fid": score, "n": 1000, "sha256": hashlib.sha256(u8.cpu().numpy().tobytes()).hexdigest()}
        print(kernel, "fid1000", score, flush=True)
    payload = {
        "name": spec["name"],
        "ckpt": str(ckpt),
        "sha256": digest,
        "a0_sha256": old,
        "finite": finite,
        "m1_vs_a0": m1_gap,
        "moments": moment_stats,
        "route": route,
        "grids": grids,
        "fid1000": fid,
    }
    (run / "check.json").write_text(json.dumps(payload) + "\n")
    print("wrote", run / "check.json", flush=True)


if __name__ == "__main__":
    main()
