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

from cifar.fid_inception import FidInception
from cifar.losses import load_split, q_sample
from cifar.model import CifarPoissonNet
from cifar.sample import clip_image, generate
from cifar.screen_fid import features, frechet
from cifar.sys_run import brightness

DATA = "/home/tomsama/scratch/itdpdm/datasets/cifar100/split_80_20.npz"
OFFICIAL = "/home/tomsama/scratch/itdpdm/datasets/cifar100/official_split.npz"
INCEPT = "/home/tomsama/scratch/itdpdm/refs/weights-inception-2015-12-05-6726825d.pth"
REF = _ROOT / "experiments" / "cifar100" / "cifar100_train_inception.npz"
A0_SCHEDULES = {
    100: ((2, 100), (3, 100), (2, 200), (3, 200)),
    200: ((2, 100), (3, 100), (2, 200), (3, 200), (3, 300)),
    400: ((2, 100), (3, 100), (2, 200), (3, 200), (2, 400), (3, 600)),
    800: ((2, 100), (3, 100), (2, 200), (3, 200)),
}
HEAD_SCHEDULES = ((2, 100), (3, 100), (2, 200), (3, 200))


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


def train_u8():
    blob = np.load(OFFICIAL)
    raw = np.asarray(blob["x_train"], dtype=np.uint8)
    if raw.ndim == 4 and raw.shape[-1] == 3:
        raw = np.transpose(raw, (0, 3, 1, 2))
    return torch.from_numpy(np.ascontiguousarray(raw))


def ref_mu_sigma(net, device):
    if REF.is_file():
        blob = np.load(REF)
        return blob["mu"], blob["sigma"]
    feat = features(net, train_u8(), device)
    mu = feat.mean(axis=0)
    sigma = np.cov(feat, rowvar=False)
    REF.parent.mkdir(parents=True, exist_ok=True)
    np.savez(REF, mu=mu, sigma=sigma)
    return mu, sigma


def terminal(model, spec, x, gamma, device):
    from loss.loss import full_bregman as bregman

    total = 0.0
    mae = 0.0
    sse = 0.0
    seen = 0
    link = spec["link"]
    step = 4 if int(x.shape[-1]) >= 64 else 64
    for i in range(0, int(x.shape[0]), step):
        batch = x[i : i + step].to(device)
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
        "terminal_rmse": float(mse ** 0.5),
        "terminal_psnr": psnr,
    }


def kernels_for(heads):
    if int(heads) <= 1:
        return ("poisson",)
    if int(heads) == 2:
        return ("poisson", "nb")
    return ("poisson", "nb", "twopois")


def eval_run(run, gamma, schedules):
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
    model = CifarPoissonNet(int(spec["heads"]), gmin, int(spec.get("size", 32))).to(device)
    model.load_state_dict(blob["ema"])
    model.eval()
    _xtr, xva = load_split(DATA)
    term = terminal(model, spec, xva, float(gamma), device)
    net = FidInception(INCEPT).to(device)
    mu, sigma = ref_mu_sigma(net, device)
    for power, steps in schedules:
        dest = run / "sched" / f"p{int(power)}_T{int(steps)}"
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / "fid.json"
        if out.is_file():
            prev = json.loads(out.read_text())
            fid = prev.get("fid") if isinstance(prev.get("fid"), dict) else {}
            pois = fid.get("poisson") if isinstance(fid, dict) else None
            done = prev.get("fid10000") is not None or (isinstance(pois, dict) and pois.get("fid10000") is not None)
            if done:
                print(f"skip {dest}", flush=True)
                continue
        scores = {}
        bright = {}
        for kernel in kernels_for(spec["heads"]):
            torch.manual_seed(0)
            xhat, stats = generate(
                model, spec, 10000, kernel, int(steps), float(gamma), gmin, device, batch=16, power=float(power)
            )
            raw = xhat.float()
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
                f"g{gamma} p{power} T{steps} {kernel} fid1k {scores[kernel]['fid1000']:.4f} fid10k {scores[kernel]['fid10000']:.4f}",
                flush=True,
            )
            del xhat, raw, u8
            torch.cuda.empty_cache()
        payload = {
            "dataset": "cifar100",
            "gamma_max": int(gamma),
            "p": int(power),
            "T": int(steps),
            "ckpt": str(ckpt),
            "sha256": sha256(ckpt),
            "terminal": term,
            "fid": scores,
            "brightness": bright,
        }
        out.write_text(json.dumps(payload) + "\n")


def main():
    kind = sys.argv[1]
    gamma = int(sys.argv[2])
    if kind == "a0":
        run = _ROOT / "experiments" / "cifar100" / f"g{gamma}" / "s0" / "a0_bounded"
        eval_run(run, gamma, A0_SCHEDULES[gamma])
        return
    if kind == "open":
        from cifar.variants import c100_open_rows

        name = c100_open_rows()[int(sys.argv[3])]["name"]
        run = _ROOT / "experiments" / "cifar100" / f"g{gamma}" / "openm1" / "s0" / name
        eval_run(run, gamma, HEAD_SCHEDULES)
        return
    if kind == "link":
        from cifar.variants import c100_link_rows

        os.environ["C100_GAMMA"] = str(gamma)
        name = c100_link_rows()[int(sys.argv[3])]["name"]
        run = _ROOT / "experiments" / "cifar100" / f"g{gamma}" / "link" / "s0" / name
        eval_run(run, gamma, HEAD_SCHEDULES)
        return
    if kind == "head":
        from cifar.variants import c100_rows

        name = c100_rows()[int(sys.argv[3])]["name"]
        run = _ROOT / "experiments" / "cifar100" / f"g{gamma}" / "heads" / "s0" / name
        eval_run(run, gamma, HEAD_SCHEDULES)
        return
    if kind == "l1":
        from cifar.variants import c100_l1_rows

        os.environ["C100_GAMMA"] = str(gamma)
        name = c100_l1_rows()[int(sys.argv[3])]["name"]
        run = _ROOT / "experiments" / "cifar100" / f"g{gamma}" / "m1l1" / "s0" / name
        eval_run(run, gamma, HEAD_SCHEDULES)
        return
    if kind == "sg":
        from cifar.variants import c100_sg_rows

        os.environ["C100_GAMMA"] = str(gamma)
        name = c100_sg_rows()[int(sys.argv[3])]["name"]
        run = _ROOT / "experiments" / "cifar100" / f"g{gamma}" / "vssg" / "s0" / name
        eval_run(run, gamma, HEAD_SCHEDULES)
        return
    if kind == "matchh":
        from cifar.variants import c100_matchh_rows

        name = c100_matchh_rows()[int(sys.argv[3])]["name"]
        run = _ROOT / "experiments" / "cifar100" / "g100_trainp3" / "matchh" / "s0" / name
        eval_run(run, gamma, HEAD_SCHEDULES)
        return
    if kind == "free":
        from cifar.variants import c100_free_rows

        os.environ["C100_GAMMA"] = str(gamma)
        name = c100_free_rows()[int(sys.argv[3])]["name"]
        run = _ROOT / "experiments" / "cifar100" / f"g{gamma}" / "free" / "s0" / name
        eval_run(run, gamma, HEAD_SCHEDULES)
        return
    if kind == "eq":
        from cifar.variants import c100_eq_rows

        os.environ["C100_GAMMA"] = str(gamma)
        name = c100_eq_rows()[int(sys.argv[3])]["name"]
        power = int(sys.argv[4])
        tag = sys.argv[5]
        run = _ROOT / "experiments" / "cifar100" / f"g{gamma}" / tag / "s0" / name
        eval_run(run, gamma, [(power, 100)])
        return
    raise SystemExit(kind)


if __name__ == "__main__":
    main()
