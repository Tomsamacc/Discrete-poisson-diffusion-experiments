import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cifar.ddpm_sched import corrupt, snr_grid
from cifar.losses import load_split
from cifar.model import CifarPoissonNet
from cifar.train import ema_copy, ema_update, save_ema, set_seed

def sample_snr(n, lbd, power, t_eps, device):
    u = torch.rand(n, device=device) * (1.0 - float(t_eps)) + float(t_eps)
    return float(lbd) * u.pow(float(power))


def train_epoch(model, ema, opt, loader, lbd, power, t_eps, device):
    model.train()
    total = 0.0
    n = 0
    gmin = float(t_eps) * float(lbd)
    for (x,) in loader:
        x = x.to(device, non_blocking=True)
        snr = sample_snr(x.shape[0], lbd, power, t_eps, device).clamp_min(gmin)
        z, eps, a, s = corrupt(x, snr)
        xhat = model.forward_x0(z, snr)
        eps_hat = (z - a * xhat) / s
        loss = (eps_hat - eps).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema_update(ema, model, 0.9999)
        total += float(loss.detach()) * int(x.shape[0])
        n += int(x.shape[0])
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, lbd, power, t_eps, device):
    was = model.training
    model.eval()
    total = 0.0
    n = 0
    gmin = float(t_eps) * float(lbd)
    for (x,) in loader:
        x = x.to(device, non_blocking=True)
        snr = sample_snr(x.shape[0], lbd, power, t_eps, device).clamp_min(gmin)
        z, eps, a, s = corrupt(x, snr)
        xhat = model.forward_x0(z, snr)
        eps_hat = (z - a * xhat) / s
        loss = (eps_hat - eps).square().mean()
        total += float(loss) * int(x.shape[0])
        n += int(x.shape[0])
    if was:
        model.train()
    return total / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lbd", type=float, default=100.0)
    p.add_argument("--power", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--t-eps", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=32)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "finished.json").is_file():
        print(f"already finished {out}", flush=True)
        return
    xtr, xva = load_split(args.data)
    train_loader = DataLoader(TensorDataset(xtr), batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(xva), batch_size=args.batch_size, shuffle=False)
    gmin = float(args.t_eps) * float(args.lbd)
    spec = {
        "family": "ddpm",
        "param": "x0",
        "heads": 1,
        "link": "bounded",
        "size": int(args.size),
        "lbd": float(args.lbd),
        "power": float(args.power),
        "steps": int(args.steps),
        "weight": "equal",
        "cons": "none",
    }
    model = CifarPoissonNet(1, gmin, args.size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    latest = out / "latest.pt"
    start = 1
    best = float("inf")
    bad = 0
    if latest.is_file():
        blob = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        ema = CifarPoissonNet(1, gmin, args.size).to(device)
        ema.load_state_dict(blob["ema"])
        start = int(blob["epoch"]) + 1
        best = float(blob["best"])
        bad = int(blob["bad"])
    else:
        ema = ema_copy(model)
    grid = snr_grid(args.steps, args.lbd, args.power, args.t_eps, "cpu")
    ab = (grid / (1.0 + grid)).tolist()
    (out / "schedule.json").write_text(json.dumps({"snr": grid.tolist(), "alpha_bar": ab, "power": args.power, "lbd": args.lbd}) + "\n")
    history = []
    reason = "epochs"
    for epoch in range(start, args.epochs + 1):
        tr = train_epoch(model, ema, opt, train_loader, args.lbd, args.power, args.t_eps, device)
        torch.save(
            {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "best": best, "bad": bad, "spec": spec},
            latest,
        )
        if epoch % int(args.val_every) != 0 and epoch != args.epochs:
            print(f"epoch {epoch} train {tr:.6g}", flush=True)
            continue
        val = evaluate(ema, val_loader, args.lbd, args.power, args.t_eps, device)
        if val < best:
            best = val
            bad = 0
            save_ema(out / "best_ema.pt", ema, epoch, val, spec)
        else:
            bad += 1
        history.append({"epoch": epoch, "train": tr, "val": val, "bad": bad, "best": best})
        (out / "history.json").write_text(json.dumps(history) + "\n")
        print(f"epoch {epoch} train {tr:.6g} val {val:.6g} bad {bad} best {best:.6g}", flush=True)
        if bad >= int(args.patience):
            reason = "patience"
            break
    (out / "finished.json").write_text(json.dumps({"reason": reason, "epoch": epoch, "best": best}) + "\n")
    print(f"finished reason={reason} epoch={epoch} best={best:.6g}", flush=True)


if __name__ == "__main__":
    main()
