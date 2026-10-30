import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from loss.loss import full_bregman

ROOT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/scrna/fetus/pilot200")


class MeanNet(nn.Module):
    def __init__(self, d, hidden=256, layers=3):
        super().__init__()
        mods = []
        din = d + 1
        for _ in range(int(layers)):
            mods.append(nn.Linear(din, hidden))
            mods.append(nn.SiLU())
            din = hidden
        mods.append(nn.Linear(din, d))
        self.net = nn.Sequential(*mods)

    def forward(self, inp, log_lam):
        h = torch.cat([inp, log_lam.reshape(-1, 1)], dim=1)
        return torch.nn.functional.softplus(self.net(h))


def load_data():
    blob = np.load(ROOT / "data.npz")
    report = json.loads((ROOT / "e0_report.json").read_text())
    s = float(blob["s"])
    lam = report.get("lambda_max_for_median_count_10") or 100.0
    return (
        torch.from_numpy(blob["x_train"]).float(),
        torch.from_numpy(blob["x_val"]).float(),
        s,
        float(lam),
    )


def batch_input(y, lam, kind, lam_min):
    rate = (lam.view(-1, 1) * y.clamp_min(0)).clamp_min(0)
    z = torch.poisson(rate)
    log_lam = lam.clamp_min(lam_min).log()
    if kind == "log1p":
        inp = torch.log1p(z)
    elif kind == "z_over_lambda":
        inp = z / lam.view(-1, 1).clamp_min(lam_min)
    else:
        raise ValueError(kind)
    return inp, z, log_lam


def run_epoch(model, opt, loader, s, lbd, power, t_eps, kind, lam_min, device, train):
    model.train(train)
    total = 0.0
    n = 0
    for (x,) in loader:
        x = x.to(device)
        y = x / s
        u = torch.rand(x.shape[0], device=device) * (1.0 - t_eps) + t_eps
        lam = lbd * u.pow(power)
        inp, _z, log_lam = batch_input(y, lam, kind, lam_min)
        mu = model(inp, log_lam)
        loss = full_bregman(y.reshape(-1).double(), mu.reshape(-1).double()).mean()
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        total += float(loss.detach()) * x.shape[0]
        n += x.shape[0]
    return total / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", choices=("log1p", "z_over_lambda"), required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--power", type=float, default=2.0)
    p.add_argument("--t-eps", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    if not (ROOT / "data.npz").is_file():
        raise SystemExit("run scrna/e0_report.py first")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    xtr, xva, s, lbd = load_data()
    lam_min = max(1e-6, args.t_eps * lbd)
    out = ROOT / args.input
    out.mkdir(parents=True, exist_ok=True)
    if (out / "finished.json").is_file():
        print(f"already finished {out}", flush=True)
        return
    d = xtr.shape[1]
    model = MeanNet(d).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_loader = DataLoader(TensorDataset(xtr), batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(xva), batch_size=args.batch_size, shuffle=False)
    best = float("inf")
    bad = 0
    history = []
    reason = "epochs"
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, opt, train_loader, s, lbd, args.power, args.t_eps, args.input, lam_min, device, True)
        va = run_epoch(model, opt, val_loader, s, lbd, args.power, args.t_eps, args.input, lam_min, device, False)
        if va < best:
            best = va
            bad = 0
            torch.save({"model": model.state_dict(), "s": s, "lambda_max": lbd, "input": args.input, "d": d, "power": args.power}, out / "best.pt")
        else:
            bad += 1
        history.append({"epoch": epoch, "train": tr, "val": va, "bad": bad})
        print(f"epoch {epoch} train {tr:.6g} val {va:.6g} bad {bad}", flush=True)
        if bad >= args.patience:
            reason = "patience"
            break
    (out / "history.json").write_text(json.dumps(history) + "\n")
    (out / "finished.json").write_text(json.dumps({"reason": reason, "epoch": epoch, "best": best, "lambda_max": lbd, "s": s, "lambda_min": lam_min}) + "\n")
    print(f"finished {args.input} lambda_max={lbd:.6g} s={s:.6g}", flush=True)


if __name__ == "__main__":
    main()
