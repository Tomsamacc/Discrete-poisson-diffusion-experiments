"""Poisson samples from a frozen-mean three-head model versus its mean parent.

Same seed and the same Poisson kernel. A difference means the frozen mean
path is not the mean-only network.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if _ROOT.name == "cifar":
    _ROOT = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from bench.cifar_profile import generate
from bench.common import seed_all
from cifar.model import CifarPoissonNet


def load(path, device, gamma_max):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    spec = blob["spec"]
    model = CifarPoissonNet(int(spec["heads"]), 1e-4 * float(gamma_max), int(spec.get("size", 32))).to(device)
    model.load_state_dict(blob["ema"])
    model.eval()
    return model, spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mean", required=True)
    parser.add_argument("--three-head", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seed", type=int, default=10000)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    mean_model, mean_spec = load(args.mean, device, 100.0)
    head_model, head_spec = load(args.three_head, device, 100.0)
    gmin = 1e-4 * 100.0
    seed_all(args.seed)
    mean_out, mean_info = generate(
        mean_model, mean_spec, "poisson", args.steps, args.n, 8, 100.0, 2.0, gmin, device, True, "terminal_mean"
    )
    seed_all(args.seed)
    head_out, head_info = generate(
        head_model, head_spec, "poisson", args.steps, args.n, 8, 100.0, 2.0, gmin, device, True, "terminal_mean"
    )
    diff = (mean_out - head_out).abs()
    payload = {
        "mean_checkpoint": args.mean,
        "three_head_checkpoint": args.three_head,
        "kernel": "poisson",
        "decoder": "terminal_mean",
        "steps": int(args.steps),
        "n": int(args.n),
        "seed": int(args.seed),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "mean_fallback_fraction": None if mean_info is None else mean_info.get("fallback_fraction"),
        "three_head_fallback_fraction": None if head_info is None else head_info.get("fallback_fraction"),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload) + "\n")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
