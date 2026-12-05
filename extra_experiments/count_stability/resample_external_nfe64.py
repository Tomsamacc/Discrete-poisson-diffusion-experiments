"""Replay the saved Count-FM sampling call for one small NFE=64 batch.

Does not rewrite checkpoints or metrics.
"""

import json
from pathlib import Path

import torch

from bench.count2d_matched import install_ot_stub
from bench.train_external_counts import build_net


ROOT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/runs/audited_v1/e_external")
OUT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/runs/audited_v1/count_stability_phase0/external_nfe64_resample.json")


def replay(dataset, dim, n=2, nfe=64):
    install_ot_stub()
    from count_fm.sampling import sample_euler

    blob = torch.load(ROOT / dataset / "s0" / "checkpoint.pt", map_location="cpu", weights_only=False)
    net, backbone, build_x0, build_lam0 = build_net(dataset, dim, torch.device("cpu"))
    net.load_state_dict(blob["state_dict"])
    net.eval()
    c_max = int(blob["c_max"])
    torch.manual_seed(20261202)
    source = torch.randint(0, c_max + 1, (n, dim)).float()
    generated, _traj = sample_euler(
        net, n_step=nfe, x0=source, device=torch.device("cpu"), separate_heads=False
    )
    terminal = torch.round(generated.float()).clamp_min(0)
    return {
        "dataset": dataset,
        "checkpoint_keys": sorted(k for k in blob.keys() if k != "state_dict"),
        "checkpoint_x0_mode": blob.get("x0_mode"),
        "checkpoint_c_max": c_max,
        "checkpoint_lam0": blob.get("lam0", blob.get("lam0_train")),
        "build_net_x0_mode": build_x0,
        "build_net_lam0": build_lam0,
        "sampling_call": "torch.randint(0, C_max + 1); count_fm.sampling.sample_euler",
        "sampler": "count_fm.sampling.sample_euler",
        "sampler_doc": "First-order local unit-jump sampling",
        "nfe": nfe,
        "n": n,
        "scale_multiplied": False,
        "postprocess": "torch.round(generated).clamp_min(0)",
        "source_total": [float(v) for v in source.sum(1)],
        "terminal_total": [float(v) for v in terminal.sum(1)],
        "source_total_mean": float(source.sum(1).mean()),
        "terminal_total_mean": float(terminal.sum(1).mean()),
        "mean_abs_coord_change": float((terminal - source).abs().mean()),
        "max_abs_coord_change": float((terminal - source).abs().max()),
        "fraction_coords_within_nfe": float(((terminal - source).abs() <= nfe).float().mean()),
    }


def main():
    rows = [
        replay("dentate_gyrus", 13913),
        replay("onek1k", 3000),
    ]
    OUT.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
