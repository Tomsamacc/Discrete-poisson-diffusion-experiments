"""Record h*a1 and the sampled increment around a large count state.

Does not decide why a previous path's z plateaued. That path's increments were not saved.
"""

import json
from pathlib import Path

import numpy as np
import torch

from bench.kernels import prepare, sample
from bench.train_count_matrix import MomentMLP, exposure


CKPT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/runs/audited_v1/e_later/20newsgroups/s0/checkpoint.pt")
OUT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/runs/audited_v1/count_stability_phase0/stall_probe.json")


def ulp_float32(value):
    current = np.float32(value)
    nxt = np.nextafter(current, np.float32(np.inf))
    return float(nxt - current)


def poisson_behavior():
    rows = []
    for rate in (1e6, 1e11, 1e15, 1e18, 1e20, 1e23, 1e30):
        raw = torch.tensor([rate], dtype=torch.float64)
        try:
            drawn = torch.poisson(raw)
            rows.append({
                "rate": rate,
                "draw": None if not bool(torch.isfinite(drawn).all()) else float(drawn),
                "finite": bool(torch.isfinite(drawn).all()),
                "dtype": str(drawn.dtype),
            })
        except Exception as exc:
            rows.append({"rate": rate, "error": f"{type(exc).__name__}: {exc}"})
    additions = []
    base = torch.tensor([np.float32(1.1620584462336655e18)], dtype=torch.float32)
    for inc in (1e11, 1e12, 1e15, 1e18, 1e20, 1e23):
        added = base + torch.tensor([inc], dtype=torch.float64).to(torch.float32)
        additions.append({
            "increment": inc,
            "result": float(added),
            "changed": bool(added.item() != base.item()),
            "base_ulp": ulp_float32(base.item()),
        })
    return {"poisson_draws": rows, "float32_addition_to_1p162e18": additions, "ulp_at_1p162e18": ulp_float32(1.1620584462336655e18)}


def live_path(steps=40):
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = MomentMLP(int(blob["dim"]), 128)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    generator = torch.Generator()
    generator.manual_seed(20261202)
    z = torch.zeros(1, int(blob["dim"]))
    gammas = exposure(100, 100.0, torch.device("cpu"))
    rows = []
    with torch.no_grad():
        for i in range(int(steps)):
            h = float(gammas[i + 1] - gammas[i])
            t = (gammas[i] / 100.0).clamp(0.0, 1.0).reshape(1)
            pred, _, _ = model(z, t)
            prepared = prepare("poisson", pred, policy="fallback", max_shape=1e8)
            rate = prepared["params"]["mean"] * h
            increment = sample(prepared, h, generator=generator)
            a1_at = int(pred.argmax())
            z_at = int(z.argmax()) if float(z.max()) > 0 else a1_at
            before = z.clone()
            updated = before + increment.to(dtype=before.dtype)
            rows.append({
                "step": i + 1,
                "h": h,
                "prediction_dtype": str(pred.dtype),
                "state_dtype": str(z.dtype),
                "rate_dtype": str(rate.dtype),
                "increment_dtype": str(increment.dtype),
                "a1_is_sampling_prediction": True,
                "terminal_decoder_called": False,
                "rate_cap_in_sample": "clamp_min(0) only",
                "a1_argmax": a1_at,
                "z_argmax": z_at,
                "same_coordinate": a1_at == z_at,
                "a1_at_a1_argmax": float(pred[0, a1_at]),
                "h_a1_at_a1_argmax": float(rate[a1_at]),
                "increment_at_a1_argmax": float(increment[0, a1_at]),
                "z_before_at_a1_argmax": float(before[0, a1_at]),
                "z_after_at_a1_argmax": float(updated[0, a1_at]),
                "a1_at_z_argmax": float(pred[0, z_at]),
                "h_a1_at_z_argmax": float(rate[z_at]),
                "increment_at_z_argmax": float(increment[0, z_at]),
                "z_before_at_z_argmax": float(before[0, z_at]),
                "z_after_at_z_argmax": float(updated[0, z_at]),
                "z_changed_at_z_argmax": bool(updated[0, z_at] != before[0, z_at]),
                "ulp_z_argmax": ulp_float32(before[0, z_at].item()) if float(before[0, z_at]) > 0 else 0.0,
            })
            z = updated
            if not bool(torch.isfinite(z).all() and torch.isfinite(pred).all()):
                rows[-1]["stopped_nonfinite"] = True
                break
    return rows


def main():
    payload = {
        "status": "unconfirmed",
        "previous_trace_increments_were_not_saved": True,
        "code_path": poisson_behavior(),
        "new_seeded_path": live_path(40),
    }
    OUT.write_text(json.dumps(payload, indent=2))
    interesting = [
        row for row in payload["new_seeded_path"]
        if row["step"] in (1, 20, 28, 29, 30, 35, 40) or not row["z_changed_at_z_argmax"]
    ]
    print(json.dumps({"ulp": payload["code_path"]["ulp_at_1p162e18"], "poisson": payload["code_path"]["poisson_draws"], "rows": interesting}, indent=2))


if __name__ == "__main__":
    main()
