"""Generation and Poisson-denoising rollouts. The shift happens before the adapter."""

import time

import numpy as np
import torch

from mpdm_kernel.step import increment


def rollout(model, kind, gamma_grid, number, shape, adapter, generator, y=None, exposure=0.0, device="cpu"):
    model.eval()
    grid = np.asarray(gamma_grid, dtype=np.float64)
    state = torch.zeros((int(number),) + tuple(shape), device=device)
    observation = None if y is None else torch.as_tensor(y, dtype=state.dtype, device=device)
    if observation is not None and observation.shape[0] == 1 and state.shape[0] != 1:
        observation = observation.expand(state.shape[0], *observation.shape[1:])
    added = float(exposure)
    last = None
    failed = torch.zeros(state.shape[0], dtype=torch.bool, device=device)
    summary = {"limit": 0, "float_fix": 0, "infeasible": 0, "max_abs_mean_error": 0.0, "steps": []}
    transition_seconds = 0.0
    forwards = 0
    for index in range(grid.shape[0] - 1):
        physical = torch.full((state.shape[0],), float(grid[index]), device=device)
        step = float(grid[index + 1] - grid[index])
        count = state if observation is None else state + observation
        gamma = physical if observation is None else physical + added
        started = time.perf_counter()
        with torch.no_grad():
            mapped = model.moments(count, gamma, adapter)
            draw, prepared = increment(kind, mapped["m1"], mapped["m2"], mapped["m3"], step, generator)
        transition_seconds += time.perf_counter() - started
        forwards += int(state.shape[0])
        draw = draw.to(dtype=state.dtype)
        bad = prepared["infeasible"]
        if bad.ndim > 1:
            bad = bad.flatten(1).any(dim=1)
        coordinate_bad = (~torch.isfinite(draw)) | (draw < 0)
        row_bad = bad | coordinate_bad.flatten(1).any(dim=1)
        failed = failed | row_bad
        previous = state
        safe = torch.where(row_bad.view(-1, *([1] * (draw.ndim - 1))), torch.zeros_like(draw), draw)
        updated = previous + safe
        state_bad = (
            (~torch.isfinite(updated)).flatten(1).any(dim=1)
            | (updated < 0).flatten(1).any(dim=1)
            | (updated < previous).flatten(1).any(dim=1)
        )
        failed = failed | state_bad
        state = torch.where(failed.view(-1, *([1] * (state.ndim - 1))), previous, updated)
        summary["limit"] += int(prepared["limit"].sum())
        summary["float_fix"] += int(prepared["float_fix"].sum())
        summary["infeasible"] += int(prepared["infeasible"].sum())
        summary["max_abs_mean_error"] = max(summary["max_abs_mean_error"], float(prepared["max_abs_mean_error"]))
        last = mapped["m1"].detach()
        if index == 0 or index == grid.shape[0] - 2:
            summary["steps"].append({
                "index": index,
                "gamma": float(grid[index]),
                "step": step,
                "state_mean": float(state.double().mean()),
                "m1_mean": float(mapped["m1"].double().mean()),
                "increment_mean": float(draw.double().mean()),
                "infeasible": int(prepared["infeasible"].sum()),
            })
    terminal = None
    terminal_seconds = 0.0
    physical = torch.full((state.shape[0],), float(grid[-1]), device=device)
    count = state if observation is None else state + observation
    gamma = physical if observation is None else physical + added
    started = time.perf_counter()
    with torch.no_grad():
        mapped = model.moments(count, gamma, adapter)
    terminal_seconds = time.perf_counter() - started
    forwards += int(state.shape[0])
    terminal = mapped["m1"].detach()
    terminal_bad = (~torch.isfinite(terminal)).flatten(1).any(dim=1)
    failed = failed | terminal_bad
    denominator = float(grid[-1])
    readouts = {
        "state": (state / denominator).detach(),
        "last": last.detach(),
        "terminal": terminal.detach(),
    }
    if observation is not None:
        readouts["state_augmented"] = ((state + observation) / (denominator + added)).detach()
    summary.update({
        "forward_calls": int(forwards),
        "forwards_per_path_state": int(grid.shape[0] - 1),
        "forwards_per_path_last": int(grid.shape[0] - 1),
        "forwards_per_path_terminal": int(grid.shape[0]),
        "transition_seconds": transition_seconds,
        "terminal_seconds": terminal_seconds,
        "failure_fraction": float(failed.float().mean()),
        "failure_count": int(failed.sum()),
        "grid_name_terminal": float(grid[-1]),
    })
    return readouts, failed.detach().cpu().numpy(), summary
