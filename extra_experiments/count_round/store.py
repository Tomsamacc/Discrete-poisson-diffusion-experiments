"""Atomic checkpoints and JSON records."""

import json
import os
from pathlib import Path

import numpy as np
import torch


def ready(value):
    if isinstance(value, dict):
        return {str(key): ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(ready(value), indent=2, allow_nan=False))
    os.replace(temporary, path)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(ready(value), allow_nan=False) + "\n")


def atomic_torch(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _cpu_byte(state):
    """CPU RNG state stays a ByteTensor. Loading onto CUDA makes set_rng_state reject it."""
    state = state.detach().cpu().contiguous()
    if state.dtype != torch.uint8:
        state = state.to(dtype=torch.uint8)
    if not isinstance(state, torch.ByteTensor):
        state = torch.ByteTensor(state.numpy())
    return state


def rng_blob(generator):
    cuda_state = None
    if torch.cuda.is_available():
        cuda_state = [_cpu_byte(state) for state in torch.cuda.get_rng_state_all()]
    return {
        "numpy": generator.bit_generator.state,
        "torch": _cpu_byte(torch.get_rng_state()),
        "cuda": cuda_state,
    }


def restore_rng(generator, blob):
    generator.bit_generator.state = blob["numpy"]
    torch.set_rng_state(_cpu_byte(blob["torch"]))
    if blob.get("cuda") is not None and torch.cuda.is_available():
        for index, state in enumerate(blob["cuda"]):
            torch.cuda.set_rng_state(_cpu_byte(state), index)
