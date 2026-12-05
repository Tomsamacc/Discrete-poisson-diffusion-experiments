"""Atomic checkpoints and the wall-clock limit for one allocation."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(array):
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def atomic_torch(path, blob):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(blob, temporary)
    os.replace(temporary, path)


def _cpu_byte(tensor):
    array = tensor.detach().to(device="cpu", dtype=torch.uint8).contiguous().numpy()
    return torch.ByteTensor(np.array(array, copy=True))


def rng_blob(generator):
    cuda = []
    if torch.cuda.is_available():
        cuda = [_cpu_byte(state) for state in torch.cuda.get_rng_state_all()]
    return {
        "numpy": generator.bit_generator.state,
        "torch": _cpu_byte(torch.random.get_rng_state()),
        "cuda": cuda,
    }


def restore_rng(generator, blob):
    generator.bit_generator.state = blob["numpy"]
    torch.random.set_rng_state(_cpu_byte(blob["torch"]))
    if blob["cuda"] and torch.cuda.is_available():
        for index, state in enumerate(blob["cuda"]):
            torch.cuda.set_rng_state(_cpu_byte(state), index)


class Clock:
    def __init__(self, stop_hours, stop_new_hours):
        self.start = time.perf_counter()
        self.stop_hours = float(stop_hours)
        self.stop_new_hours = float(stop_new_hours)
        self.reason = None

    def hours(self):
        return (time.perf_counter() - self.start) / 3600.0

    def request_stop(self, reason):
        self.reason = reason

    def stop_now(self):
        return self.reason is not None or self.hours() >= self.stop_hours

    def allow_new_stage(self):
        return self.reason is None and self.hours() < self.stop_new_hours
