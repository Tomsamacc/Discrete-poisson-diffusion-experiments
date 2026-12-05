import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch


def _repo_root():
    here = Path(__file__).resolve().parent
    for parent in here.parents:
        if (parent / "cifar" / "model.py").is_file() and (parent / "loss").is_dir():
            return parent
    return here.parents[0]


ROOT = _repo_root()
BENCH = Path(__file__).resolve().parent
_GIT_CACHE = {}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_hash(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def sha256_file(path, block=1 << 20):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(block)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        Path(tmp).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.replace(tmp, path)
    finally:
        if Path(tmp).exists():
            Path(tmp).unlink()


def command(args, cwd=ROOT):
    try:
        return subprocess.check_output(args, cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"ERROR:{type(exc).__name__}:{exc}"


def git_identity(full=False):
    key = bool(full)
    if key in _GIT_CACHE:
        return _GIT_CACHE[key]
    head = command(["git", "rev-parse", "HEAD"])
    if not full:
        paths = sorted(BENCH.glob("*.py"))
        paths += [
            ROOT / "sample.py",
            ROOT / "cifar/sample.py",
            ROOT / "cifar/losses.py",
            ROOT / "cifar/model.py",
        ]
        files = []
        for path in paths:
            if path.is_file():
                try:
                    shown = path.relative_to(ROOT)
                except ValueError:
                    shown = path
                files.append(
                    {
                        "path": str(shown),
                        "sha256": sha256_file(path),
                        "bytes": path.stat().st_size,
                    }
                )
        value = {"head": head, "source_files": files}
        _GIT_CACHE[key] = value
        return value
    status = command(["git", "status", "--porcelain=v1", "--untracked-files=all"])
    files = []
    for line in status.splitlines():
        if not line:
            continue
        rel = line[3:]
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1]
        path = ROOT / rel
        rec = {"status": line[:2], "path": rel}
        if path.is_file():
            rec["sha256"] = sha256_file(path)
            rec["bytes"] = path.stat().st_size
        files.append(rec)
    value = {"head": head, "dirty": bool(status), "files": files}
    _GIT_CACHE[key] = value
    return value


def environment_identity():
    cuda = {
        "build": torch.version.cuda,
        "available": bool(torch.cuda.is_available()),
        "count": int(torch.cuda.device_count()),
    }
    if cuda["available"]:
        cuda["devices"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "capability": list(torch.cuda.get_device_capability(i)),
                "memory": int(torch.cuda.get_device_properties(i).total_memory),
            }
            for i in range(cuda["count"])
        ]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": cuda,
    }


def seed_all(seed):
    import random

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def quantiles(x):
    x = torch.as_tensor(x).detach().double().reshape(-1)
    finite = x[torch.isfinite(x)]
    if finite.numel() == 0:
        return {"n": int(x.numel()), "finite": 0}
    q = torch.quantile(finite, torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0], dtype=torch.float64, device=finite.device))
    return {
        "n": int(x.numel()),
        "finite": int(finite.numel()),
        "min": float(q[0]),
        "p50": float(q[1]),
        "p90": float(q[2]),
        "p99": float(q[3]),
        "max": float(q[4]),
        "mean": float(finite.mean()),
    }
